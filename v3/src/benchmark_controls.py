"""Controlled CPU inference benchmark for existing EdgeVision checkpoints.

Run beside the original, unchanged research.py and legacy_models.py, e.g.:
  python benchmark_controls.py --run /path/to/confirm_v1/CIFAR10/seed_42/W8_CE

Default: training-only INT8 calibration and validation evaluation; no test loading.
New script: syntax checked, but model execution/INT8 conversion must be validated
in the target PyTorch environment before its measurements become research evidence.
"""
import argparse
import copy
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import random
import time
import uuid

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

import research as original


VARIANT_NAMES = ("unfused_fp32", "fused_fp32", "fused_int8")


def read_json(path):
    return json.loads(Path(path).read_text())


def final_test_guard(run, campaign_root=None):
    """Fail closed unless the original full confirmation campaign is frozen."""
    run = Path(run).resolve()
    if campaign_root is None:
        roots = [p for p in run.parents if (p / "plan.json").is_file()]
        if not roots:
            raise ValueError("--evaluate-test needs an ancestor campaign plan.json")
        campaign = roots[0]
    else:
        campaign = Path(campaign_root).resolve()
    plan_path = campaign / "plan.json"
    marker_path = campaign / "test_opened.json"
    if not plan_path.is_file() or not marker_path.is_file():
        raise ValueError("Final tests require plan.json and test_opened.json")
    plan = read_json(plan_path)
    if plan.get("phase") != "confirm":
        raise ValueError("Final-test benchmarking is restricted to confirmation campaigns")
    marker = read_json(marker_path)
    if marker.get("plan") != plan:
        raise ValueError("test_opened.json does not match the current confirmation plan")
    jobs = []
    for dataset in plan["datasets"]:
        for seed in plan["seeds"]:
            base = campaign / dataset / f"seed_{seed}"
            for model in ["W8", "W16", "W32", "W64"]:
                jobs.append((base / f"{model}_CE", dataset, seed, model, None))
            for student in ["W8", "W16"]:
                for teacher in ["W32", "W64"]:
                    jobs.append((base / f"{student}_KD_{teacher}", dataset, seed,
                                 student, teacher))
    if not jobs or run not in [j[0] for j in jobs]:
        raise ValueError("Selected run is not an expected run in this confirmation plan")
    for folder, dataset, seed, model, teacher in jobs:
        progress_path = folder / "progress.json"
        if not progress_path.is_file():
            raise ValueError(f"Confirmation job has not finished: {folder}")
        progress = read_json(progress_path)
        cfg = progress["config"]
        expected = dict(dataset=dataset, seed=seed, model=model,
                        teacher_model=teacher, epochs=plan["epochs"],
                        train_size=plan["train_size"], val_size=plan["val_size"],
                        split_seed=plan["split_seed"])
        if (progress["epoch"] != plan["epochs"]
                or any(cfg.get(k) != v for k, v in expected.items())
                or cfg.get("fake", False)):
            raise ValueError(f"Incomplete or mismatched confirmation job: {folder}")
        if teacher and (cfg.get("temperature") != plan["temperature"]
                        or cfg.get("soft_weight") != plan["soft_weight"]):
            raise ValueError(f"KD settings differ from confirmation plan: {folder}")
        if not (folder / "last.pt").is_file() or not (folder / "best.pt").is_file():
            raise ValueError(f"Completed job is missing checkpoint files: {folder}")
    return dict(campaign_root=str(campaign), expected_jobs=len(jobs),
                plan_sha256=original.digest_file(plan_path),
                test_opened_sha256=original.digest_file(marker_path))


def fusion_groups(model):
    if not isinstance(model.features, nn.Sequential):
        raise ValueError("Expected the original sequential CNN features")
    layers = list(model.features.children())
    groups = []
    for i in range(len(layers) - 2):
        if (isinstance(layers[i], nn.Conv2d)
                and isinstance(layers[i + 1], nn.BatchNorm2d)
                and isinstance(layers[i + 2], nn.ReLU)):
            groups.append([f"features.{i}", f"features.{i + 1}", f"features.{i + 2}"])
    if not groups:
        raise ValueError("No Conv/BN/ReLU groups found; do not silently benchmark an unfused control")
    return groups


@torch.no_grad()
def check_fusion(unfused, fused, loader, max_samples, rtol, atol):
    seen = 0
    largest_difference = 0.0
    prediction_disagreements = 0
    for images, _ in loader:
        images = images[:max_samples - seen]
        left, right = unfused(images), fused(images)
        if not torch.isfinite(left).all() or not torch.isfinite(right).all():
            raise ValueError("Nonfinite model output during FP32 fusion verification")
        largest_difference = max(largest_difference, float((left - right).abs().max()))
        prediction_disagreements += int((left.argmax(1) != right.argmax(1)).sum())
        if not torch.allclose(left, right, rtol=rtol, atol=atol):
            raise ValueError("Unfused and fused FP32 outputs exceed declared tolerance; timing aborted")
        seen += len(images)
        if seen >= max_samples:
            break
    if not seen:
        raise ValueError("Empty validation set cannot verify fusion")
    return dict(samples=seen, max_absolute_logit_difference=largest_difference,
                argmax_disagreements=prediction_disagreements, rtol=rtol, atol=atol,
                passed=True)


def clean_dataset(cfg, data_dir):
    mean, std = ((original.CIFAR10_MEAN, original.CIFAR10_STD)
                 if cfg["dataset"] == "CIFAR10" else ((.5,) * 3, (.5,) * 3))
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
    return getattr(datasets, cfg["dataset"])(data_dir, train=True, download=False,
                                            transform=transform)


@torch.no_grad()
def quantize(fused, cfg, indices, args):
    training_indices = indices["train"]
    rng = np.random.default_rng(args.measurement_seed)
    selected = rng.permutation(training_indices)[:args.calibration].tolist()
    if not selected or set(selected) & set(indices["val"]):
        raise ValueError("Calibration must be nonempty and disjoint from validation")
    dataset = clean_dataset(cfg, args.data_dir)
    loader = DataLoader(Subset(dataset, selected), batch_size=128, shuffle=False,
                        num_workers=0)
    model = original.QuantWrapper(copy.deepcopy(fused)).eval()
    model.qconfig = torch.ao.quantization.get_default_qconfig(args.engine)
    torch.ao.quantization.prepare(model, inplace=True)
    for images, _ in loader:
        model(images)
    model = torch.ao.quantization.convert(model, inplace=False).eval()
    operators = {name: type(module).__module__ + "." + type(module).__name__
                 for name, module in model.named_modules()}
    if not any("quantized" in cls and "Conv" in cls for cls in operators.values()):
        raise ValueError("No quantized convolution detected after conversion")
    labels = [int(dataset.targets[i]) for i in selected]
    counts = {str(label): labels.count(label) for label in sorted(set(labels))}
    return model, dict(samples=len(selected), indices=selected, class_counts=counts,
                       source="clean training subset only", operators=operators)


def time_variants(variants, inputs, args):
    rounds = {name: [] for name in VARIANT_NAMES}
    orders = []
    rng = random.Random(args.measurement_seed)
    with torch.inference_mode():
        for model in variants.values():
            for _ in range(args.warmup):
                model(inputs)
        for _ in range(args.rounds):
            order = list(VARIANT_NAMES)
            rng.shuffle(order)
            orders.append(order)
            for name in order:
                start = time.perf_counter_ns()
                for _ in range(args.repeats):
                    variants[name](inputs)
                elapsed = time.perf_counter_ns() - start
                rounds[name].append(elapsed / 1e6 / args.repeats)
    return rounds, orders


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--data-dir", default="/content/data")
    parser.add_argument("--out-dir")
    parser.add_argument("--engine", default="x86")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--repeats", type=int, default=500)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--calibration", type=int, default=1000)
    parser.add_argument("--verify-samples", type=int, default=128)
    parser.add_argument("--rtol", type=float, default=1e-4)
    parser.add_argument("--atol", type=float, default=1e-5)
    parser.add_argument("--measurement-seed", type=int, default=2026)
    parser.add_argument("--evaluate-test", action="store_true")
    parser.add_argument("--campaign-root")
    args = parser.parse_args()
    for key in ["threads", "batch", "rounds", "repeats", "calibration", "verify_samples"]:
        if getattr(args, key) < 1:
            parser.error(f"--{key.replace('_', '-')} must be positive")
    if args.warmup < 0 or args.rtol < 0 or args.atol < 0:
        parser.error("Warmup and tolerances cannot be negative")
    run = Path(args.run).resolve()
    # Check final-test permission before data loading, even if a run has finished.
    test_freeze = final_test_guard(run, args.campaign_root) if args.evaluate_test else None
    checkpoint = original.load_checkpoint(run)
    cfg = checkpoint["config"]
    if cfg["fake"] or checkpoint["epoch"] != cfg["epochs"]:
        raise ValueError("Benchmark requires a completed real-data checkpoint")
    if args.engine not in torch.backends.quantized.supported_engines:
        raise ValueError(f"Unsupported INT8 engine: {args.engine}")
    torch.set_num_threads(args.threads)
    torch.backends.quantized.engine = args.engine
    original.seed_all(args.measurement_seed)
    unfused = original.build(cfg["model"], cfg["dataset"]).cpu().eval()
    weights = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
    if set(weights) != set(checkpoint["best_state"]) or any(
            not torch.equal(weights[key], checkpoint["best_state"][key])
            for key in weights):
        raise ValueError("best.pt does not match the best state retained in last.pt")
    unfused.load_state_dict(weights, strict=True)
    fused = copy.deepcopy(unfused).eval()
    groups = fusion_groups(fused)
    torch.ao.quantization.fuse_modules(fused, groups, inplace=True)
    # This call is deliberately validation-only. The test split is loaded below
    # only inside the explicit, campaign-guarded --evaluate-test branch.
    loaders, indices = original.loaders(cfg, args.data_dir, include_test=False)
    reconstructed_split = hashlib.sha256(
        json.dumps(indices, sort_keys=True).encode()).hexdigest()
    if reconstructed_split != cfg["split_sha256"]:
        raise ValueError("Reconstructed data split differs from the saved training protocol")
    validation = loaders[1]
    fusion_check = check_fusion(unfused, fused, validation,
                               min(args.verify_samples, len(validation.dataset)),
                               args.rtol, args.atol)
    quantized, calibration = quantize(fused, cfg, indices, args)
    variants = dict(zip(VARIANT_NAMES, [unfused, fused, quantized]))
    if args.batch > len(validation.dataset):
        raise ValueError("Batch size exceeds the validation population")
    # Same representative normalized validation images for all timing variants.
    inputs = torch.stack([validation.dataset[i][0] for i in range(args.batch)])
    raw_rounds, orders = time_variants(variants, inputs, args)
    records = {}
    for name, model in variants.items():
        buffer = io.BytesIO()
        torch.save(model.state_dict(), buffer)
        acc, predictions = original.evaluate(model, validation, "cpu")
        values = raw_rounds[name]
        records[name] = dict(
            round_mean_ms_per_batch=values,
            median_round_mean_ms_per_batch=float(np.median(values)),
            median_round_mean_ms_per_image=float(np.median(values)) / args.batch,
            serialized_state_bytes=len(buffer.getvalue()),
            validation_accuracy_percent=acc,
            validation_labels=predictions["labels"],
            validation_predictions=predictions["predictions"],
        )
    if args.evaluate_test:
        test_loaders, _ = original.loaders(cfg, args.data_dir, include_test=True)
        for name, model in variants.items():
            acc, predictions = original.evaluate(model, test_loaders[2], "cpu")
            records[name].update(test_accuracy_percent=acc,
                                 test_labels=predictions["labels"],
                                 test_predictions=predictions["predictions"])
    ratios = {}
    for numerator, denominator in [("unfused_fp32", "fused_fp32"),
                                    ("fused_fp32", "fused_int8"),
                                    ("unfused_fp32", "fused_int8")]:
        values = [left / right for left, right in zip(raw_rounds[numerator],
                                                     raw_rounds[denominator])]
        ratios[numerator + "_over_" + denominator] = dict(
            paired_round_ratios=values, median_paired_ratio=float(np.median(values)))
    output_dir = Path(args.out_dir).resolve() if args.out_dir else run / "controlled_benchmarks"
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = output_dir / f"benchmark_controls_{stamp}_{uuid.uuid4().hex[:8]}.json"
    payload = dict(
        experiment="EdgeVision three-way fusion-controlled CPU benchmark",
        config=cfg, source_run=str(run), settings=vars(args),
        environment=original.env(),
        source_hashes=dict(benchmark_controls=original.digest_file(__file__),
                           research=original.digest_file(original.__file__),
                           legacy_models=original.digest_file(Path(original.__file__).with_name("legacy_models.py")),
                           best_checkpoint=original.digest_file(run / "best.pt")),
        split_sha256=cfg["split_sha256"], fusion_groups=groups,
        fusion_equivalence=fusion_check, calibration=calibration,
        measurement_order=orders, records=records, paired_speed_ratios=ratios,
        test_evaluated=bool(args.evaluate_test), test_freeze=test_freeze,
        timing_definition="CPU forward only; raw values are means over repeated batches within a round, not request-level tail latencies",
        size_definition="Serialized state-dict bytes; not deployment resident RAM",
        validation_status="Target-runtime benchmark completed with FP32 fusion equivalence checked; no cross-hardware reproducibility claim",
    )
    original.atomic_json(output, payload)
    print(output)
    for name in VARIANT_NAMES:
        print(name, "validation:", records[name]["validation_accuracy_percent"],
              "median ms/batch:", records[name]["median_round_mean_ms_per_batch"])
    print("Primary quantization speed ratio (fused FP32 / fused INT8):",
          ratios["fused_fp32_over_fused_int8"]["median_paired_ratio"])


if __name__ == "__main__":
    main()
