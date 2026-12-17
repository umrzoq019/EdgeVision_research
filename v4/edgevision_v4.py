#!/usr/bin/env python3
"""EdgeVision v4 - GPU confirmation + capacity-gap study for extremely small CNNs.

One file, resumable, Drive-friendly. Commands (see README cell in the notebook):
  env | plan | run | select | analyze | test | bench | latency | smoke | status | restore | verify | backup | cache-data | prepare-data

Design in one paragraph
  Model family  : WidthCNN (same architecture as the v3 CPU campaign), widths 4..128.
  Questions     : (1) where does logit-KD stop helping tiny students (capacity gap)?
                  (2) is the KD gain just label smoothing? (matched LS control)
                  (3) does a teacher assistant (TAKD, Mirzadeh 2019) help the smallest students?
                  (4) does KD change INT8 post-training-quantization damage? (fused-FP32 control)
  Protocol      : fixed class-balanced split (same recipe/seed as v3), 5 seeds (10 for the
                  primary pair), validation-only model selection, test opened ONCE, gated.
  Separate from the CPU v3 campaign: this is a NEW campaign, never mixed into v3 seed means.
"""
import argparse, copy, hashlib, io, itertools, json, math, os, platform, random, shutil, sys, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

CODE_SHA = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
VERSION = "4.1"
SYNC = None          # set in main(): callable(rel_path) that pushes finished files to the persistent store (Drive)
V3_SPLIT_SHA256_CIFAR10 = "bae007633ae007d2014d793ca8ecc1c40fe6d74903de8c928cb5f43d7ae48dc6"

DEFAULT_PLAN = dict(
    campaign="gpu_v4",
    seeds=[42, 123, 456, 789, 1011],
    primary_extra_seeds=[1213, 1415, 1617, 1819, 2021],   # extra seeds ONLY for the primary pair
    tune_seeds=[7, 8],                                       # never used for confirmation
    teachers=[64, 128],
    assistant=32,                                            # TAKD assistant width
    students=[8, 16, 32],
    map_students=[4, 12, 24],                                # tier t3: denser width grid
    train_size=45000, val_size=5000, split_seed=2026,
    epochs=60, batch_size=128, lr=1e-3, weight_decay=1e-4,
    primary=dict(dataset="CIFAR10", student=16, teacher=64, contrast="KD_T64 minus CE",
                 metric="test_best"),
)
TUNE = dict(students=[8, 16], teacher=64,
            kd=[(T, w) for T in (1.0, 2.0, 4.0) for w in (0.25, 0.5, 0.9)], ls=[0.05, 0.1, 0.2, 0.3, 0.4])
DEFAULT_KD = dict(temperature=2.0, soft_weight=0.25, ls_eps=0.1, source="defaults_not_tuned")


# ----------------------------------------------------------------------------- utils
def atomic_json(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2)); os.replace(tmp, path)


def atomic_save(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp); os.replace(tmp, path)


def env_info():
    cpu = platform.processor()
    if Path("/proc/cpuinfo").exists():
        cpu = next((l.split(":", 1)[1].strip() for l in Path("/proc/cpuinfo").read_text().splitlines()
                    if l.startswith("model name")), cpu)
    try:
        import torchvision; tv = torchvision.__version__
    except Exception:
        tv = None
    return dict(python=platform.python_version(), torch=torch.__version__, torchvision=tv, numpy=np.__version__,
                cpu=cpu, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                threads=torch.get_num_threads(), platform=platform.platform())


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def get_device(name=None):
    return torch.device(name or ("cuda" if torch.cuda.is_available() else "cpu"))


class WidthCNN(nn.Module):
    """Two conv blocks; only the width changes (identical to the v3 CPU campaign)."""
    def __init__(self, width, classes=10):
        super().__init__()
        second = width * 3 // 2
        self.features = nn.Sequential(
            nn.Conv2d(3, width, 3, padding=1, bias=False), nn.BatchNorm2d(width), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(width, second, 3, padding=1, bias=False), nn.BatchNorm2d(second), nn.ReLU(), nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d(1))
        self.classifier = nn.Linear(second, classes)

    def forward(self, x):
        return self.classifier(self.features(x).flatten(1))


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def macs_of(width, classes=10):
    """Multiply-accumulates of one forward pass on a 32x32 image (conv1 at 32x32, conv2 at 16x16, linear)."""
    s = width * 3 // 2
    return 3 * width * 9 * 32 * 32 + width * s * 9 * 16 * 16 + s * classes


def payload_bytes(width, classes=10, int8=False):
    """Deployed parameter payload (BN folded). FP32: 4 B/weight + 4 B/bias. INT8: 1 B/weight + int32 bias + fp32 channel scale + act scale/zp.
    File sizes (torch.save) are dominated by container overhead for ~1k-parameter models, so they are NOT used for the Pareto plot."""
    s = width * 3 // 2; layers = [(3 * width * 9, width), (width * s * 9, s), (s * classes, classes)]
    return sum((w + 8 * c + 8) if int8 else (4 * w + 4 * c) for w, c in layers)


def state_bytes(m):
    buf = io.BytesIO(); torch.save(m.state_dict(), buf); return len(buf.getvalue())


# ----------------------------------------------------------------------------- data (all on device)
class Data:
    """CIFAR kept as uint8 tensors on the device; augmentation (crop pad 4 + flip) done on-device."""
    def __init__(self, name, plan, data_dir, cache_dir, device, smoke=False, source="tv"):
        self.name, self.device, self.plan, self.source = name, device, plan, source
        self.classes = 10 if (smoke or name == "CIFAR10") else 100
        self.data_dir, self.cache_dir, self.smoke = Path(data_dir), (Path(cache_dir) if cache_dir else None), smoke
        x, y = self._raw(train=True)
        rng = np.random.default_rng(plan["split_seed"]); ti, vi = [], []
        nval, ntr = plan["val_size"] // self.classes, plan["train_size"] // self.classes
        for c in range(self.classes):
            idx = np.flatnonzero(y == c); rng.shuffle(idx)
            if nval + ntr > len(idx):
                raise ValueError("train/val sizes exceed class count")
            vi.extend(idx[:nval].tolist()); ti.extend(idx[nval:nval + ntr].tolist())
        assert not (set(ti) & set(vi)), "overlapping split"
        self.split_sha256 = hashlib.sha256(json.dumps({"train": ti, "val": vi}, sort_keys=True).encode()).hexdigest()
        self.train_idx, self.val_idx = np.array(ti), np.array(vi)
        self.v3_split_match = (self.split_sha256 == V3_SPLIT_SHA256_CIFAR10) if (name == "CIFAR10" and not smoke) else None
        if self.source == "hf" and self.v3_split_match is False:
            raise SystemExit("Hugging Face copy has a different image order than torchvision (split differs from v3). Use --data-source tv.")
        self.xtr = self._to_t(x[ti]); self.ytr = torch.as_tensor(y[ti], device=device)
        self.xva = self._to_t(x[vi]); self.yva = torch.as_tensor(y[vi], device=device)
        s1 = torch.zeros(3, device=device, dtype=torch.float64); s2 = torch.zeros(3, device=device, dtype=torch.float64)
        for i in range(0, len(self.xtr), 5000):                      # mean/std from TRAINING split only (chunked: low memory)
            c = self.xtr[i:i + 5000].double() / 255; s1 += c.sum((0, 2, 3)); s2 += (c * c).sum((0, 2, 3))
        n_px = len(self.xtr) * 32 * 32; mu = s1 / n_px
        self.mean = mu.float().view(1, 3, 1, 1); self.std = (s2 / n_px - mu * mu).sqrt().float().view(1, 3, 1, 1)
        self._x_all, self._y_all, self._test = x, y, None

    def _to_t(self, arr):  # (N,32,32,3) uint8 -> (N,3,32,32) uint8 on device
        return torch.as_tensor(np.ascontiguousarray(arr.transpose(0, 3, 1, 2)), device=self.device)

    def _raw(self, train):
        if self.smoke:                                              # synthetic, learnable, no download
            rs = np.random.RandomState(0 if train else 1); n = 1000 if train else 500
            y = np.arange(n) % 10; x = rs.randint(0, 120, (n, 32, 32, 3)).astype(np.uint8)
            for c in range(10):
                x[y == c, :, :, c % 3] += (c * 12 + 20)
                x[y == c, 4 * (c // 3):4 * (c // 3) + 6, :, :] += 40
            return np.clip(x, 0, 255).astype(np.uint8), y
        if self.source == "hf":                                     # faster CDN than toronto.edu; falls back automatically
            try:
                from datasets import load_dataset
                repo = {"CIFAR10": "uoft-cs/cifar10", "CIFAR100": "uoft-cs/cifar100"}[self.name]
                ds = load_dataset(repo, split="train" if train else "test")
                ic = "img" if "img" in ds.column_names else "image"; lc = "label" if "label" in ds.column_names else "fine_label"
                x = np.stack([np.asarray(im.convert("RGB"), dtype=np.uint8) for im in ds[ic]]); y = np.asarray(ds[lc], dtype=np.int64)
                return x, y
            except Exception as e:
                print(f"[data] Hugging Face source failed ({type(e).__name__}: {str(e)[:100]}); falling back to torchvision")
        from torchvision import datasets
        cls = getattr(datasets, self.name); arc = cls.filename
        self.data_dir.mkdir(parents=True, exist_ok=True)
        if self.cache_dir and (self.cache_dir / arc).exists() and not (self.data_dir / arc).exists():
            shutil.copy2(self.cache_dir / arc, self.data_dir / arc)     # reuse archive saved on Drive
        ds = cls(str(self.data_dir), train=train, download=True)
        if self.cache_dir and not (Path(self.cache_dir) / arc).exists():
            print(f"[data] {arc} is NOT cached on Drive. Run the 'cache data' cell once (command: cache-data) to avoid re-downloading.")
        return np.asarray(ds.data), np.asarray(ds.targets)

    def test_tensors(self):
        if self._test is None:
            x, y = self._raw(train=False)
            self._test = (self._to_t(x), torch.as_tensor(y, device=self.device))
        return self._test

    def norm(self, xu8):
        return ((xu8.float() / 255) - self.mean) / self.std

    def augment(self, xu8, g):
        """RandomCrop(32, padding=4) + horizontal flip, zero padding before normalization (as torchvision)."""
        B = xu8.shape[0]; dev = xu8.device
        x = F.pad(xu8.float() / 255, (4, 4, 4, 4))
        oi = torch.randint(0, 9, (B,), device=dev, generator=g); oj = torch.randint(0, 9, (B,), device=dev, generator=g)
        ar = torch.arange(32, device=dev)
        rows = (oi[:, None] + ar)[:, None, :, None]; cols = (oj[:, None] + ar)[:, None, None, :]
        x = x[torch.arange(B, device=dev)[:, None, None, None], torch.arange(3, device=dev)[None, :, None, None], rows, cols]
        flip = torch.rand(B, device=dev, generator=g) < 0.5
        x = torch.where(flip[:, None, None, None], x.flip(3), x)
        return (x - self.mean) / self.std


@torch.no_grad()
def predict_logits(model, data, xu8, bs=1000):
    model.eval(); out = []
    for i in range(0, len(xu8), bs):
        out.append(model(data.norm(xu8[i:i + bs])))
    return torch.cat(out)


def acc_of(logits, y):
    return 100.0 * (logits.argmax(1) == y).float().mean().item()


# ----------------------------------------------------------------------------- jobs / plan
def kd_cfg(root):
    p = Path(root) / "kd_config.json"
    return json.loads(p.read_text()) if p.exists() else None


def jid(ds, seed, width, key, prefix=""):
    return f"{prefix}{ds}/seed_{seed}/W{width}_{key}"


def make_job(ds, seed, width, method, kd, teacher=None, t_width=None, a_width=None, prefix="", tier="t1", T=None, w=None, eps=None, suffix=""):
    key = {"CE": "CE", "LS": "LS", "KD": f"KD_T{t_width}", "TAKD": f"TAKD_T{t_width}_A{a_width}"}[method]
    return dict(id=jid(ds, seed, width, key + suffix, prefix), dataset=ds, seed=seed, width=width, method=method, key=key + suffix,
                teacher=teacher, teacher_width=t_width, assistant_width=a_width, tier=tier,
                T=T if T is not None else kd["temperature"], w=w if w is not None else kd["soft_weight"],
                eps=eps if eps is not None else kd["ls_eps"])


def build_queue(plan, tier, kd):
    J, seen = [], set()
    def add(j):
        if j["id"] not in seen:
            seen.add(j["id"]); J.append(j)
    P = plan["primary"]
    if tier == "tune":
        ds = "CIFAR10"; tw = TUNE["teacher"]
        for s in plan["tune_seeds"]:
            add(make_job(ds, s, tw, "CE", kd, prefix="tune/", tier="tune"))
            for w in TUNE["students"]:
                add(make_job(ds, s, w, "CE", kd, prefix="tune/", tier="tune"))
                for e in TUNE["ls"]:
                    add(make_job(ds, s, w, "LS", kd, prefix="tune/", tier="tune", eps=e, suffix=f"_eps{e}"))
                for (T, wt) in TUNE["kd"]:
                    add(make_job(ds, s, w, "KD", kd, teacher=jid(ds, s, tw, "CE", "tune/"), t_width=tw, prefix="tune/",
                                 tier="tune", T=T, w=wt, suffix=f"_temp{T}_w{wt}"))
        return J
    teachers, A = plan["teachers"], plan["assistant"]
    def block(ds, seed, students, with_takd, teacher_list):
        for t in teacher_list:
            add(make_job(ds, seed, t, "CE", kd, tier=tier))
        if with_takd:
            add(make_job(ds, seed, A, "KD", kd, teacher=jid(ds, seed, max(teachers), "CE"), t_width=max(teachers), tier=tier))
        for w in students:
            add(make_job(ds, seed, w, "CE", kd, tier=tier)); add(make_job(ds, seed, w, "LS", kd, tier=tier))
            for t in teacher_list:
                if t > w:
                    add(make_job(ds, seed, w, "KD", kd, teacher=jid(ds, seed, t, "CE"), t_width=t, tier=tier))
            if with_takd and w < A:
                add(make_job(ds, seed, w, "TAKD", kd, teacher=jid(ds, seed, A, f"KD_T{max(teachers)}"),
                             t_width=max(teachers), a_width=A, tier=tier))
    if tier == "t1":
        for s in plan["seeds"]:
            block("CIFAR10", s, plan["students"], True, teachers)
        for s in plan["primary_extra_seeds"]:           # primary pair only
            add(make_job("CIFAR10", s, P["teacher"], "CE", kd, tier=tier))
            add(make_job("CIFAR10", s, P["student"], "CE", kd, tier=tier))
            add(make_job("CIFAR10", s, P["student"], "KD", kd, teacher=jid("CIFAR10", s, P["teacher"], "CE"), t_width=P["teacher"], tier=tier))
    elif tier == "t2":
        for s in plan["seeds"]:
            block("CIFAR100", s, plan["students"], True, teachers)
    elif tier == "t3":
        for s in plan["seeds"]:
            block("CIFAR10", s, plan["map_students"], False, [P["teacher"]])
    else:
        raise ValueError("tier must be tune|t1|t2|t3")
    return J


def tune_key(method, width, seed, T, w, eps):
    r = lambda v: None if v is None else round(float(v), 4)
    return (method, int(width), int(seed), r(T) if method == "KD" else None, r(w) if method == "KD" else None, r(eps) if method == "LS" else None)


def recovered_rows(root):
    p = Path(root) / "recovered_tune.json"
    return json.loads(p.read_text())["rows"] if p.exists() else []


def job_done(root, j):
    """Done on disk, or (tuning only) already measured in the recovered log and not a teacher run."""
    if is_done(root, j["id"]):
        return True
    if j["tier"] == "tune" and j["width"] != TUNE["teacher"]:
        keys = {tune_key(r["method"], r["width"], r["seed"], r["T"], r["w"], r["eps"]) for r in recovered_rows(root)}
        return tune_key(j["method"], j["width"], j["seed"], j["T"], j["w"], j["eps"]) in keys
    return False


def is_done(root, jid_):
    p = Path(root) / "runs" / jid_ / "result.json"
    if not p.exists():
        return False
    try:
        return bool(json.loads(p.read_text()).get("complete"))
    except Exception:
        return False


# ----------------------------------------------------------------------------- training
def kd_loss(s, t, T):
    return F.kl_div(F.log_softmax(s / T, 1), F.softmax(t / T, 1), reduction="batchmean") * T * T


def load_model(run_dir, classes, which="best", device="cpu"):
    r = json.loads((Path(run_dir) / "result.json").read_text())
    m = WidthCNN(r["config"]["width"], classes)
    m.load_state_dict(torch.load(Path(run_dir) / f"{which}.pt", map_location="cpu", weights_only=True))
    return m.to(device).eval(), r


def train_job(job, plan, data, root, device, log=print):
    rd = Path(root) / "runs" / job["id"]
    if is_done(root, job["id"]):
        return "skip"
    t_all = time.perf_counter()
    seed = job["seed"]; B = plan["batch_size"]; E = plan["epochs"]
    seed_all(seed)                                                   # same init for CE/LS/KD of one (seed,width)
    model = WidthCNN(job["width"], data.classes).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=plan["lr"], weight_decay=plan["weight_decay"], fused=(device.type == "cuda"))
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=E)
    teacher, tinfo = None, None
    if job["teacher"]:
        tdir = Path(root) / "runs" / job["teacher"]
        if not is_done(root, job["teacher"]):
            raise RuntimeError(f"teacher not finished: {job['teacher']}")
        teacher, tinfo = load_model(tdir, data.classes, "best", device)
        if tinfo["split_sha256"] != data.split_sha256:
            raise RuntimeError("teacher trained on a different split")
        for p in teacher.parameters():
            p.requires_grad_(False)
    g = torch.Generator(device=device)
    N = len(data.xtr); history, best, best_epoch, best_state = [], -1.0, 0, None
    for e in range(E):
        t0 = time.perf_counter(); g.manual_seed(seed * 100000 + e)   # per-epoch RNG: identical batches across methods
        perm = torch.randperm(N, device=device, generator=g)
        model.train(); loss_sum = torch.zeros((), device=device)
        for i in range(0, N, B):
            idx = perm[i:i + B]; x = data.augment(data.xtr[idx], g); y = data.ytr[idx]
            logits = model(x)
            if job["method"] == "LS":
                loss = F.cross_entropy(logits, y, label_smoothing=job["eps"])
            elif teacher is not None:
                with torch.no_grad():
                    tl = teacher(x)
                loss = (1 - job["w"]) * F.cross_entropy(logits, y) + job["w"] * kd_loss(logits, tl, job["T"])
            else:
                loss = F.cross_entropy(logits, y)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            loss_sum += loss.detach() * len(y)
        sch.step()
        val = acc_of(predict_logits(model, data, data.xva), data.yva)
        if val > best:
            best, best_epoch = val, e + 1
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        history.append(dict(epoch=e + 1, loss=float(loss_sum.item() / N), val_accuracy=val, lr=opt.param_groups[0]["lr"],
                            seconds=time.perf_counter() - t0))
    last_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    best_state = {k: v.cpu() for k, v in best_state.items()}
    fid = None
    if teacher is not None:                                          # how well did the student copy the teacher?
        sm = WidthCNN(job["width"], data.classes).to(device); sm.load_state_dict(best_state)
        sl, tl = predict_logits(sm, data, data.xva), predict_logits(teacher, data, data.xva)
        fid = dict(agreement_pct=100.0 * (sl.argmax(1) == tl.argmax(1)).float().mean().item(),
                   kl_t1=F.kl_div(F.log_softmax(sl, 1), F.softmax(tl, 1), reduction="batchmean").item(),
                   teacher_val_acc=acc_of(tl, data.yva))
    atomic_save(rd / "best.pt", best_state); atomic_save(rd / "last.pt", last_state)
    res = dict(id=job["id"], complete=True, tier=job["tier"], dataset=job["dataset"], config=dict(
        width=job["width"], seed=seed, method=job["method"], key=job["key"], teacher=job["teacher"], teacher_width=job["teacher_width"],
        assistant_width=job["assistant_width"], T=job["T"], soft_weight=job["w"], ls_eps=job["eps"],
        **{k: plan[k] for k in ("epochs", "batch_size", "lr", "weight_decay", "train_size", "val_size", "split_seed")}),
        params=n_params(model), best_val=best, best_epoch=best_epoch, last_val=history[-1]["val_accuracy"], history=history,
        fidelity=fid, split_sha256=data.split_sha256, code_sha256=CODE_SHA, environment=env_info(),
        seconds_total=time.perf_counter() - t_all)
    atomic_json(rd / "result.json", res)                              # written LAST = completion marker
    return f"best_val={best:.2f}@{best_epoch} last={history[-1]['val_accuracy']:.2f} {res['seconds_total']:.0f}s"


# ----------------------------------------------------------------------------- probe / ETA
def probe(device, classes=10, B=128, steps=25):
    out = {}
    for w in (4, 6, 8, 12, 16, 24, 32, 64, 128):
        m = WidthCNN(w, classes).to(device); opt = torch.optim.AdamW(m.parameters(), lr=1e-3, fused=(device.type == "cuda"))
        x = torch.randn(B, 3, 32, 32, device=device); y = torch.randint(0, classes, (B,), device=device)
        def step():
            opt.zero_grad(set_to_none=True); F.cross_entropy(m(x), y).backward(); opt.step()
        for _ in range(5): step()
        if device.type == "cuda": torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(steps): step()
        if device.type == "cuda": torch.cuda.synchronize()
        tr = (time.perf_counter() - t) / steps
        m.eval(); t = time.perf_counter()
        with torch.no_grad():
            for _ in range(steps): m(x)
        if device.type == "cuda": torch.cuda.synchronize()
        out[w] = (tr, (time.perf_counter() - t) / steps)
    return out


def eta_seconds(queue, plan, pr, remaining_only_root=None):
    steps = math.ceil(plan["train_size"] / plan["batch_size"]); tot = 0.0
    for j in queue:
        if remaining_only_root and is_done(remaining_only_root, j["id"]):
            continue
        tr = pr[j["width"]][0]; fw = pr[j["teacher_width"] if j["method"] != "TAKD" else j["assistant_width"]][1] if j["teacher"] else 0
        tot += plan["epochs"] * (steps * (tr + fw) * 1.55 + 0.3)   # 1.55 calibrated on a real T4 tune run (probe said 1.3 h, actual 1.6 h)
    return tot


def fmt_t(s):
    return f"{s / 3600:.1f} h" if s >= 3600 else f"{s / 60:.0f} min"


# ----------------------------------------------------------------------------- commands: env / plan / run / select
def cmd_env(a):
    e = env_info(); print(json.dumps(e, indent=2))
    d = get_device()
    print("DEVICE:", d, "| GPU:", e["gpu"])
    if d.type != "cuda":
        print("WARNING: no GPU. Runtime > Change runtime type > T4 GPU. CPU would need ~100x longer.")
    print("code_sha256:", CODE_SHA, "| version", VERSION)


def load_plan(a):
    plan = copy.deepcopy(DEFAULT_PLAN)
    if getattr(a, "smoke", False):
        plan.update(seeds=[1, 2], primary_extra_seeds=[3], tune_seeds=[7], teachers=[16, 32], assistant=12, students=[4, 8],
                    map_students=[6], train_size=800, val_size=200, epochs=2,
                    primary=dict(dataset="CIFAR10", student=8, teacher=16, contrast="KD_T16 minus CE", metric="test_best"))
        TUNE.update(students=[4, 8], teacher=16, kd=[(2.0, 0.25), (4.0, 0.5)], ls=[0.1])
    return plan


def make_data(name, plan, a, device, cache={}):
    k = (name, getattr(a, "smoke", False), str(device))      # device is part of the key: smoke switches GPU training <-> CPU bench
    if k not in cache:
        cache[k] = Data(name, plan, a.data_dir, a.cache_dir, device, smoke=getattr(a, "smoke", False), source=getattr(a, "data_source", "tv"))
        d = cache[k]
        print(f"[data] {name}: device={device} | train={len(d.xtr)} val={len(d.xva)} split_sha256={d.split_sha256[:12]}"
              + (f" | identical to v3 split: {d.v3_split_match}" if d.v3_split_match is not None else ""))
    return cache[k]


def cmd_plan(a):
    plan, device = load_plan(a), get_device(); kd = kd_cfg(a.root) or DEFAULT_KD
    print("KD config in use:", kd)
    pr = probe(device); print("probe (s/step train, s/step fwd):", {w: (round(v[0], 4), round(v[1], 4)) for w, v in pr.items()})
    for tier in ("tune", "t1", "t2", "t3"):
        q = build_queue(plan, tier, kd); done = sum(job_done(a.root, j) for j in q)
        print(f"tier {tier:4s}: {len(q):4d} runs, {done:4d} done | ETA remaining ~{fmt_t(eta_seconds([j for j in q if not job_done(a.root, j)], plan, pr))} on this device")


def freeze_protocol(root, plan, kd):
    p = Path(root) / "plan_frozen.json"
    cur = dict(plan=plan, kd_config=kd, code_sha256=CODE_SHA)
    if p.exists():
        old = json.loads(p.read_text())
        if old["plan"] != plan or old["kd_config"] != kd:
            raise SystemExit("Plan or KD config differs from plan_frozen.json. Use a NEW --root for a changed protocol; never mix.")
        if old["code_sha256"] != CODE_SHA:                      # bug fixes are allowed, but traceable
            h = Path(root) / "code_history.json"; hist = json.loads(h.read_text()) if h.exists() else [old["code_sha256"]]
            if CODE_SHA not in hist:
                hist.append(CODE_SHA); atomic_json(h, hist)
            print(f"NOTE: code differs from the frozen run ({old['code_sha256'][:10]} -> {CODE_SHA[:10]}); plan and KD config are unchanged; recorded in code_history.json")
        return
    atomic_json(p, dict(**cur, frozen_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        note="Primary contrast declared here before any test data was opened."))
    print("Protocol frozen ->", p)


def cmd_run(a):
    plan, device = load_plan(a), get_device(); root = Path(a.root); root.mkdir(parents=True, exist_ok=True)
    if device.type != "cuda" and not getattr(a, "smoke", False) and not a.allow_cpu:
        raise SystemExit("No GPU detected. In Colab: Runtime > Change runtime type > T4 GPU. (--allow-cpu overrides; ~100x slower.)")
    kd = kd_cfg(root)
    if a.tier != "tune":
        if kd is None:
            if not a.use_defaults:
                raise SystemExit("No kd_config.json. Run tier 'tune' then `select`, or pass --use-defaults (flagged untuned).")
            kd = dict(DEFAULT_KD)
        freeze_protocol(root, plan, kd)
    else:
        kd = kd or dict(DEFAULT_KD)
    queue = build_queue(plan, a.tier, kd); todo = [j for j in queue if not job_done(root, j)]
    print(f"tier {a.tier}: {len(queue)} runs, {len(todo)} to do | device={device} | code={CODE_SHA[:10]}")
    if not todo:
        return
    pr = probe(device); est = eta_seconds(todo, plan, pr); print(f"estimated time for remaining runs ~{fmt_t(est)}")
    t_start, done = time.perf_counter(), 0
    for n, j in enumerate(todo, 1):
        if a.max_minutes and (time.perf_counter() - t_start) / 60 > a.max_minutes:
            print(f"stopping: --max-minutes {a.max_minutes} reached (resume by rerunning this cell)"); break
        if a.limit and done >= a.limit:
            break
        data = make_data(j["dataset"], plan, a, device)
        try:
            msg = train_job(j, plan, data, root, device)
        except KeyboardInterrupt:
            print("interrupted; completed runs are saved, rerun to resume"); raise
        if SYNC:
            SYNC(f"runs/{j['id']}")                              # push this finished run to Drive immediately
        done += 1; el = time.perf_counter() - t_start
        print(f"[{n}/{len(todo)}] {j['id']}: {msg} | elapsed {fmt_t(el)}, ~{fmt_t(el / done * (len(todo) - done))} left", flush=True)


def load_results(root, prefix=None, tune=False):
    rows = []
    for p in sorted((Path(root) / "runs").rglob("result.json")):
        r = json.loads(p.read_text())
        if not r.get("complete"):
            continue
        if (r["tier"] == "tune") != tune:
            continue
        rows.append(r)
    return rows


def cmd_select(a):
    import pandas as pd
    R = load_results(a.root, tune=True); rows, seen = [], set()
    for r in R:
        c = r["config"]; row = dict(method=c["method"], T=c["T"], w=c["soft_weight"], eps=c["ls_eps"], width=c["width"], seed=c["seed"], val=r["best_val"], src="run")
        rows.append(row); seen.add(tune_key(c["method"], c["width"], c["seed"], c["T"], c["soft_weight"], c["ls_eps"]))
    n_rec = 0
    for r in recovered_rows(a.root):
        if tune_key(r["method"], r["width"], r["seed"], r["T"], r["w"], r["eps"]) not in seen:
            rows.append(dict(method=r["method"], T=r["T"], w=r["w"], eps=r["eps"], width=r["width"], seed=r["seed"], val=r["val"], src="recovered_log")); n_rec += 1
    if not rows:
        raise SystemExit("no tuning results; run --tier tune first")
    plan_ = load_plan(a); pend = [j for j in build_queue(plan_, "tune", DEFAULT_KD) if not job_done(a.root, j)]
    if pend and not getattr(a, "allow_partial", False):
        raise SystemExit(f"{len(pend)} tuning runs are still pending (e.g. {pend[0]['id']}). Finish the tune tier first (or pass --allow-partial).")
    df = pd.DataFrame(rows); df = df[df.width.isin(TUNE["students"])]              # teacher rows are not part of any reference
    kd = df[df.method == "KD"].groupby(["T", "w"]).val.agg(["mean", "count"]).reset_index()
    ls = df[df.method == "LS"].groupby(["eps"]).val.agg(["mean", "count"]).reset_index()
    ce = df[df.method == "CE"].val.mean()
    print(f"rows used: {len(df)} ({n_rec} from recovered log) | CE mean val over students {TUNE['students']}: {ce:.2f}")
    print(kd.to_string(index=False)); print(ls.to_string(index=False))
    bk, bl = kd.sort_values("mean").iloc[-1], ls.sort_values("mean").iloc[-1]
    edge = []
    if bl["eps"] in (min(TUNE["ls"]), max(TUNE["ls"])): edge.append("LS eps at edge of its grid")
    if bk["T"] in (min(t for t, _ in TUNE["kd"]), max(t for t, _ in TUNE["kd"])): edge.append("KD temperature at edge of its grid")
    if bk["w"] in (min(w for _, w in TUNE["kd"]), max(w for _, w in TUNE["kd"])): edge.append("KD weight at edge of its grid")
    cfg = dict(temperature=float(bk["T"]), soft_weight=float(bk["w"]), ls_eps=float(bl["eps"]),
               source="validation-only tuning on tune_seeds, students " + str(TUNE["students"]) + f"; {n_rec} rows recovered from console log",
               tuned_val_kd=float(bk["mean"]), tuned_val_ls=float(bl["mean"]), ce_val=float(ce), edge_warnings=edge)
    atomic_json(Path(a.root) / "kd_config.json", cfg); kd.to_csv(Path(a.root) / "tune_kd.csv", index=False); ls.to_csv(Path(a.root) / "tune_ls.csv", index=False)
    print("selected ->", cfg)
    if edge:
        print("WARNING:", "; ".join(edge), "- the optimum may lie outside the grid; extend TUNE and rerun before freezing.")


# ----------------------------------------------------------------------------- statistics
def paired_stats(d):
    from scipy import stats
    d = np.asarray(d, float); n = len(d); m = d.mean()
    sd = d.std(ddof=1) if n > 1 else float("nan"); se = sd / math.sqrt(n) if n > 1 else float("nan")
    tc = stats.t.ppf(0.975, n - 1) if n > 1 else float("nan")
    if n <= 14:
        signs = np.array(list(itertools.product([1, -1], repeat=n)))
        pm = (signs * d).mean(1)
    else:
        rs = np.random.RandomState(0); pm = (rs.choice([1, -1], size=(20000, n)) * d).mean(1)
    p_perm = float((np.abs(pm) >= abs(m) - 1e-12).mean())
    return dict(n=n, mean_pp=m, sd_pp=sd, ci_low=m - tc * se, ci_high=m + tc * se, dz=(m / sd if sd and sd > 0 else float("nan")),
                wins=int((d > 0).sum()), p_perm=p_perm, p_t=(float(stats.ttest_1samp(d, 0).pvalue) if n > 1 else float("nan")))


def holm(ps):
    ps = np.asarray(ps, float); order = np.argsort(ps); adj = np.empty(len(ps)); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(ps) - rank) * ps[i]); adj[i] = min(1.0, run)
    return adj


def verdict(lo, hi):
    return "positive (CI > 0)" if lo > 0 else ("negative (CI < 0)" if hi < 0 else "inconclusive (CI includes 0)")


def results_frame(root, plan):
    import pandas as pd
    rows = []
    for r in load_results(root):
        c, rd = r["config"], Path(root) / "runs" / r["id"]
        t = json.loads((rd / "test.json").read_text()) if (rd / "test.json").exists() else {}
        f = r.get("fidelity") or {}
        rows.append(dict(id=r["id"], dataset=r["dataset"], seed=c["seed"], width=c["width"], key=c["key"], method=c["method"],
                         params=r["params"], val_best=r["best_val"], val_last=r["last_val"], best_epoch=r["best_epoch"],
                         test_best=t.get("accuracy_best"), test_last=t.get("accuracy_last"),
                         agreement=f.get("agreement_pct"), kl=f.get("kl_t1"), seconds=r["seconds_total"], code=r.get("code_sha256", "")[:10]))
    return pd.DataFrame(rows)


def contrast_list(plan):
    tl = sorted(plan["teachers"]); C = [(f"KD_T{t}", "CE", "KD vs CE") for t in tl] + [(f"KD_T{t}", "LS", "KD vs LS") for t in tl]
    C.append(("LS", "CE", "LS vs CE"))
    if len(tl) > 1:
        C.append((f"KD_T{tl[-1]}", f"KD_T{tl[0]}", "bigger vs smaller teacher"))
    C.append((f"TAKD_T{tl[-1]}_A{plan['assistant']}", f"KD_T{tl[-1]}", "TAKD vs direct KD"))
    return C


def paired_table(df, plan, metric):
    import pandas as pd
    out = []
    for ds, sub in df.groupby("dataset"):
        wide = sub.pivot_table(index=["seed", "width"], columns="key", values=metric)
        for (a_, b_, label) in contrast_list(plan):
            if a_ not in wide or b_ not in wide:
                continue
            for w in sorted(wide.index.get_level_values("width").unique()):
                x = wide.xs(w, level="width")
                d = (x[a_] - x[b_]).dropna()
                if len(d) < 3:
                    continue
                s = paired_stats(d.values)
                out.append(dict(dataset=ds, width=w, contrast=f"{a_} - {b_}", family=label, **s, verdict=verdict(s["ci_low"], s["ci_high"])))
    t = pd.DataFrame(out)
    if len(t):
        P = plan["primary"]; pk = f"KD_T{P['teacher']} - CE"
        t["is_primary"] = (t.dataset == P["dataset"]) & (t.width == P["student"]) & (t.contrast == pk)
        t["p_holm"] = np.nan
        for ds, idx in t[~t.is_primary].groupby("dataset").groups.items():
            t.loc[idx, "p_holm"] = holm(t.loc[idx, "p_perm"].values)
    return t


def cmd_analyze(a):
    import pandas as pd
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plan = load_plan(a); root = Path(a.root); out = root / ("analysis_" + a.split); out.mkdir(exist_ok=True)
    df = results_frame(root, plan); metric = "val_best" if a.split == "val" else "test_best"
    if df.empty or (a.split == "test" and df[metric].isna().all()):
        raise SystemExit("nothing to analyze for this split")
    df = df.dropna(subset=[metric])
    summ = df.groupby(["dataset", "width", "key"]).agg(params=("params", "first"), n=(metric, "count"), mean=(metric, "mean"),
                                                         sd=(metric, "std"), mean_last=("val_last" if a.split == "val" else "test_last", "mean")).reset_index()
    summ.to_csv(out / "summary_by_config.csv", index=False)
    pt = paired_table(df, plan, metric); pt.to_csv(out / "paired_contrasts.csv", index=False)
    P = plan["primary"]
    # ---- figures
    for ds, sub in summ.groupby("dataset"):
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for key, s2 in sub.groupby("key"):
            s2 = s2.sort_values("params"); ax.errorbar(s2.params, s2["mean"], yerr=s2.sd.fillna(0), marker="o", capsize=2, label=key)
        ax.set_xscale("log"); ax.set_xlabel("parameters"); ax.set_ylabel(f"{metric} (%)"); ax.set_title(f"{ds}: accuracy vs size (mean ± SD over seeds)")
        ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(out / f"fig_accuracy_vs_params_{ds}.png", dpi=140); plt.close(fig)
        sp = pt[(pt.dataset == ds) & (pt.family.isin(["KD vs CE", "LS vs CE"]))] if len(pt) else pt
        if len(sp):
            fig, ax = plt.subplots(figsize=(7, 4.5))
            for c, s2 in sp.groupby("contrast"):
                s2 = s2.sort_values("width"); ax.errorbar(s2.width, s2.mean_pp, yerr=[s2.mean_pp - s2.ci_low, s2.ci_high - s2.mean_pp],
                                                           marker="o", capsize=3, label=c, linestyle="--" if c.startswith("LS") else "-")
            ax.axhline(0, color="k", lw=.8); ax.set_xscale("log", base=2); ax.set_xlabel("student width"); ax.set_ylabel("paired gain over CE (pp)")
            ax.set_title(f"{ds}: gain vs CE, 95% t-interval over seeds"); ax.legend(fontsize=7); fig.tight_layout()
            fig.savefig(out / f"fig_gain_vs_width_{ds}.png", dpi=140); plt.close(fig)
    # ---- capacity-gap regression + fidelity (KD vs CE)
    reg = {}
    if len(pt):
        from scipy import stats
        k = pt[pt.family == "KD vs CE"].copy()
        pmap = df.groupby(["dataset", "width"]).params.first().to_dict()
        for ds, g_ in k.groupby("dataset"):
            g_ = g_.copy(); g_["tw"] = g_.contrast.str.extract(r"KD_T(\d+)")[0].astype(int)
            g_["log2_ratio"] = [math.log2(pmap.get((ds, t), np.nan) / pmap[(ds, w)]) for t, w in zip(g_.tw, g_.width)] if all((ds, t) in pmap for t in g_.tw) else np.nan
            g_ = g_.dropna(subset=["log2_ratio"])
            if len(g_) >= 4:
                rho, p = stats.spearmanr(g_.log2_ratio, g_.mean_pp); slope = np.polyfit(g_.log2_ratio, g_.mean_pp, 1)[0]
                reg[ds] = dict(spearman_rho=float(rho), spearman_p=float(p), slope_pp_per_doubling_of_param_ratio=float(slope), n_configs=int(len(g_)))
        fid = df.dropna(subset=["agreement"])
        if len(fid) > 10:
            ce = df[df.key == "CE"].set_index(["dataset", "seed", "width"])[metric]
            fid = fid[fid.key.str.startswith("KD_T")].copy()
            fid["gain"] = [v - ce.get((d_, s_, w_), np.nan) for v, d_, s_, w_ in zip(fid[metric], fid.dataset, fid.seed, fid.width)]
            fid = fid.dropna(subset=["gain"])
            if len(fid) > 10:
                rho, p = stats.spearmanr(fid.agreement, fid.gain); reg["fidelity_vs_gain"] = dict(spearman_rho=float(rho), p=float(p), n=int(len(fid)))
    atomic_json(out / "capacity_gap_regression.json", reg)
    pcs = per_class_analysis(root, df, plan, out) if a.split == "test" else None
    # ---- report
    L = [f"# EdgeVision v4 results ({a.split} split) - auto-generated", "",
         f"Metric: `{metric}`. Campaign `{plan['campaign']}`, code `{CODE_SHA[:10]}`. Values are percentage points (pp) unless stated.",
         f"Code versions among the runs: {sorted(df.code.unique())} (more than one = a bug fix happened mid-campaign; see code_history.json).",
         "Seeds vary initialization/data order; the split is fixed. Intervals are paired t-intervals over seeds. p = exact sign-flip permutation test.", ""]
    if a.split == "val":
        L += ["**These are validation numbers used for model selection. They are exploratory, not a final claim.**", ""]
    pm = pt[pt.is_primary] if len(pt) else pt
    L += ["## Primary contrast (declared in plan_frozen.json before test was opened)", ""]
    if len(pm):
        r = pm.iloc[0]
        L += [f"{P['dataset']}, student W{P['student']}, `{r.contrast}`: mean {r.mean_pp:+.2f} pp, 95% CI [{r.ci_low:+.2f}, {r.ci_high:+.2f}], n={int(r.n)} seeds, "
              f"wins {int(r.wins)}/{int(r.n)}, p_perm={r.p_perm:.4f}, dz={r.dz:.2f} -> **{r.verdict}**", ""]
    else:
        L += ["Not available yet (needs both runs for >=3 seeds).", ""]
    L += ["## All paired contrasts (secondary family, Holm-adjusted p within dataset)", ""]
    if len(pt):
        show = pt.copy()
        for c in ("mean_pp", "ci_low", "ci_high", "dz"):
            show[c] = show[c].map(lambda v: f"{v:+.2f}")
        show["p_perm"] = show.p_perm.map(lambda v: f"{v:.3f}"); show["p_holm"] = show.p_holm.map(lambda v: "-" if pd.isna(v) else f"{v:.3f}")
        L += [show[["dataset", "width", "contrast", "n", "mean_pp", "ci_low", "ci_high", "wins", "p_perm", "p_holm", "verdict"]].to_markdown(index=False), ""]
    if pcs is not None and len(pcs):
        L += ["## Where does KD help? (per-class paired gains, test split)", "",
              "`share_top2` = share of the total gain that sits in the 2 best classes; `spearman_kd_vs_ls_per_class` = do KD and label smoothing help the same classes?", "",
              pcs.round(3).to_markdown(index=False), ""]
    L += ["## Capacity-gap regression (KD-CE gain vs log2 parameter ratio teacher/student)", "", "```", json.dumps(reg, indent=2), "```", "",
          "## Reading rules", "- A gain is only called positive/negative when the 95% interval excludes 0.",
          "- If `KD vs LS` is not positive, the KD gain is not evidence of teacher knowledge beyond label smoothing.",
          "- Fixed split: results do not measure variability across other train/val splits.",
          "- GPU runs are seed-controlled, not bitwise reproducible; they are a separate campaign from the CPU v3 runs.",
          "- CIFAR accuracy says nothing about robots, phones, energy, or other hardware."]
    (out / "REPORT.md").write_text("\n".join(L)); print("\n".join(L[:14])); print("... full report:", out / "REPORT.md")


# ----------------------------------------------------------------------------- gated final test
def cmd_test(a):
    plan, device = load_plan(a), get_device(); root = Path(a.root)
    if not (root / "plan_frozen.json").exists():
        raise SystemExit("plan_frozen.json missing: run at least one confirmation tier first.")
    if not a.confirm_protocol_frozen:
        raise SystemExit("Pass --confirm-protocol-frozen after you have read plan_frozen.json (primary contrast, KD config).")
    kd = json.loads((root / "plan_frozen.json").read_text())["kd_config"]
    for tier in a.tiers.split(","):
        q = build_queue(plan, tier, kd); miss = [j["id"] for j in q if not is_done(root, j["id"])]
        if miss:
            raise SystemExit(f"tier {tier}: {len(miss)} runs unfinished (e.g. {miss[0]}). Finish before opening test.")
    opened, n_new = [], 0
    for tier in a.tiers.split(","):
        for j in build_queue(plan, tier, kd):
            rd = root / "runs" / j["id"]
            if (rd / "test.json").exists():
                continue
            data = make_data(j["dataset"], plan, a, device); xt, yt = data.test_tensors(); res = {}
            if not (root / f"test_labels_{j['dataset']}.npy").exists():
                np.save(root / f"test_labels_{j['dataset']}.npy", yt.cpu().numpy().astype(np.int16))
            for which in ("best", "last"):
                m, r = load_model(rd, data.classes, which, device); lg = predict_logits(m, data, xt)
                res[f"accuracy_{which}"] = acc_of(lg, yt)
                np.save(rd / f"test_pred_{which}.npy", lg.argmax(1).cpu().numpy().astype(np.int16))
            res.update(best_val=r["best_val"], checkpoint_sha256=hashlib.sha256((rd / "best.pt").read_bytes()).hexdigest(),
                       opened_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
            atomic_json(rd / "test.json", res); opened.append(j["id"]); n_new += 1
    log = root / "test_opened.json"; prev = json.loads(log.read_text()) if log.exists() else []
    prev.append(dict(utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), tiers=a.tiers, new_runs=n_new)); atomic_json(log, prev)
    print(f"test evaluated for {n_new} runs (each run's test.json is written once and never overwritten)")


# ----------------------------------------------------------------------------- INT8 study (PTQ accuracy + latency)
def fold_bn(conv, bn):
    s = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    return conv.weight * s.view(-1, 1, 1, 1), bn.bias - bn.running_mean * s


def qdq_act(x, lo, hi):
    sc = max(hi - lo, 1e-8) / 255.0; zp = round(-lo / sc)
    return (torch.clamp(torch.round(x / sc) + zp, 0, 255) - zp) * sc


def qdq_w(w):
    sc = w.abs().amax(tuple(range(1, w.dim()))).clamp_min(1e-8) / 127.0; sc = sc.view(-1, *([1] * (w.dim() - 1)))
    return torch.clamp(torch.round(w / sc), -127, 127) * sc


class SimQuant:
    """From-scratch INT8 PTQ simulation: BN folded, per-channel symmetric int8 weights, per-tensor uint8 activations."""
    def __init__(self, m, calib):
        f = m.features; self.w1, self.b1 = fold_bn(f[0], f[1]); self.w2, self.b2 = fold_bn(f[4], f[5])
        self.fw, self.fb = m.classifier.weight.detach(), m.classifier.bias.detach()
        self.w1, self.b1, self.w2, self.b2 = [t.detach() for t in (self.w1, self.b1, self.w2, self.b2)]
        self.obs = {}; self.forward(calib, observe=True)
        self.q1, self.q2, self.qf = qdq_w(self.w1), qdq_w(self.w2), qdq_w(self.fw)

    def _seen(self, k, t):
        lo, hi = float(t.min()), float(t.max()); o = self.obs.get(k, (lo, hi)); self.obs[k] = (min(o[0], lo), max(o[1], hi))

    def forward(self, x, observe=False, quant=False):
        w1, w2, fw = (self.q1, self.q2, self.qf) if quant else (self.w1, self.w2, self.fw)
        if observe: self._seen("in", x)
        if quant: x = qdq_act(x, *self.obs["in"])
        y = F.relu(F.conv2d(x, w1, self.b1, padding=1))
        if observe: self._seen("a1", y)
        if quant: y = qdq_act(y, *self.obs["a1"])
        y = F.max_pool2d(y, 2); y = F.relu(F.conv2d(y, w2, self.b2, padding=1))
        if observe: self._seen("a2", y)
        if quant: y = qdq_act(y, *self.obs["a2"])
        y = F.max_pool2d(y, 2).mean((2, 3))
        if observe: self._seen("g", y)
        if quant: y = qdq_act(y, *self.obs["g"])
        return F.linear(y, fw, self.fb)


def real_int8(model, calib, engine):
    """Backend INT8 via torch.ao eager quantization (returns (fused_fp32, int8) or (None, reason))."""
    import warnings
    try:
        warnings.filterwarnings("ignore")                     # torch.ao eager API is deprecated upstream; works but is noisy
        import torch.ao.quantization as tq
        if engine not in torch.backends.quantized.supported_engines:
            return None, f"engine {engine} unsupported: {torch.backends.quantized.supported_engines}"
        torch.backends.quantized.engine = engine
        fused = copy.deepcopy(model).eval()
        tq.fuse_modules(fused, [["features.0", "features.1", "features.2"], ["features.4", "features.5", "features.6"]], inplace=True)
        class QW(nn.Module):
            def __init__(s, m):
                super().__init__(); s.quant = tq.QuantStub(); s.model = m; s.dequant = tq.DeQuantStub()
            def forward(s, x): return s.dequant(s.model(s.quant(x)))
        q = QW(copy.deepcopy(fused)).eval(); q.qconfig = tq.get_default_qconfig(engine); tq.prepare(q, inplace=True)
        with torch.no_grad():
            for i in range(0, len(calib), 100): q(calib[i:i + 100])
        return (fused, tq.convert(q, inplace=False).eval()), "ok"
    except Exception as e:                                    # torch.ao eager API is being deprecated upstream
        return None, f"{type(e).__name__}: {str(e)[:160]}"


def timeit(variants, rounds, repeats, warmup, x):
    rng = random.Random(2026); res = {k: [] for k in variants}
    with torch.inference_mode():
        for m in variants.values():
            for _ in range(warmup): m(x)
        for _ in range(rounds):
            order = list(variants); rng.shuffle(order)
            for k in order:
                t = time.perf_counter()
                for _ in range(repeats): variants[k](x)
                res[k].append(1000 * (time.perf_counter() - t) / repeats)
    return {k: float(np.median(v)) for k, v in res.items()}


def cmd_bench(a):
    import pandas as pd
    plan = load_plan(a); root = Path(a.root); torch.set_num_threads(a.threads)
    device = torch.device("cpu"); data = make_data("CIFAR10", plan, a, device)
    rng = np.random.default_rng(2026); cal_idx = rng.permutation(len(data.xtr))[:1000]
    calib = data.norm(data.xtr[cal_idx]); xv = data.norm(data.xva); yv = data.yva
    rows, lat = [], []
    engine = a.engine; probe_msg = None
    for r in load_results(root):
        if r["dataset"] != "CIFAR10" or r["config"]["key"] not in ("CE", "LS") and not r["config"]["key"].startswith("KD_T"):
            continue
        rd = root / "runs" / r["id"]; m, _ = load_model(rd, 10, "best", "cpu")
        with torch.no_grad():
            fp = acc_of(m(xv), yv); sq = SimQuant(m, calib)
            ref = sq.forward(xv); assert (ref - m(xv)).abs().max() < 1e-3, "folded-BN path disagrees with model"
            sim = acc_of(sq.forward(xv, quant=True), yv)
        row = dict(id=r["id"], seed=r["config"]["seed"], width=r["config"]["width"], key=r["config"]["key"], params=r["params"],
                   macs=macs_of(r["config"]["width"]), fp32_bytes=payload_bytes(r["config"]["width"]), int8_bytes=payload_bytes(r["config"]["width"], int8=True),
                   fp32_file_bytes=state_bytes(m), fp32_val=fp, sim_int8_val=sim, sim_drop_pp=sim - fp)
        ri, msg = real_int8(m, calib, engine)
        if ri is not None:
            fused, q = ri
            with torch.no_grad():
                row["fused_maxabs_logit_diff"] = float((fused(xv[:500]) - m(xv[:500])).abs().max())
                row["real_int8_val"] = acc_of(q(xv), yv); row["real_drop_pp"] = row["real_int8_val"] - fp
            row["int8_file_bytes"] = state_bytes(q)
            if r["config"]["seed"] == plan["seeds"][0] and r["config"]["key"] in ("CE", "KD_T" + str(plan["primary"]["teacher"])):
                x1 = torch.randn(a.batch, 3, 32, 32)
                t = timeit({"fp32_unfused": m, "fp32_fused": fused, "int8_fused": q}, a.rounds, a.repeats, a.warmup, x1)
                buf = io.BytesIO(); torch.save(q.state_dict(), buf)
                lat.append(dict(id=r["id"], width=r["config"]["width"], key=r["config"]["key"], macs=macs_of(r["config"]["width"]),
                                cpu=env_info()["cpu"], **{f"ms_{k}": v for k, v in t.items()},
                                speed_ratio_fused_fp32_vs_unfused=t["fp32_unfused"] / t["fp32_fused"],
                                speed_ratio_int8_vs_fused_fp32=t["fp32_fused"] / t["int8_fused"],
                                speed_ratio_int8_vs_unfused=t["fp32_unfused"] / t["int8_fused"], int8_file_bytes=len(buf.getvalue()), int8_payload_bytes=payload_bytes(r["config"]["width"], int8=True), fp32_payload_bytes=payload_bytes(r["config"]["width"])))
        else:
            probe_msg = msg
        rows.append(row)
    out = root / "bench"; out.mkdir(exist_ok=True)
    df = pd.DataFrame(rows); df.to_csv(out / "ptq_accuracy_per_run.csv", index=False)
    if lat:
        pd.DataFrame(lat).to_csv(out / "latency_controls.csv", index=False)
    summ = df.groupby(["width", "key"]).agg(n=("fp32_val", "count"), fp32=("fp32_val", "mean"), sim_drop=("sim_drop_pp", "mean"),
                                            sim_drop_sd=("sim_drop_pp", "std")).reset_index()
    print(summ.to_string(index=False)); summ.to_csv(out / "ptq_summary.csv", index=False)
    if "real_int8_val" in df and "int8_bytes" in df:                 # accuracy per BYTE: does a wider INT8 net beat a narrower FP32 net?
        g = df.groupby(["width", "key"]).agg(fp32_bytes=("fp32_bytes", "mean"), fp32_acc=("fp32_val", "mean"),
                                            int8_bytes=("int8_bytes", "mean"), int8_acc=("real_int8_val", "mean"), n=("fp32_val", "count")).reset_index()
        pts = [dict(precision="fp32", width=r_.width, key=r_.key, bytes=r_.fp32_bytes, acc=r_.fp32_acc, n=r_.n) for r_ in g.itertuples()] + \
              [dict(precision="int8", width=r_.width, key=r_.key, bytes=r_.int8_bytes, acc=r_.int8_acc, n=r_.n) for r_ in g.itertuples()]
        P_ = pd.DataFrame(pts)
        P_["on_frontier"] = [not ((P_.bytes <= b_) & (P_.acc >= c_) & ((P_.bytes < b_) | (P_.acc > c_))).any() for b_, c_ in zip(P_.bytes, P_.acc)]
        P_.to_csv(out / "accuracy_per_byte.csv", index=False)
        fr = P_[P_.on_frontier].sort_values("bytes")
        print("\nPareto frontier (accuracy vs deployed payload bytes; validation):\n" + fr.to_string(index=False))
        try:
            import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(7, 4.5))
            for prec, mk in (("fp32", "o"), ("int8", "s")):
                q_ = P_[P_.precision == prec]; ax.scatter(q_.bytes, q_.acc, marker=mk, label=prec, alpha=.7)
            ax.plot(fr.bytes, fr.acc, "k--", lw=1, label="frontier"); ax.set_xscale("log"); ax.set_xlabel("deployed parameter payload (bytes)")
            ax.set_ylabel("validation accuracy (%)"); ax.legend(); fig.tight_layout(); fig.savefig(out / "fig_accuracy_per_byte.png", dpi=140); plt.close(fig)
        except Exception as e:
            print("figure skipped:", e)
    if probe_msg:
        print("NOTE: backend INT8 unavailable here ->", probe_msg, "\n      simulated-INT8 accuracy was still computed; latency needs the backend.")
    atomic_json(out / "bench_meta.json", dict(env=env_info(), threads=a.threads, batch=a.batch, engine=engine, backend_status=probe_msg or "ok",
                                              definition="forward only, median of round means, randomized order; seed-controlled models"))
    # paired PTQ-damage contrast (CE vs KD vs LS) per width, validation only
    from scipy import stats
    wide = df.pivot_table(index=["seed", "width"], columns="key", values="sim_drop_pp"); res = []
    for k in [c for c in wide.columns if c != "CE"]:
        for w in sorted(wide.index.get_level_values("width").unique()):
            d = (wide.xs(w, level="width")[k] - wide.xs(w, level="width")["CE"]).dropna()
            if len(d) >= 3:
                s = paired_stats(d.values); res.append(dict(width=w, contrast=f"drop({k}) - drop(CE)", **s, verdict=verdict(s["ci_low"], s["ci_high"])))
    if res:
        pd.DataFrame(res).to_csv(out / "ptq_paired_damage.csv", index=False); print(pd.DataFrame(res)[["width", "contrast", "n", "mean_pp", "ci_low", "ci_high", "verdict"]].to_string(index=False))


def cmd_latency(a):
    """Weights-independent timing sweep: where does backend INT8 start to beat FP32 on THIS cpu? Run on every machine you can."""
    import csv
    torch.set_num_threads(a.threads); widths = [int(x) for x in a.widths.split(",")]; batches = [int(x) for x in a.batches.split(",")]
    cpu = env_info()["cpu"]; rows = []
    for w in widths:
        torch.manual_seed(0); m = WidthCNN(w, 10); m.train()
        with torch.no_grad():
            for _ in range(5): m(torch.randn(64, 3, 32, 32))          # non-trivial BN statistics
        m.eval(); ri, msg = real_int8(m, torch.randn(300, 3, 32, 32), a.engine)
        for b in batches:
            x = torch.randn(b, 3, 32, 32); v = {"fp32_unfused": m}
            if ri is not None:
                v.update(fp32_fused=ri[0], int8_fused=ri[1])
            t = timeit(v, a.rounds, a.repeats, a.warmup, x)
            row = dict(cpu=cpu, torch=torch.__version__, threads=a.threads, engine=a.engine, width=w, macs=macs_of(w), params=n_params(m),
                       batch=b, backend=msg, **{f"ms_{k}": round(val, 5) for k, val in t.items()})
            if ri is not None:
                row["int8_vs_fused_fp32"] = round(t["fp32_fused"] / t["int8_fused"], 3)       # >1 means INT8 faster
                row["fused_vs_unfused"] = round(t["fp32_unfused"] / t["fp32_fused"], 3)
            rows.append(row); print({k: row[k] for k in ("width", "macs", "batch", "ms_fp32_unfused") if k in row}, row.get("int8_vs_fused_fp32"), flush=True)
    keys = sorted({k for r in rows for k in r}); out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys); wr.writeheader(); wr.writerows(rows)
    for b in batches:
        sel = [r for r in rows if r["batch"] == b and "int8_vs_fused_fp32" in r]
        win = [r["width"] for r in sel if r["int8_vs_fused_fp32"] > 1.0]
        stable = [r["width"] for i, r in enumerate(sel) if all(x["int8_vs_fused_fp32"] > 1.0 for x in sel[i:])]
        print(f"batch {b}: INT8 faster at widths {win}; stays faster from width {min(stable) if stable else 'never (in tested range)'}")
    print("saved", out, "| cpu:", cpu)


def per_class_analysis(root, df, plan, out):
    """Where does KD help? Per-class paired gains from the stored test predictions (test split only)."""
    import pandas as pd
    from scipy import stats
    rows, sums = [], []
    for ds in df.dataset.unique():
        lp = Path(root) / f"test_labels_{ds}.npy"
        if not lp.exists():
            continue
        y = np.load(lp); C = int(y.max()) + 1; acc = {}
        for r in df[df.dataset == ds].itertuples():
            pp = Path(root) / "runs" / r.id / "test_pred_best.npy"
            if pp.exists():
                pr = np.load(pp); acc[(r.seed, r.width, r.key)] = np.array([100.0 * (pr[y == c] == c).mean() for c in range(C)])
        for (a_, b_, label) in contrast_list(plan):
            if label not in ("KD vs CE", "LS vs CE") or not a_.startswith(("KD", "LS")):
                continue
            for w in sorted({k[1] for k in acc}):
                g = [acc[(s_, w, a_)] - acc[(s_, w, b_)] for s_ in {k[0] for k in acc} if (s_, w, a_) in acc and (s_, w, b_) in acc]
                if len(g) < 3:
                    continue
                m = np.mean(g, 0)
                for c in range(C):
                    rows.append(dict(dataset=ds, width=w, contrast=f"{a_} - {b_}", cls=c, mean_gain_pp=m[c], n=len(g)))
    if not rows:
        return None
    pc = pd.DataFrame(rows); pc.to_csv(out / "per_class_gains.csv", index=False)
    for (ds, w), g in pc.groupby(["dataset", "width"]):
        kd = g[g.contrast.str.startswith("KD")]; ls = g[g.contrast.str.startswith("LS")]
        for cname, kk in kd.groupby("contrast"):
            row = dict(dataset=ds, width=w, contrast=cname, total_gain_pp=kk.mean_gain_pp.sum() / len(kk),
                       n_classes_helped=int((kk.mean_gain_pp > 0).sum()), n_classes=len(kk),
                       share_top2=(float(np.sort(kk.mean_gain_pp.values)[-2:].sum() / kk.mean_gain_pp.sum()) if kk.mean_gain_pp.sum() > 0 else float("nan")))
            if len(ls) == len(kk) and len(kk) > 3:
                m_ = kk.merge(ls, on="cls", suffixes=("_kd", "_ls")); rho, p = stats.spearmanr(m_.mean_gain_pp_kd, m_.mean_gain_pp_ls)
                row.update(spearman_kd_vs_ls_per_class=float(rho), spearman_p=float(p))
            sums.append(row)
    ps = pd.DataFrame(sums); ps.to_csv(out / "per_class_summary.csv", index=False); return ps


# ----------------------------------------------------------------------------- persistence: local work dir <-> Drive store
# Training reads/writes a LOCAL folder (fast, reliable). Every finished run is copied to the Drive folder right away
# (direct copy, result.json last = completion marker), `restore` rebuilds the local folder after a runtime reset,
# `verify` compares both sides, `backup` makes a zip you can download.
SKIP_NAMES = {".pushed.json", ".restored"}


def _is_data_file(p):
    return p.is_file() and not p.name.endswith(".tmp") and p.name not in SKIP_NAMES


def _manifest(work):
    p = Path(work) / ".pushed.json"
    return json.loads(p.read_text()) if p.exists() else {}


def check_store(store):
    st = Path(store)
    if str(st).startswith("/content/drive") and not Path("/content/drive/MyDrive").exists():
        raise SystemExit("Google Drive is not mounted. Run the SESSION START cell (drive.mount) first.")
    st.mkdir(parents=True, exist_ok=True)
    probe_f = st / ".write_test"; probe_f.write_text("ok"); probe_f.unlink()


def restore(store, work, force=False):
    work, store = Path(work), Path(store); work.mkdir(parents=True, exist_ok=True); marker = work / ".restored"
    if marker.exists() and not force:
        return
    n = tot = 0; man = _manifest(work)
    for p in sorted(store.rglob("*")):
        if not _is_data_file(p):
            continue
        rel = p.relative_to(store); t = work / rel; tot += 1
        if not t.exists() or t.stat().st_size != p.stat().st_size:
            t.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(p, t); n += 1
        man[str(rel)] = [t.stat().st_size, t.stat().st_mtime_ns]
    atomic_json(work / ".pushed.json", man); marker.write_text(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    print(f"[restore] Drive -> local: {n} files copied, {tot} files on Drive ({store})")


def push(work, store, only=None):
    work, store = Path(work), Path(store); man = _manifest(work); todo = []
    targets = [work / o for o in only] if only else [work]
    for r in targets:
        for p in ([r] if r.is_file() else sorted(r.rglob("*"))):
            if not _is_data_file(p):
                continue
            rel = str(p.relative_to(work)); sig = [p.stat().st_size, p.stat().st_mtime_ns]
            if man.get(rel) != sig:
                todo.append((rel, p, sig))
    todo.sort(key=lambda x: (Path(x[0]).parent.as_posix(), Path(x[0]).name == "result.json", x[0]))   # result.json last in its folder
    for rel, p, sig in todo:
        t = store / rel; t.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(p, t)
        if t.stat().st_size != sig[0]:
            raise RuntimeError(f"copy to Drive failed for {rel}")
        man[rel] = sig
    if hasattr(os, "sync"):
        os.sync()
    atomic_json(work / ".pushed.json", man)
    return len(todo)


def cmd_restore(a):
    print("restore finished")


def cmd_verify(a):
    work, store = Path(a.root), Path(a.store or a.root)
    ok, bad = 0, []
    for p in sorted(work.rglob("*")):
        if not _is_data_file(p):
            continue
        t = store / p.relative_to(work)
        if t.exists() and t.stat().st_size == p.stat().st_size:
            ok += 1
        else:
            bad.append(str(p.relative_to(work)))
    print(f"[verify] {ok} files present on Drive with the right size, {len(bad)} missing or different")
    for b in bad[:15]:
        print("   missing:", b)
    if bad:
        print("Not everything is on Drive yet: rerun the SAVE cell (or any pipeline cell, they sync at the end).")
    else:
        print("OK: everything in the local folder is on Drive (as seen after remount, this is the cloud state).")


def cmd_backup(a):
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    base = str(out.with_suffix("")); zp = shutil.make_archive(base, "zip", root_dir=a.root)
    print("backup written:", zp, f"({Path(zp).stat().st_size / 1e6:.1f} MB)")


def cmd_cache_data(a):
    """Copy the CIFAR archives to Drive ONCE (separate from results, so a slow upload can never hold results back)."""
    cdir = Path(a.cache_dir); cdir.mkdir(parents=True, exist_ok=True); n = 0
    for p in sorted(Path(a.data_dir).glob("*.tar.gz")):
        t = cdir / p.name
        if not t.exists() or t.stat().st_size != p.stat().st_size:
            t0 = time.perf_counter(); shutil.copyfile(p, t); n += 1
            print(f"copied {p.name} ({p.stat().st_size / 1e6:.0f} MB) in {time.perf_counter() - t0:.0f}s")
    if hasattr(os, "sync"):
        os.sync()
    print(f"{n} archive(s) copied; cache folder now holds:", [x.name for x in cdir.glob('*.tar.gz')])


def cmd_prepare_data(a):
    """Download CIFAR once (prints whether the split equals v3), then cache the archives on Drive."""
    plan, device = load_plan(a), get_device()
    for n in ["CIFAR10"] + (["CIFAR100"] if a.also_cifar100 else []):
        make_data(n, plan, a, device)
    if a.cache_dir and not getattr(a, "smoke", False):
        cmd_cache_data(a)


def cmd_status(a):
    plan = load_plan(a); kd = kd_cfg(a.root); print(f"EdgeVision v{VERSION} | code {CODE_SHA[:10]} | work={a.root} | store={a.store}")
    print("kd_config.json:", "present " + json.dumps({k: kd[k] for k in ("temperature", "soft_weight", "ls_eps")}) if kd else "missing (run select)",
          "| plan_frozen.json:", (Path(a.root) / "plan_frozen.json").exists(), "| test opened:", (Path(a.root) / "test_opened.json").exists(),
          "| recovered_tune.json:", (Path(a.root) / "recovered_tune.json").exists())
    for tier in ("tune", "t1", "t2", "t3"):
        q = build_queue(plan, tier, kd or DEFAULT_KD); d = sum(job_done(a.root, j) for j in q)
        print(f"  tier {tier:4s}: {d:4d} / {len(q):4d} done" + ("  <- complete" if d == len(q) else ""))
    n_local = sum(1 for p in Path(a.root).rglob("*") if _is_data_file(p)) if Path(a.root).exists() else 0
    print(f"  files in work folder: {n_local}")
    if a.store:
        n_store = sum(1 for p in Path(a.store).rglob("*") if _is_data_file(p)); print(f"  files on Drive store: {n_store}")


# ----------------------------------------------------------------------------- smoke (synthetic data, ~1-3 min)
def cmd_smoke(a):
    a.smoke = True; a.use_defaults = False; a.max_minutes = 0; a.limit = 0; a.allow_cpu = True
    for tier in ("tune",):
        a.tier = tier; cmd_run(a)
    cmd_select(a)
    for tier in ("t1", "t3"):
        a.tier = tier; cmd_run(a)
    a.split = "val"; cmd_analyze(a)
    a.tiers = "t1,t3"; a.confirm_protocol_frozen = True; cmd_test(a)
    a.split = "test"; cmd_analyze(a)
    a.threads, a.batch, a.rounds, a.repeats, a.warmup, a.engine = 1, 1, 3, 20, 5, "x86"; cmd_bench(a)
    print("\nSMOKE TEST PASSED (synthetic data: numbers are meaningless, only the pipeline is checked)")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    def common(sp):
        sp.add_argument("--root", required=True, help="persistent folder (Drive). With --work it is only the store; training uses --work")
        sp.add_argument("--work", default=None, help="local working folder (recommended in Colab: /content/ev4_work/gpu_v4)")
        sp.add_argument("--data-dir", default="/content/data"); sp.add_argument("--data-source", choices=["tv", "hf"], default="tv")
        sp.add_argument("--cache-dir", default=None, help="Drive folder that keeps the CIFAR archives"); sp.add_argument("--smoke", action="store_true")
    sub.add_parser("env")
    for n in ("plan",):
        common(sub.add_parser(n))
    r = sub.add_parser("run"); common(r); r.add_argument("--tier", required=True, choices=["tune", "t1", "t2", "t3"])
    r.add_argument("--max-minutes", type=float, default=0); r.add_argument("--limit", type=int, default=0); r.add_argument("--use-defaults", action="store_true"); r.add_argument("--allow-cpu", action="store_true")
    s = sub.add_parser("select"); common(s); s.add_argument("--allow-partial", action="store_true")
    an = sub.add_parser("analyze"); common(an); an.add_argument("--split", choices=["val", "test"], default="val")
    t = sub.add_parser("test"); common(t); t.add_argument("--tiers", default="t1"); t.add_argument("--confirm-protocol-frozen", action="store_true")
    b = sub.add_parser("bench"); common(b)
    b.add_argument("--threads", type=int, default=1); b.add_argument("--batch", type=int, default=1); b.add_argument("--engine", default="x86")
    b.add_argument("--rounds", type=int, default=15); b.add_argument("--repeats", type=int, default=300); b.add_argument("--warmup", type=int, default=100)
    lt = sub.add_parser("latency"); lt.add_argument("--out", default="latency_sweep.csv"); lt.add_argument("--widths", default="4,6,8,12,16,24,32,48,64,96,128")
    lt.add_argument("--batches", default="1,16"); lt.add_argument("--threads", type=int, default=1); lt.add_argument("--engine", default="x86")
    lt.add_argument("--rounds", type=int, default=9); lt.add_argument("--repeats", type=int, default=100); lt.add_argument("--warmup", type=int, default=30)
    sm = sub.add_parser("smoke"); common(sm)
    for n in ("status", "restore", "verify", "cache-data"):
        common(sub.add_parser(n))
    pdp = sub.add_parser("prepare-data"); common(pdp); pdp.add_argument("--also-cifar100", action="store_true")
    bk = sub.add_parser("backup"); common(bk); bk.add_argument("--out", default="/content/ev4_backup.zip")
    a = p.parse_args()
    global SYNC
    a.store = None
    if a.cmd not in ("env", "latency") and getattr(a, "work", None):
        a.store, a.root = a.root, a.work
        if a.cmd != "cache-data":
            check_store(a.store); restore(a.store, a.root, force=(a.cmd == "restore"))
            SYNC = lambda rel: push(a.root, a.store, [rel])
    {"status": cmd_status, "restore": cmd_restore, "verify": cmd_verify, "backup": cmd_backup, "cache-data": cmd_cache_data,
     "prepare-data": cmd_prepare_data, "env": cmd_env, "plan": cmd_plan, "run": cmd_run, "select": cmd_select, "analyze": cmd_analyze, "test": cmd_test,
     "bench": cmd_bench, "latency": cmd_latency, "smoke": cmd_smoke}[a.cmd](a)
    if a.store and a.cmd not in ("verify", "backup", "cache-data", "restore", "status", "prepare-data"):
        n = push(a.root, a.store); print(f"[sync] {n} file(s) pushed to Drive store {a.store}")


if __name__ == "__main__":
    main()
