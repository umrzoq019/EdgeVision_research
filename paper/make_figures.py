"""Regenerate the paper's figures from the raw per-seed results in this repository.

Run from the repository root:  python paper/make_figures.py
Needs only pandas and matplotlib (no PyTorch, no checkpoints).
"""
from pathlib import Path
import json
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullFormatter


def log_params_axis(ax):
    ax.set_xscale("log"); ax.set_xlim(800, 120000)
    ax.xaxis.set_major_locator(FixedLocator([1e3, 1e4, 1e5]))
    ax.set_xticklabels(["1K", "10K", "100K"]); ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Trainable parameters (log scale)")

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)


def widthcnn_params(w, classes=10):
    """Trainable parameters of the v3 WidthCNN (conv w, conv 1.5w, BN, linear)."""
    s = w * 3 // 2
    return 3 * w * 9 + 2 * w + w * s * 9 + 2 * s + s * classes + classes


V2_PARAMS = {"SmallCNNv2": 75946, "TinyCNNv2": 4218, "NanoCNNv2": 1250}
assert widthcnn_params(8) == V2_PARAMS["NanoCNNv2"] and widthcnn_params(16) == V2_PARAMS["TinyCNNv2"]

v2 = pd.read_csv(ROOT / "v2/results/analysis/all_multiseed_results.csv")
v3 = pd.read_csv(ROOT / "v3/results/pilot_v1/validation_per_seed.csv")
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

# Figure 1: accuracy against parameter count (log scale), one dot per seed
fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=False)
ax = axes[0]
base = v2[v2["type"] == "baseline"]
for name, g in base.groupby("model"):
    p = V2_PARAMS[name]
    ax.scatter([p] * len(g), g["test_accuracy"], color="#1f6feb", s=22, alpha=0.8, zorder=3)
    ax.errorbar(p, g["test_accuracy"].mean(), yerr=g["test_accuracy"].std(ddof=1), fmt="D", color="black", ms=6, capsize=4, zorder=4)
    ax.annotate(name.replace("CNNv2", ""), (p, g["test_accuracy"].mean()), textcoords="offset points", xytext=(9, 4))
log_params_axis(ax); ax.set_ylabel("Test accuracy (%)")
ax.set_title("(a) v2: test accuracy, 3 seeds\n9,000 train images, 1,000 test images", fontsize=10)
ax = axes[1]
ce = v3[(v3["teacher"] == "CE") & v3["complete"]]
for model, g in ce.groupby("model"):
    p = widthcnn_params(int(model[1:]))
    ax.scatter([p] * len(g), g["best_validation_accuracy_percent"], color="#d97706", s=22, alpha=0.8, zorder=3)
    ax.errorbar(p, g["best_validation_accuracy_percent"].mean(), yerr=g["best_validation_accuracy_percent"].std(ddof=1), fmt="D", color="black", ms=6, capsize=4, zorder=4)
    ax.annotate(model, (p, g["best_validation_accuracy_percent"].mean()), textcoords="offset points", xytext=(9, 4))
log_params_axis(ax); ax.set_ylabel("Best validation accuracy (%)")
ax.set_title("(b) v3 pilot: validation accuracy, 3 seeds\n9,000 train images, 1,000 validation images", fontsize=10)
fig.tight_layout(); fig.savefig(OUT / "fig1_accuracy_vs_parameters.png", dpi=200); plt.close(fig)

# Figure 2: paired KD gain (KD minus matched plain training) per seed
pairs = []
pst = json.loads((ROOT / "v2/results/analysis/paired_statistics.json").read_text())["NanoCNNv2_distilled - NanoCNNv2"]
pairs.append(("Nano ← Small\n(v2, test)", pst["differences_pp"], "#1f6feb"))
for student, teacher in [("W8", "W32"), ("W8", "W64"), ("W16", "W32"), ("W16", "W64")]:
    s = v3[(v3["model"] == student) & v3["complete"]].set_index(["seed", "teacher"])["best_validation_accuracy_percent"]
    gains = [round(s[(seed, teacher)] - s[(seed, "CE")], 2) for seed in (42, 123, 456)]
    pairs.append((f"{student} ← {teacher}\n(v3 pilot, val.)", gains, "#d97706"))
fig, ax = plt.subplots(figsize=(8, 3.6))
for i, (label, gains, color) in enumerate(pairs):
    ax.scatter([i - 0.08, i, i + 0.08][:len(gains)], gains, color=color, s=26, zorder=3)
    ax.plot([i - 0.2, i + 0.2], [sum(gains) / len(gains)] * 2, color="black", lw=2, zorder=4)
ax.axhline(0, color="grey", ls="--", lw=1)
ax.set_xticks(range(len(pairs)), [p[0] for p in pairs])
ax.set_ylabel("KD minus plain training (pp)")
ax.set_title("Paired distillation gain per seed (dots: seeds 42, 123, 456 left to right) and mean (bar)", fontsize=10)
fig.tight_layout(); fig.savefig(OUT / "fig2_kd_paired_gains.png", dpi=200); plt.close(fig)
print("Wrote", *sorted(p.name for p in OUT.glob("*.png")))
for label, gains, _ in pairs:
    print(label.replace("\n", " "), gains, round(sum(gains) / len(gains), 3))
print("W32", widthcnn_params(32), "W64", widthcnn_params(64))
