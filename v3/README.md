# v3: width-family campaign

Models are `WidthCNN-w` (`src/research.py`): conv with *w* channels, conv with 1.5*w* channels, BatchNorm, ReLU, max-pooling, global average pooling, linear. W8 and W16 have the same architectures as v2's NanoCNNv2 and TinyCNNv2.

## Contents

| Path | What it is |
|---|---|
| `src/research.py` | Training, distillation, evaluation and quantization commands |
| `src/legacy_models.py` | v2 model definitions, so v3 can load v2 checkpoints |
| `src/campaign_control.py` | Runs a planned campaign, checking environment and source hashes before loading data |
| `src/validated_analysis.py` | Analysis that rejects mixed protocols, duplicate seeds and incomplete runs |
| `src/benchmark_controls.py` | INT8 benchmark with unfused FP32, fused FP32 and fused INT8 (not yet run on real checkpoints) |
| `results/pilot_v1/` | Pilot plan, per-seed validation results, summary, paired KD gains and figures |
| `docs/PROJECT_AUDIT_2026-10-27.md` | Audit that recomputed every pilot number and estimated the remaining compute |
| `docs/ANALYSIS_POLICY_2026-10-27.md` | Rules for reporting, written after the pilot (not a preregistration) |
| `docs/GUIDE.md`, `docs/CONTINUE_HERE.md` | How the campaign was run on Colab |

## Status

- **Pilot (`pilot_v1`):** 24 of 24 runs complete. CIFAR-10, 9,000 train and 1,000 validation images, 30 epochs, seeds 42, 123 and 456. Test set not opened.
- **Confirmation (`confirm_v1`):** stopped at 2 of 80 runs (W8 and W16 plain training, seed 42: best validation 49.38% and 56.64%). Superseded by v4.

Checkpoints and per-run progress files are kept on Google Drive under `MyDrive/EdgeVision/research_v3/`.
