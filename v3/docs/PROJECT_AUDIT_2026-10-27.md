# EdgeVision project audit — 27 October 2026

**Readiness: Needs revision before a research submission. Review completeness: Partial for runtime verification; current code/metadata analysis completed within the stated scope.** Repairs are supplied and metadata/queue checks executed. No new model training, checkpoint tensor deserialization, or INT8 conversion was run during this audit because this workspace has no PyTorch/GPU.

## Decision and immediate next action

The v3 pilot is a coherent controlled experiment and its reported means are correct. W16 gains from KD are small and positive across the three seeds; W8 does not improve on average. These are exploratory best-validation results. The current evidence is not a confirmed test-set gain or an established novel paper contribution.

Continue the existing confirmation only with an explicit compute budget. The saved 80-run matrix likely requires **about 90–140 further active CPU hours** on similar hardware, plus overhead. Completing the next pending W32 model is about **41 minutes of training/validation**, plus setup/saving, based on its observed epoch times. The original design is large for school-time CPU sessions; this audit preserves it rather than silently reducing its scope. A smaller or accelerated study can be designed as an accurately labeled new protocol.

Use the updated runner or `CONTINUE_HERE.md`. Restore the recorded environment if preflight reports a mismatch; do not bypass checks or edit existing checkpoint metadata.

## Sources and coverage

Authoritative inputs were read through the Google Drive plugin from:

- [EdgeVision project folder](https://drive.google.com/drive/folders/1c1FIKbzZUpM6rVH6d2g2oDTyJBJhE0re)
- [Current research code folder](https://drive.google.com/drive/folders/1mdC1ql5R0XnRscA3jSCUGMQRbKNa3pJ5)
- [V3 campaigns](https://drive.google.com/drive/folders/1-sorZCK4nqV476timF93D31Jckx24f32)
- [Pilot campaign](https://drive.google.com/drive/folders/12y9nUgUmSSLo4C_xhIUuGbe0MEmejqr9)
- [Confirmation campaign](https://drive.google.com/drive/folders/18fTvx8KHs-kTHATMzuElNO_jRr68Uz12)

The inventory covered 58 non-dataset/non-cache folders and 250 file entries. Seventy-eight project text/JSON/notebook files plus nine code-folder files were read for analysis. All 27 current v3 progress records were inspected: 24 pilot and three started confirmation runs. Representative saved split-index files were checked for both protocols. All three historical baseline seed records and three historical KD seed records were reconciled with their summaries; quantization comparisons were recalculated. The new pilot and confirmation analysis figures were inspected at rendered size.

The code source hashes match the values recorded in all current v3 runs. The original training source is SHA-256 `61dc5100e50bd2f7b147e39898f50ace0315466b8802d7878d0c514a9dd47fb2`; legacy model source is `e047e7c3d2e3332638afb10c787b3058515169d81d4337d30f2edb016f31ece0`.

Limits: raw dataset image/batch integrity and every checkpoint tensor were not independently validated. Historical plots were not exhaustively visually audited; their source values were checked. Drive metadata does not prove current Colab backend activity. The latest edited live notebook copy was not discoverable through the connector; the stored code-folder runner was inspected and updated. Current snapshots can lag an actively writing runtime. This audit does not claim that the GitHub repository was updated.

The October 16 failure log was read from the supplied Library record: a roughly 45-minute CIFAR-10 download was followed by a strict torch/torchvision mismatch error. That establishes the late-check failure path; it does not establish checkpoint corruption.

## Current experiment state

| Campaign | Completed | In progress | Data/epochs | Final-test evidence |
|---|---:|---|---|---|
| Historical v2 | Baselines, KD and an INT8 experiment exist | Archival | 9,000 gradient-training / 1,000 validation; 1,000-image test; 30 epochs | Historical exploratory tests |
| V3 pilot | 24/24 runs | None | 9,000 train / 1,000 validation; 30 epochs; 3 seeds | None found; validation only |
| V3 confirmation | 2/80 runs | W32, CIFAR-10, seed 42: 35/60 epochs | 45,000 train / 5,000 validation; 60 epochs; 5 seeds × 2 datasets | No test.json/test_opened.json found |

Completed confirmation checkpoints are W8 CE (best validation 49.38%) and W16 CE (56.64%), both seed 42. W32 best validation is 60.62% at the snapshot. Do not compare these validation values directly to the pilot or old v2 test numbers as if they were repeated measurements of one protocol.

The pilot uses one fixed split independent of initialization seed. Its sampled saved indices contain 9,000 train and 1,000 validation indices with no overlap; the confirmation representative contains 45,000 and 5,000 without overlap. Recomputed split hashes agree with all corresponding progress records. Split-label class counts were not revalidated against the original image files in this audit.

## Pilot findings independently recomputed

All values below are percentages on the checkpoint-selecting validation set, averaged across initialization seeds 42, 123 and 456. SD is sample SD across seeds, not uncertainty across images.

| Student/model | Teacher | Mean best validation | Seed SD | KD minus matched CE |
|---|---|---:|---:|---:|
| W8 | None | 34.20% | 1.56 | — |
| W8 | W32 | 33.87% | 1.24 | -0.33 pp |
| W8 | W64 | 34.03% | 1.79 | -0.17 pp |
| W16 | None | 40.93% | 1.24 | — |
| W16 | W32 | 41.33% | 1.27 | +0.40 pp |
| W16 | W64 | 41.67% | 1.14 | +0.73 pp |
| W32 | None | 47.13% | 0.31 | — |
| W64 | None | 49.83% | 0.32 | — |

The +0.74 pp obtained from subtracting rounded displayed means corresponds to **+0.7333 pp** from the unrounded source values.

| Contrast | Gains for seeds 42, 123, 456 | Mean paired gain | Nominal 95% paired-seed t interval |
|---|---|---:|---:|
| W8 ← W32 | -0.7, -0.2, -0.1 pp | -0.33 pp | -1.13 to +0.47 pp |
| W8 ← W64 | +0.1, -0.4, -0.2 pp | -0.17 pp | -0.79 to +0.46 pp |
| W16 ← W32 | +0.6, +0.2, +0.4 pp | +0.40 pp | -0.10 to +0.90 pp |
| W16 ← W64 | +0.9, +0.4, +0.9 pp | +0.73 pp | +0.02 to +1.45 pp |

These intervals are exploratory, unadjusted for four contrasts, and based on three seeds and validation-selected checkpoints. The barely positive W16←W64 interval does not establish confirmatory generalization. The useful observation is that both W16 pairings improve in all three pilot seeds, while W8 mostly declines. Whether this survives full-data training and final testing remains unknown.

The saved learning curves show losses decreasing and validation largely flattening in the pilot. They do not prove optimal training. In confirmation the completed W8 and W16 models peak at epochs 59 and 58, so 60 epochs should not be described as a proven convergence optimum. Preserve the current schedule; justify or separately label any later extension.

## Historical results and claim boundaries

The historical three-seed test summaries reconcile with the individual result files:

- SmallCNNv2: 61.83 ± 1.47%; TinyCNNv2: 40.03 ± 1.53%; NanoCNNv2: 35.20 ± 0.78%.
- Distilled NanoCNNv2: 35.73 ± 1.27%. Its mean gain is +0.53 pp, but paired seed gains have mixed signs. It is not evidence of a reliable general improvement.
- Historical INT8: test accuracy 35.7→34.1%, about 13.43% less serialized storage, median forward round-mean latency 0.5294→0.5617 ms, speed ratio about 0.942×. This particular converted stack did not run faster in its recorded session.

Historical v2 changes the validation subset with initialization seed and uses only the first 1,000 test examples. V3 fixes the split, changes the model family and later data budget, and reserves the full test set. Keep these records separate. Stored `.pt` size is not peak resident RAM; a cloud CPU result does not establish robot, phone, microcontroller, energy or edge-device performance.

## Prioritized problems and repairs

1. **Late environment check caused wasted downloads.** The old `research.py` constructs data loaders before verifying the checkpoint's torch/torchvision environment. **Fixed in the new continuation path:** `campaign_control.py` checks plan, source hashes and the recorded runtime before invoking dataset/training code. It retains the scientific safeguards and never rewrites checkpoint metadata. The dataset-free mismatch case was executed; the original training source remains byte-identical.

2. **Queue restarts were costly and some argument combinations could reach unfinished teachers.** Five-epoch chunks repeatedly restart Python and reload CIFAR; the timer stops the user's work without completing a model. With unlimited jobs but finite epoch chunks, the old suite could advance to students while a teacher was unfinished. **Fixed:** continuous controller jobs use no artificial 40-minute timer; the suite stops at an unfinished job when finite chunks are requested. A lightweight subprocess fixture verified both finite-chunk stopping and continuous completion of all 24 planned queue jobs. This fixture checks queue behavior, not neural-network training.

3. **General analysis could merge incompatible protocols or duplicate seeds.** The old grouping omitted several settings and the plotting layer merged groups sharing a dataset/teacher. **Fixed:** `validated_analysis.py` reads expected plan-defined folders, validates full saved protocol/source/version identity, rejects duplicate/incompatible records, excludes incomplete runs from seed comparisons, and separates validation from final test. All pilot means/SDs/gains/intervals match an independent calculation to 1e-9. Seven metadata fault cases passed. `analysis.py` now delegates to this analyzer.

4. **INT8 attribution lacked a fused-FP32 control, and direct commands could bypass the suite test guard.** Unfused FP32 versus fused INT8 is a valid comparison of those execution stacks, but does not isolate quantization from fusion. **Prepared, runtime verification outstanding:** `benchmark_controls.py` adds unfused FP32, fused FP32 and fused INT8; checks fusion logits, matches checkpoint state/split, uses clean training-only calibration, retains randomized raw rounds, and guards explicit test evaluation against the complete matching frozen campaign. The notebook routes benchmarks through it. No new INT8 result is claimed until it executes successfully in the target environment.

5. **Project documentation was stale and the analysis plan incomplete.** README/current-state text still called completed historical quantization and multi-seed work future tasks. **Fixed:** current-state documentation distinguishes historical v2, completed v3 pilot, and incomplete confirmation. A dated analysis policy explicitly acknowledges that it was written after pilot/partial confirmation and makes no retroactive preregistration claim. **Remaining:** a human investigator should state the primary test contrast and rationale before test opening, or accurately present the matrix as exploratory with appropriate multiplicity treatment.

## Step 7 time estimate

This estimate is for completing the original **80-run, 60-epoch CPU plan**, not for one session. Saved pilot epoch histories total **4.24 hours** for 24 runs at 30 epochs. The three started confirmation histories total **2.21 hours**. The matched seed-42 full-data/pilot epoch ratios observed so far are 3.27× for W16, 3.34× for W8, and 3.72× for W32.

Planning extrapolation:

`4.2418 pilot hours × (5/3 seeds) × 2 datasets × (60/30 epochs) × (3.3–5.0 epoch-cost factor) − 2.2111 already recorded hours`

This gives **91–139 active CPU hours remaining**, rounded to **90–140 hours**. The factor range is an explicit assumption anchored to the available smaller-model timings and the fivefold data-size increase; W64/KD full-data and CIFAR-100 timings are not yet observed. It excludes dataset download, process start, checkpoint writes, idle time and terminated sessions. Actual time may lie outside the range if hardware/software changes or larger-model costs differ.

| Available active training time | Approximate calendar training days, before overhead |
|---|---:|
| 4 hours/day | 23–35 days |
| 8 hours/day | 12–18 days |
| Ideal uninterrupted 24 hours/day | 4–6 days; Colab continuity is not guaranteed |

The next pending W32 run had 25 epochs left; its mean recorded epoch cost is 97.5 seconds, implying **40.6 minutes** of additional training/validation before saving/setup overhead. This is a practical next checkpoint while reconsidering the full compute budget. No GPU speedup estimate is supplied because no GPU benchmark was measured.

## Review scorecards

Totals below are scoped component inventories, not a complete certification of all raw data, checkpoints, historical images or possible runtime states. The six question areas are progress, protocol integrity, validation findings, recovery, efficiency attribution, and publication readiness.

### Project usefulness and quality

| Category | Observed defects | Assessment |
|---|---|---|
| Usefulness/completeness | 1 / 6 | Available questions answered; the research contribution remains incomplete without confirmation, baseline/novelty work and claim-appropriate hardware evidence. |
| Analytical clarity | 0 / 4 | README, current-state file, guide notice and runner separate archival results from the active v3 protocol after repair. |
| Visual/interaction consistency | 0 / 3 | Three new static analysis figures inspected. Historical chart rendering and live Colab UI interactions were not fully verified; interactive controls are not applicable. |

### Analytical correctness and robustness

| Category | Observed defects | Assessment |
|---|---|---|
| Source authority/confidence | 0 / 17 | Eight pilot group means, four pilot paired contrasts, four historical model means, and the historical quantization comparison trace to read Drive records. Tensor/data integrity remains outside this verification. |
| Calculation/value accuracy | 0 / 17 | Those displayed quantities were recomputed; incomplete/missing tests are not substituted with zero accuracy. |
| Within-chart agreement | 0 / 3 | New figures agree with checked CSVs and identify validation/uncertainty scope. |
| Complete source details | 0 / 3 | New figures have per-seed CSVs and source manifest provenance in the bundle. No dashboard inspector is applicable. |
| Cross-artifact consistency | 0 / 4 | Repaired current docs/runner agree on campaign state and continuation rules. Historical output snapshots remain archived. |
| Data-quality controls | 0 / 5 | Checks cover protocol identity, seed uniqueness, saved histories, matched CE controls, and validation/test separation. Weight bytes and raw CIFAR integrity were not checked. |
| Conclusion support | 0 / 4 | Pilot KD, historical KD, observed INT8 stack performance and unconfirmed novelty are reported with their material limits. |

## What remains before a submission

- Finish the current confirmation or accurately define a separately labeled, affordable scope; do not hide protocol changes.
- State/record the primary question or label all matrix comparisons exploratory; keep tests closed while selecting settings.
- Add the closest relevant literature baseline and explain the study's distinction from existing capacity-gap/distillation research. Teacher–student capacity mismatch was studied in Mirzadeh et al.; this pilot alone does not establish novelty.
- Run and validate the fused-FP32 control, then replicate only the hardware/generalization claims actually made.
- Review convergence and fair tuning budgets, retain all seeds, and perform an independent reduced reproduction.
- Ground the manuscript in measured outputs and check current venue requirements. A preprint is not peer-reviewed acceptance.

External primary references checked: [PyTorch reproducibility notes](https://github.com/pytorch/pytorch/blob/main/docs/source/notes/randomness.md), [PyTorch module fusion documentation](https://docs.pytorch.org/docs/stable/generated/torch.ao.quantization.fuse_modules.fuse_modules.html), and [Mirzadeh et al., teacher-assistant distillation](https://arxiv.org/abs/1902.03393). These support the reproducibility/fusion/prior-work cautions; this was not an exhaustive novelty search.

## Verification and deliverables

The audit bundle contains the source inventory, source manifest, current JSON evidence, independent calculations, checked CSVs/figures, ETA arithmetic, repair scripts, runner and continuation guide. Current code-folder originals are backed up before overwrite. No new training, no model-weight modification, no test opening and no INT8 measurements were performed in the audit. New model-dependent code is marked unexecuted until target-runtime verification.
