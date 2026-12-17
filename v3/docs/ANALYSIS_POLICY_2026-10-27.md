# Analysis policy — written after pilot and partial confirmation

Date: 27 October 2026. This document is a prospective guide for unopened v3 test results. It was written after seeing pilot validation results and partial confirmation validation; it is NOT a claim of preregistration before those observations. The original saved training plan is retained.

Report every planned CE/KD pairing and seed, including negative results. Keep best-validation accuracy (used for checkpoint selection) separate from final full-test accuracy. The four pilot KD contrasts are exploratory, with three matched training seeds and nominal, multiple-comparison-unadjusted intervals. A barely positive interval in one contrast is not a confirmed generalization result.

Do not choose a primary hypothesis retrospectively and label it as predeclared. Until the human investigator states and dates a primary test contrast, treat the full matrix as an exploratory evaluation with family-aware uncertainty reporting. If a primary contrast is selected before test opening, record the choice, its pilot-informed origin, rationale, metric and other comparisons' secondary/exploratory status. Do not replace the full results with only the best-looking pairing.

Keep training budgets, preprocessing, fixed splits and source hashes matched. Pair KD and CE by seed. Changing the schedule or software/accelerator creates a distinct protocol; do not pool its rows with the current campaign. Retain failed/incomplete run records and document exclusions.

For speed claims, distinguish unfused FP32→fused FP32 (fusion), fused FP32→fused INT8 (quantization-stack comparison), and unfused FP32→fused INT8 (combined deployment-stack comparison). Report the actual CPU, library/backend, batch/thread setting, raw timing rounds, calibration source and uncertainty. Round means are not request p95. Stored checkpoint bytes are not total inference RAM or measured energy.

A publication claim still requires a close prior-work comparison, a relevant external baseline, convergence/tuning justification, completed and honestly scoped experiments, and hardware replication if claiming portability. No venue acceptance, novelty or positive gain is assumed.
