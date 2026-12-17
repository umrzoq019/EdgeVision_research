# Project history

Each version is a separate protocol. Results from different versions are never pooled into one mean.

| Version | Dates | What changed | Outcome |
|---|---|---|---|
| v1 | Sep 2026 | First Colab notebooks (`EdgeVision_Colab.ipynb` on Drive) | Replaced by v2; numbers not used |
| v2 | Sep–Oct 2026 | Three seeds, distillation ablation, INT8, paired statistics; 9,000 train / 1,000 test images | Complete. Several reported numbers later corrected (see `v2/docs/KNOWN_ISSUES.md`) |
| v3 pilot | Oct 2026 | Width family W8–W64 with fixed depth; fixed split for all seeds; validation-only model selection; test set closed | Complete: 24 of 24 runs |
| v3 confirmation | Oct 2026 | 45,000 / 5,000 split, 60 epochs, 5 seeds, CIFAR-10 and CIFAR-100, 80 runs on CPU | Stopped at 2 of 80 runs: about 90–140 CPU hours remained |
| v4 | Nov–Dec 2026 | Same split as v3 (verified by hash), GPU training, tuned label-smoothing control, two teachers, TAKD, a declared primary contrast, gated test set, explicit Drive sync | Plan frozen in code. Tuning runs on 24 Nov were not saved; 40 values recovered from the console log. No confirmation runs yet |

## Lessons

- Decide the primary question and freeze the analysis plan before the expensive runs, not after.
- Size the plan to the compute you have. The v3 confirmation needed weeks of CPU time.
- Verify that results reached persistent storage before closing a session (the v4.0 tuning runs were lost this way).
- Re-derive every number in a summary from the raw files. Six errors were found this way; see the paper, Section 5.
