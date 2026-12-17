# v4: GPU confirmation campaign

`edgevision_v4.py` is one resumable script (extracted from cell 2 of the notebook). `EdgeVision_v4_colab.ipynb` runs it on a Colab T4 GPU and syncs every finished run to `MyDrive/EdgeVision/research_v4/gpu_v4`.

## Design

- CIFAR-10: 45,000 train and 5,000 validation images, the same split as v3 (checked by SHA-256); full 10,000-image test set.
- Students W8, W16 and W32 with plain CE, tuned label smoothing, KD from W64, KD from W128, and TAKD through W32. Optional CIFAR-100 replication (tier t2) and a denser width grid (tier t3).
- 5 seeds per condition, 5 extra for the primary contrast. Tuning only on seeds 7 and 8.
- **Primary contrast:** W16, KD from W64 minus CE, test accuracy of the validation-selected checkpoint, paired over 10 seeds. Everything else Holm-adjusted.
- The test set opens once, after `plan_frozen.json` exists, behind a typed confirmation.

## Status (17 December 2026)

| Tier | Runs done | Notes |
|---|---:|---|
| tune | 40 of 62 recovered | 24 Nov runs were not saved to Drive; their validation numbers are in `results/recovered_tune.json` |
| t1 (core) | 0 of 95 | About 5 hours on a T4, by the notebook's estimate |
| t2, t3 | 0 | Optional |

## Checks

- 17 Dec 2026: `python edgevision_v4.py smoke` passed end to end on CPU with PyTorch 2.15.0 (synthetic data: tune, select, t1, t3, analysis, gated test, INT8 benchmark).
- Forecast of the results, recorded before the run: [`PREDICTIONS.md`](PREDICTIONS.md).

## Run

Open the notebook in Colab with a T4 GPU. After every reset run cells 1, 2 and 3 (status), then continue from the first unfinished cell. Run cell 15 (save and verify) before closing the tab.
