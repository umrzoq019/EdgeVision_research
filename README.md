# EdgeVision

**Does knowledge distillation help CNNs below 100K parameters?** A multi-seed study of accuracy, distillation and INT8 quantization for CNNs with 1,250 to 75,946 parameters on CIFAR-10.

Paper draft: [`paper/EdgeVision_paper.md`](paper/EdgeVision_paper.md) (December 2026). Pilot results are complete; the confirmation run (v4) is designed but has not run yet.

## Main results so far

| Finding | Evidence | Status |
|---|---|---|
| Accuracy falls from 61.8% to 35.2% as parameters drop from 75,946 to 1,250 | v2, 3 seeds, 1,000-image test set | Complete |
| KD does not reliably help the 1,250-parameter model: +0.53 pp, 95% CI −4.6 to +5.6 | v2, 3 seeds, test set | Complete |
| KD helps a 16-channel student in all 3 seeds (+0.40 and +0.73 pp) but not an 8-channel one (−0.33 and −0.17 pp) | v3 pilot, validation set | Exploratory |
| INT8 post-training quantization of the 1,250-parameter model: −1.6 pp, not faster (0.94×) on x86 | v2, seed 42 only | Provisional |
| Primary contrast: W16 student, KD from W64 minus plain training, 10 seeds, full data | v4 | Not run yet |

![Accuracy against parameters](paper/figures/fig1_accuracy_vs_parameters.png)

## Repository layout

| Folder | What it holds |
|---|---|
| [`paper/`](paper/) | Paper draft, figures, and `make_figures.py`, which rebuilds the figures from the result files (needs only pandas and matplotlib) |
| [`v2/`](v2/) | First campaign: SmallCNNv2, TinyCNNv2, NanoCNNv2; 3-seed baselines, distillation, ablation, INT8; scripts, results, figures, docs and tests |
| [`v3/`](v3/) | Width-family campaign (W8 to W64): code, pilot results (24 of 24 runs, validation only), the 27 October audit and the analysis policy |
| [`v4/`](v4/) | Confirmation campaign for a Colab GPU: one resumable script, the notebook, and tuning results recovered from a console log |
| [`docs/`](docs/) | [`PROJECT_HISTORY.md`](docs/PROJECT_HISTORY.md): what each version changed and why |

Model checkpoints (`*.pt`) and CIFAR-10 are not stored in git.

## Reproduce

```bash
pip install -r requirements.txt
python paper/make_figures.py          # rebuilds both paper figures from the result files
cd v2 && pytest -q tests/             # checks v2 parameter counts and output shapes (needs torch)
```

- **v2:** run from inside `v2/`; see [`v2/docs/V2_METHODOLOGY.md`](v2/docs/V2_METHODOLOGY.md).
- **v3:** see [`v3/README.md`](v3/README.md).
- **v4:** open [`v4/EdgeVision_v4_colab.ipynb`](v4/EdgeVision_v4_colab.ipynb) in Colab with a T4 GPU and follow its first cell; see [`v4/README.md`](v4/README.md).

## Do not overclaim

This is an empirical CIFAR-10 study of custom CNNs trained on 9,000 images. It does not show that any model is optimal for edge devices, that INT8 is generally beneficial, or that the cloud-CPU latencies transfer to phones or microcontrollers. The capacity result is exploratory until v4 runs.

## License and citation

MIT license. Citation metadata is in [`CITATION.cff`](CITATION.cff).
