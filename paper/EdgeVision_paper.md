# Does Knowledge Distillation Help CNNs Below 100K Parameters? A Multi-Seed Pilot Study on CIFAR-10

**Umrzoq Primqulov** — Gulistan Presidential School, Sirdarya, Uzbekistan

Preprint draft, December 2026. Status: pilot results complete; the confirmation run is pending (Section 7).

## Abstract

Very small convolutional networks suit cheap edge devices, but compression methods are usually tested on much larger models. We study CNNs with 1,250 to 75,946 parameters on CIFAR-10 under one CPU-only budget (9,000 training images, 30 epochs), with three seeds per condition and statistics paired by seed. Accuracy falls steeply with size: on a 1,000-image test set the 75,946-parameter model reached 61.8 ± 1.5% and the 1,250-parameter model 35.2 ± 0.8%. Knowledge distillation (KD) from the largest model did not reliably improve the smallest (+0.5 pp, 95% CI −4.6 to +5.6). In a second campaign with a controlled width family, KD from 32- and 64-channel teachers raised a 16-channel student's validation accuracy in all three seeds (+0.4 and +0.7 pp) but did not help an 8-channel student on average (−0.3 and −0.2 pp). This pattern is consistent with a capacity threshold below which a student cannot use the teacher's outputs. Static INT8 quantization of the smallest model cost 1.6 pp and was not faster on an x86 CPU (0.94×). All distillation contrasts are exploratory: they use validation data and are not adjusted for multiple comparisons. We also report six measurement errors found and corrected during the project, which matter for anyone benchmarking very small models. A 10-seed confirmation on the full training set, with a frozen analysis plan, is pending.

## 1. Introduction

Microcontrollers and low-cost phones can run neural networks only if the networks are tiny: thousands of parameters, not millions. Two standard tools shrink models without changing their deployment format. Knowledge distillation trains a small student to match a larger teacher's softened outputs [1]. Quantization stores and computes with 8-bit integers instead of 32-bit floats [6, 7]. Both are mostly evaluated on models with millions of parameters.

It is already known that a student much smaller than its teacher learns less from it [2], and that an intermediate "teacher assistant" can narrow the gap [3]. Less is known about the extreme small end, where the student has only a few thousand parameters. This study asks two questions: does distillation help CNNs below 100K parameters at all, and at what size does it stop helping? It also asks whether INT8 quantization gives any benefit at that scale.

The contributions are measurements, not a new method:

1. Multi-seed accuracy and size measurements for CNNs from 1.2K to 76K parameters under one fixed CPU-only protocol.
2. Paired evidence, still exploratory, that logit distillation helps a 4.2K-parameter student but not a 1.25K-parameter one.
3. A negative INT8 result for a 1.25K-parameter model on x86 eager-mode PyTorch.
4. Six measurement errors that produced false results in earlier versions of this project, with their fixes.

This work does not claim novelty over the capacity-gap literature [2, 3]. It is a careful replication at a scale where those papers did not test.

## 2. Related work

**Distillation and the capacity gap.** Hinton et al. [1] introduced temperature-softened distillation. Cho and Hariharan [2] showed that larger teachers do not always make better students and that early stopping of the teacher can help. Mirzadeh et al. [3] proposed teacher-assistant distillation (TAKD) to bridge large gaps.

**Distillation and label smoothing.** Müller et al. [4] showed that label smoothing changes a network's representations and can hurt distillation. Yuan et al. [5] argued that much of the benefit of distillation can be explained as learned label smoothing. This is why the planned confirmation includes a tuned label-smoothing control (Section 7).

**Quantization.** Jacob et al. [6] introduced integer-only inference with quantization-aware training. Nagel et al. [7] give a practical guide to post-training quantization. Speed-ups depend heavily on the backend and on whether the integer kernels dominate run time.

**Lightweight architectures.** MobileNetV3 [8] and ShuffleNetV2 [9] target mobile devices but have hundreds of thousands to millions of parameters, one to two orders of magnitude more than the models here.

## 3. Method

### 3.1 Models

All models stack 3×3 convolutions (no bias), BatchNorm and ReLU, with max-pooling, global average pooling and one linear classifier. The v3 campaign uses a **width family**, WidthCNN-*w*: a block with *w* channels, then a block with 1.5*w* channels, each followed by 2×2 max-pooling. Changing *w* changes width without changing depth. The v2 models TinyCNNv2 and NanoCNNv2 are exactly WidthCNN-16 and WidthCNN-8, so the two campaigns share architectures.

**Table 1. Models.** Tensor bytes = FP32 parameters plus BatchNorm buffers.

| Model | Channels | Parameters | Tensor bytes | Role |
|---|---|---:|---:|---|
| SmallCNNv2 | 3 → 32 → 64 → 96 | 75,946 | 305,344 | v2 teacher |
| W64 | 3 → 64 → 96 | 58,314 | 234,552 | v3 teacher |
| W32 | 3 → 32 → 48 | 15,338 | 62,008 | v3 teacher |
| W16 = TinyCNNv2 | 3 → 16 → 24 | 4,218 | 17,208 | v3 student |
| W8 = NanoCNNv2 | 3 → 8 → 12 | 1,250 | 5,176 | v2 and v3 student |

### 3.2 Data and training

Both campaigns use CIFAR-10 [10] with 9,000 training and 1,000 validation images drawn from the official training set. Training augmentation is random cropping (padding 4) and horizontal flipping. All runs use AdamW (learning rate 0.001, weight decay 1e-4), batch size 128, a cosine learning-rate schedule and 30 epochs on CPU. The checkpoint with the best validation accuracy is kept.

**Table 2. The two completed campaigns.**

| | v2 | v3 pilot |
|---|---|---|
| Split | Changes with the run seed | Fixed and class-balanced (split seed 2026), the same for every run seed |
| Seeds | 42, 123, 456 | 42, 123, 456 |
| Evaluation | First 1,000 images of the official test set | Validation set only; test set not opened |
| Distillation | Teacher SmallCNNv2, student NanoCNNv2 | Teachers W32 and W64, students W8 and W16 |
| Distillation setting | T = 2, α = 0.5 (from a 3-setting ablation) | T = 2, α = 0.25 (fixed in advance) |

### 3.3 Distillation loss

The student minimises L = (1 − α)·CE(y, s) + α·T²·KL(softmax(t/T) ‖ softmax(s/T)), where s and t are student and teacher logits, y the label, T the temperature and α the weight of the soft term [1]. Each teacher is trained with the same seed as its student, then frozen. Every KD run is paired with a plain cross-entropy (CE) run of the same student, seed and split.

### 3.4 Quantization and latency

NanoCNNv2 (seed 42) was quantized with eager-mode PyTorch static post-training quantization: Conv–BN–ReLU fusion, the x86 backend, per-tensor quantization and 1,000 calibration images. Latency was measured at batch size 1 with one thread on a shared Colab CPU. Latency numbers are indicative only (Section 5).

### 3.5 Statistics

Differences are paired by seed. We report the mean paired difference and a 95% paired t-interval with 2 degrees of freedom. With three seeds these intervals are wide; they exist to stop single-seed differences from being over-read. A single accuracy on 1,000 images has a binomial standard error of about 1.5 pp. No correction is made for multiple comparisons, so every distillation contrast is exploratory.

## 4. Results

### 4.1 Accuracy falls steeply with size

**Table 3. Accuracy by model (mean ± SD over 3 seeds).**

| Model | Parameters | v2 test accuracy (%) | v3 validation accuracy (%) | CPU latency (ms, indicative) |
|---|---:|---:|---:|---:|
| SmallCNNv2 | 75,946 | 61.8 ± 1.5 | — | 1.28 |
| W64 | 58,314 | — | 49.8 ± 0.3 | — |
| W32 | 15,338 | — | 47.1 ± 0.3 | — |
| W16 = TinyCNNv2 | 4,218 | 40.0 ± 1.5 | 40.9 ± 1.2 | 0.55 |
| W8 = NanoCNNv2 | 1,250 | 35.2 ± 0.8 | 34.2 ± 1.6 | 0.37 |

![Figure 1](figures/fig1_accuracy_vs_parameters.png)

**Figure 1.** Accuracy against parameter count, one dot per seed; diamonds show mean ± SD. (a) v2 test accuracy. (b) v3 pilot validation accuracy for plain training.

Removing 98.4% of SmallCNNv2's parameters (to NanoCNNv2) cost 26.6 pp of test accuracy (paired 95% CI 23.7 to 29.5). Most of the drop happens between SmallCNNv2 and TinyCNNv2 (21.8 pp, CI 15.6 to 28.0), where depth also changes. Within the width family, each doubling of width (about 3.5 times the parameters) added 2.7 to 6.7 pp, with diminishing returns above W32.

The two campaigns agree where they overlap. The same architectures scored 35.2% (v2 test) and 34.2% (v3 validation) for W8, and 40.0% and 40.9% for W16, on different splits and evaluation sets.

### 4.2 Distillation into the 1,250-parameter model gives no reliable gain

In v2, distillation from SmallCNNv2 changed NanoCNNv2's test accuracy by −0.7, +2.9 and −0.6 pp across the three seeds. The mean gain was +0.53 pp (95% CI −4.6 to +5.6, p = 0.70). One seed drives the positive mean.

A single-seed ablation of three settings gave test accuracies of 35.2%, 34.6% and 35.8%: a spread of 1.2 pp, inside the noise of one 1,000-image evaluation. The setting carried forward was chosen by test accuracy; by validation accuracy it ranked last. Section 5 lists this as an error.

### 4.3 Distillation helps a 16-channel student but not an 8-channel one

**Table 4. v3 pilot: KD minus matched plain training, best validation accuracy (pp).**

| Student ← teacher | Seed 42 | Seed 123 | Seed 456 | Mean | 95% CI |
|---|---:|---:|---:|---:|---|
| W8 ← W32 | −0.7 | −0.2 | −0.1 | −0.33 | −1.13 to +0.47 |
| W8 ← W64 | +0.1 | −0.4 | −0.2 | −0.17 | −0.79 to +0.46 |
| W16 ← W32 | +0.6 | +0.2 | +0.4 | +0.40 | −0.10 to +0.90 |
| W16 ← W64 | +0.9 | +0.4 | +0.9 | +0.73 | +0.02 to +1.45 |

![Figure 2](figures/fig2_kd_paired_gains.png)

**Figure 2.** Paired distillation gain per seed. Blue: v2 test accuracy. Orange: v3 pilot validation accuracy.

Both W16 pairings improved in all three seeds, and the larger teacher helped more. W8 declined on average with either teacher. This fits the capacity-gap account [2, 3]: below some size, a student cannot represent what the teacher's soft labels encode, so the soft term competes with the hard labels instead of helping.

The evidence is weak. Only one of four intervals excludes zero, and only barely. The intervals are not adjusted for four comparisons. The validation set also chose each run's checkpoint, which biases both arms upward.

### 4.4 Preliminary full-data tuning (not confirmatory)

The planned confirmation (Section 7) first tuned distillation and label smoothing on two separate seeds (7 and 8) with 45,000 training images, 60 epochs and a GPU. These runs were never saved to disk; their validation accuracies were recovered from the session's console log.

**Table 5. Tuning runs: best validation accuracy (%), best setting of each grid.**

| Width | Seed | Plain CE | Best label smoothing (ε) | Best KD from W64 (T, α) |
|---|---:|---:|---:|---:|
| W8 | 7 | 45.78 | 48.28 (0.2) | 47.52 (2, 0.5) |
| W8 | 8 | 47.18 | 49.16 (0.2) | 47.78 (2, 0.25) |
| W16 | 7 | 56.48 | 57.54 (0.2) | 56.98 (2, 0.25) |
| W16 | 8 | 56.70 | 57.78 (0.2) | 58.10 (2, 0.5) |

With full data, the best label-smoothing setting matched or beat the best KD setting in three of four cases, and ε = 0.2 sat at the edge of the grid. Picking the best of a grid inflates both columns, so these numbers only motivate the tuned label-smoothing control in the confirmation. They are not evidence about distillation.

### 4.5 INT8 quantization gives no speed-up at this size

For NanoCNNv2 (seed 42), INT8 test accuracy was 34.1% against 35.7% in FP32 (−1.6 pp, about one binomial standard error). The saved file shrank 13% (9.8 KB to 8.5 KB), but most of a file this small is container overhead: the FP32 weights themselves are 5,000 bytes, which INT8 would store in about 1,250 bytes plus scales. Median latency was 0.56 ms for INT8 against 0.53 ms for FP32, a 0.94× speed ratio. That comparison is inconclusive: FP32 timings drifted by 60% across rounds, the two models were timed one after the other, and there was no fused-FP32 control. With tensors this small, the cost of converting between float and integer at the model's edges can outweigh faster integer arithmetic.

This INT8 result is provisional. An earlier standalone script defined a NanoCNNv2 that did not exactly match the training code. The FP32 accuracy of the loaded checkpoint (35.7%) equals the training run's, which suggests the right weights were used, but the corrected script has not been rerun.

## 5. Measurement errors found and corrected

Each error below produced a false or overstated result in an earlier version of this project. They were found by re-deriving reported numbers from the raw result files and re-reading the code.

**Table 6. Errors and fixes.**

| Error | What it caused | Fix |
|---|---|---|
| Latency of the first distilled checkpoint merged by name with accuracy of the later 3-seed runs | A reported 2.25× speed-up for a distilled model with an identical architecture | Latency is attributed to the architecture, never to a training method |
| File size used as model size | INT8 looked 13% smaller; differences between identical models appeared | Report tensor bytes; compute INT8 weight bytes analytically |
| Distillation setting chosen by test accuracy | A test-selected setting carried into the 3-seed run | Select on validation only; the confirmation opens the test set once, behind a typed gate |
| Latency drift across and within sessions | The same model measured 0.32 to 0.53 ms; a 60% drift inside one benchmark | Interleaved, randomised timing with per-round ratios and a recorded environment |
| Random-number order changed the student's starting weights | The same distillation setting gave 35.8% and 35.0% | Re-seed immediately before building each model |
| A quantization script with its own model definition | An INT8 result that may not match the trained model | Load models only from the training code; mark the result provisional |

## 6. Limitations

The training budget is small (9,000 images, 30 epochs), so absolute accuracies are low and may not reflect better-trained models. Only CIFAR-10 is used. Evaluation sets have 1,000 images, and only three seeds were run. The capacity result rests on validation data that also selected checkpoints, with no multiple-comparison correction. There is no external baseline such as MobileNetV3-Small trained under the same protocol. Latency was measured only on shared cloud CPUs, not on a phone or microcontroller, so no claim about edge hardware is made. The v2 split changes with the seed, which mixes split noise into seed noise.

## 7. Planned confirmation

A confirmation campaign (v4) has been designed and its plan frozen in code; it has not yet run. It uses 45,000 training and 5,000 validation images with the same fixed split as v3 (verified by hash), 60 epochs, GPU training and the full 10,000-image test set.

- **Conditions:** students W8, W16 and W32 trained with plain CE, tuned label smoothing, KD from W64, KD from W128, and TAKD through a W32 assistant.
- **Seeds:** 5 per condition, plus 5 more for the primary contrast. Tuning used separate seeds (7 and 8) only.
- **Primary contrast, declared before any test data is opened:** CIFAR-10, W16 student, KD from W64 minus plain CE, test accuracy of the validation-selected checkpoint, paired over 10 seeds.
- **Everything else is secondary**, Holm-adjusted [11], and reported in full, including null results.

**Table 7. Confirmation results.** [To be added after the run.]

| Contrast | n seeds | Mean gain (pp) | 95% CI | Holm-adjusted p |
|---|---:|---:|---|---:|
| W16: KD from W64 minus CE (primary) | 10 | [ ] | [ ] | — |

**Forecast recorded before the run** (`v4/PREDICTIONS.md`). From the pilot and the tuning runs, the primary contrast is forecast at +0.45 pp (80% interval 0.0 to +0.9), with a 0.54 probability that its 95% interval excludes zero. The W8 student is forecast to gain from distillation on full data (probability 0.80), which would mean the pilot's W8 result does not replicate. Tuned label smoothing is forecast to match or beat distillation for both students.

## 8. Conclusion

Below about 4K parameters, these CNNs lose accuracy fast, and distillation from a larger teacher stops helping: a 4.2K-parameter student gained in every pilot seed, while a 1.25K-parameter student did not. INT8 quantization gave no speed-up for a 1.25K-parameter model on an x86 CPU. These are exploratory findings from a small protocol; a 10-seed, full-data confirmation with a frozen analysis plan will test the main one.

## Reproducibility

Code, per-seed results and this paper's figure script are at github.com/umrzoq019/EdgeVision_research: `v2/` (first campaign), `v3/` (width-family pilot), `v4/` (confirmation code) and `paper/make_figures.py`, which regenerates both figures from the result files without PyTorch. Model checkpoints are stored separately and are available on request.

## Use of AI tools

This draft was written with the help of an AI assistant (Claude) from the project's code, result files and audit notes; every number was checked against the result files. [Author: describe how AI tools were used for the experiment code and audits, and how you checked them.]

## References

[1] G. Hinton, O. Vinyals, J. Dean. Distilling the knowledge in a neural network. arXiv:1503.02531, 2015.

[2] J. H. Cho, B. Hariharan. On the efficacy of knowledge distillation. ICCV 2019. arXiv:1910.01348.

[3] S. I. Mirzadeh, M. Farajtabar, A. Li, N. Levine, A. Matsukawa, H. Ghasemzadeh. Improved knowledge distillation via teacher assistant. AAAI 2020. arXiv:1902.03393.

[4] R. Müller, S. Kornblith, G. Hinton. When does label smoothing help? NeurIPS 2019. arXiv:1906.02629.

[5] L. Yuan, F. E. H. Tay, G. Li, T. Wang, J. Feng. Revisiting knowledge distillation via label smoothing regularization. CVPR 2020. arXiv:1909.11723.

[6] B. Jacob et al. Quantization and training of neural networks for efficient integer-arithmetic-only inference. CVPR 2018. arXiv:1712.05877.

[7] M. Nagel et al. A white paper on neural network quantization. arXiv:2106.08295, 2021.

[8] A. Howard et al. Searching for MobileNetV3. ICCV 2019. arXiv:1905.02244.

[9] N. Ma, X. Zhang, H.-T. Zheng, J. Sun. ShuffleNet V2: Practical guidelines for efficient CNN architecture design. ECCV 2018. arXiv:1807.11164.

[10] A. Krizhevsky. Learning multiple layers of features from tiny images. Technical report, University of Toronto, 2009.

[11] S. Holm. A simple sequentially rejective multiple test procedure. Scandinavian Journal of Statistics 6(2):65–70, 1979.
