# Current continuation notice — 27 October 2026

The pilot is complete. Read `CONTINUE_HERE.md` in the EdgeVision project root and use the updated `EdgeVision_cloud_runner.ipynb` in this code folder. The new runner uses continuous jobs and a preflight before data loading; the original timed-session examples below are retained as historical setup context and are superseded by that continuation guide. Keep the existing training source bytes, checkpoints and plans unchanged. The remaining 80-run confirmation matrix is estimated at roughly 90–140 active CPU hours on similar hardware, plus overhead; it is not a 40-minute task.

The project audit and analysis policy are in the main EdgeVision Drive folder. New validation analysis is protocol checked; the three-way benchmark is prepared but still needs PyTorch runtime verification.

---

# EdgeVision: from saved experiments to a defensible research submission

Prepared 7 October 2026 for Umrzoq Primqulov. Read this before running the notebook.

## 1. What I inspected, and what exists already

I read the four attached Python scripts, the supplied EdgeVision ZIP, and the current saved contents of your linked Colab notebook. The notebook contains the repository URL https://github.com/umrzoq019/EdgeVision_research and code using `/content/drive/MyDrive/EdgeVision`. The live GitHub contents could not be fetched in this session; this kit is based on your attachments and notebook, not a verified checkout of today's repository.

The ZIP contains CIFAR-10 data, trained checkpoints, three-seed baseline and distillation results, single-seed distillation ablations, INT8 results, and figures. This is substantial preliminary work. It is not yet sufficient evidence of a new method or an established publishable contribution.

Archive results (these are NOT new experiments run by me):

| Experiment | Test accuracy | Parameters | Interpretation |
|---|---:|---:|---|
| SmallCNNv2, 3 seeds | 61.83 ± 1.47% | 75,946 | Larger reference model |
| TinyCNNv2, 3 seeds | 40.03 ± 1.53% | 4,218 | Smaller, less accurate |
| NanoCNNv2, 3 seeds | 35.20 ± 0.78% | 1,250 | Very limited capacity |
| Distilled NanoCNNv2, 3 seeds | 35.73 ± 1.27% | 1,250 | Small mean gain, inconsistent across seeds |
| NanoCNNv2 FP32, quantization comparison | 35.70% | 1,250 | One checkpoint and one session |
| NanoCNNv2 INT8, same comparison | 34.10% | 1,250 before conversion | Less accurate and slightly slower here |

± means sample standard deviation across three training seeds. Existing tests use only the first 1,000 CIFAR-10 test examples. In the INT8 comparison, median round-mean latency increased from 0.5294 to 0.5617 ms, and serialized state size decreased about 13.43%. These timings are Colab CPU observations, not proof of performance on a robot, phone, microcontroller, or your laptop.

Paired distillation gains for seeds 42, 123, 456 are -0.7, +2.9, -0.6 percentage points. Their mean is +0.53 pp; an approximate paired 95% t interval is [-4.56, +5.63] pp. With three seeds and such a wide interval, do not claim a reliable improvement. This interval concerns seed variability, not uncertainty from resampling all possible images.

Your latest notebook section additionally contains a new seed-42 run reporting 61.6%, 38.8%, and 34.8%. Keep this separate from the archived three-seed experiment. Do not mix numbers across run folders simply because their model names match.

## 2. Problems to correct before more expensive training

1. The original train script has no per-epoch optimizer checkpoint. Disconnecting can lose the entire unfinished run.
2. Latest notebook commands save to a relative `results/...` folder inside a Git clone under `/content`. That is temporary, even if the notebook itself is saved in Drive.
3. The original split uses the training seed. Changing initialization also changes validation membership. Separate split seed from training seed to isolate training variability.
4. The old split draws only from the first 10,000 training images. The new code samples class-balanced subsets across all 50,000 images.
5. Old final-analysis code calls the highest test-accuracy ablation the best setting. Select hyperparameters using validation only; keep that old result exploratory.
6. Existing INT8 calibration uses the validation subset. The new code uses clean, training-only calibration images so validation stays independent.
7. CPU models differ between Colab sessions, and timing fluctuates. Compare variants within a session, randomize their order, record CPU/backend/threads, and repeat on a second machine before making general hardware claims.
8. SmallCNNv2 has three convolutional blocks while Tiny/Nano have two. This confounds depth and width. The new W8/W16/W32/W64 family fixes two blocks and varies width.
9. Serialized `.pt` size includes container/metadata overhead. It is not total deployment RAM. In particular, INT8 is not automatically a fourfold decrease for a tiny checkpoint.
10. Distillation/quantization are established techniques. Combining them on CIFAR-10 does not itself establish novelty.

## 3. A research direction that fits your constraints

Working question: **Under what student capacities and CPU execution settings do teacher distillation and INT8 conversion improve the accuracy–storage–latency trade-off of extremely small CNNs?**

This is a candidate empirical contribution, not a verified novel claim. The potentially useful result is a reproducible map of failure and success regions: how teacher/student capacity relates to accuracy gain, and where INT8 overhead exceeds the benefit of cheaper arithmetic. A negative result can be useful if it is controlled, explained, and distinct from prior work.

The kit deliberately uses standard CE and standard KD. It does not claim an invented algorithm. No result is guaranteed to be positive, and publication is not guaranteed. If the literature already answers this exact question, change the scope before the confirmation campaign.

Hypotheses to write down BEFORE inspecting final tests:

- H1: KD gains depend on both teacher and student capacity; the wider teacher is not necessarily the better teacher for the smallest student.
- H2: INT8 forward-pass speedup can cross from below to above 1 as model width or batch size increases under a specified backend.
- H3: A larger compression ratio in serialized storage does not imply a proportionate reduction in latency.

Do not claim H1 is discovered here: teacher/student capacity gaps are already studied in teacher-assistant distillation. Your contribution would need a narrower, supported distinction.

## 4. What the kit actually supplies

- `research.py`: fixed class-balanced splits, CE/KD training, per-epoch recovery, validation selection, separate full-test evaluation, CPU FP32/INT8 paired benchmarking, CSV inventory.
- `suite.py`: persistent experiment plan and resumable queue.
- `analysis.py`: per-run tables, means/SD, seed confidence intervals, paired KD gains, capacity plots, latency-session table.
- `check_resume.py`: CPU synthetic-data check comparing uninterrupted vs epoch-resumed weights, plus KD forward/backward smoke training.
- `legacy_models.py`: your unchanged original model definitions. The new runner calls its model classes, not its old non-resumable training loop.
- `EdgeVision_cloud_runner.ipynb`: cells for setup, verification, short training sessions, testing, benchmarking, and export.
- `PAPER_OUTLINE.md`: manuscript structure, claim boundaries, and research completion checklist.

CIFAR-10 uses your existing normalization. CIFAR-100 uses fixed channel mean/std 0.5/0.5, explicitly a protocol choice rather than claimed optimal statistics. All W models use two conv–BN–ReLU blocks, two max pools, global pooling, and a linear head. Widths are 8→12, 16→24, 32→48, 64→96. CIFAR-100 has 100 output classes, so its parameter counts differ.

Validation split and subset membership are held fixed across initialization seeds. The reduced training subset is nested in the larger subset for the same validation size; pilot and confirmation use different validation sizes, so they are different protocols. They must not be pooled as repetitions of one experiment.

Validation chooses the best epoch. Confirmation hyperparameters are fixed in `plan.json`. Training itself never reads test labels. Final testing is an explicit command after all confirmation runs finish.

## 5. Exact first-time Colab setup

1. Download the supplied ZIP and notebook to your computer. Do not unzip the kit unless you want to inspect its files locally.
2. Keep your old notebook and old Drive results. Open the NEW notebook using Colab → File → Upload notebook and select `EdgeVision_cloud_runner.ipynb`.
3. Save a copy to your Drive so the notebook itself survives. Give it an unmistakable name such as `EdgeVision research v3 runner`.
4. In Runtime → Change runtime type, select a GPU if available. A CPU is enough for the synthetic verification; use a GPU for the large training campaign where possible. If no GPU is available, run only setup, verification, and a small pilot chunk first.
5. Run the Drive mount cell. Choose your own Google account and authorize the notebook's Drive access.
6. Run the kit-upload cell once. Select `EdgeVision_research_kit.zip`. This copies code to `MyDrive/EdgeVision_research_kit_v3_20261007` and mirrors it into the runtime.
7. Run the dependency/import cell. It prints whether CUDA is available and records the environment. Do not blindly upgrade torch/torchvision while a campaign is unfinished.
8. Run the synthetic verification cell. Expected final message: `PASS: epoch-resumed CPU weights equal uninterrupted weights; KD smoke finished.` If it fails, stop and retain the traceback. Do not start the main campaign until the failure is corrected.
9. Run the pilot session cell. It executes five epochs of one pending model at a time, repeatedly, for at most about 40 minutes plus the duration of the last chunk. Every finished epoch writes recovery files to Drive.
10. Run the pilot-status cell. It lists completed and pending runs.

**Do not click “Run all.”** Later cells intentionally perform different research phases and final testing. Execute the phase you currently intend.

## 6. What survives a disconnect

A browser disconnect is not always an immediate backend shutdown. The backend may continue for a while; Colab can terminate it later. Free Colab provides no guarantee of uninterrupted execution. Notebook saving does not automatically save `/content` files.

This runner uses `/content/data` for downloadable dataset bytes and temporary code execution. It stores outputs under `/content/drive/MyDrive/EdgeVision/research_v3/...`. A deleted runtime loses the cache, but the next session can download data again and load the saved checkpoint.

At each completed epoch the runner stores:

- `last.pt`: current weights, optimizer, scheduler, best validation weights, configuration, epoch count, history, environment.
- `last.previous.pt`: prior successful epoch checkpoint, when one exists.
- `progress.json`: readable progress and configuration.
- `split_indices.json`: exact train/validation membership.
- `best.pt`: best validation weights, exported when a command completes its chunk.

Writes use a temporary file, a readability check, and rename. Drive synchronization can still fail; no cloud write is infallible. A crash during an epoch normally means repeating that epoch, not repeating the whole model. Check that the “Saved” message appears and that files are visible in Drive before deliberately disconnecting.

This kit resumes at epoch boundaries, not halfway through an epoch. It reseeds each epoch deterministically. CPU exact equality is checked by the smoke test. Bitwise identity across different GPUs/library versions is not promised.

To reconnect:

1. Reopen your saved new runner notebook.
2. Connect the runtime and choose the same accelerator class if available.
3. Rerun Drive mount, code mirror, and dependency/import cells. The zip-upload cell reuses the existing Drive code and normally does not ask for another upload.
4. Run status to inspect completed epochs.
5. Rerun the SAME pilot or confirmation session cell with the SAME output root and plan. It loads `last.pt` and continues.
6. Do not edit epochs, learning rate, seed, dataset, or code inside an existing run. The runner rejects configuration/source changes; use a new experiment root for a new protocol.

If `last.pt` is damaged, copy it aside for diagnosis and restore `last.previous.pt` as `last.pt`. Re-run the same command. You lose the newest completed epoch at most if the previous checkpoint is valid. Keep a downloaded backup of completed results as an additional copy.

Do not start the same run in two browser tabs. Two processes can overwrite each other's checkpoints.

Given your school Wi-Fi cutoff at 21:00, begin long sessions earlier in the day. If little time remains tonight, only mount Drive, install the kit, and run the smoke check. Use the short chunk parameter instead of trying to defeat Colab's idle policy.

## 7. Experiment order and compute budget

### A. Pilot: repair and learn the behavior

Root: `MyDrive/EdgeVision/research_v3/pilot_v1`.

- Dataset: CIFAR-10.
- Actual training images: 9,000; validation: 1,000.
- 30 epochs, AdamW LR 0.001, weight decay 1e-4, batch 128.
- Seeds: 42, 123, 456; split seed: 2026.
- Four CE baselines: W8, W16, W32, W64.
- Four KD pairings: W32→W8, W64→W8, W32→W16, W64→W16.
- Initial fixed KD setting: T=2, soft weight=0.25; hard weight=0.75.
- 24 total training runs. The queue trains teachers before dependent students.

The pilot is validation-only. Check whether losses fall, teachers meaningfully outperform their students, and curves stabilize. If a teacher is weak, first improve teacher training with a validation-only comparison. If all models are still improving at epoch 30, consider a longer schedule before freezing confirmation.

Optional tuning: create separate roots for T=4/soft=0.25 and T=2/soft=0.5 and compare mean validation accuracy across the same seeds/pairings. Do not use the original single-seed test-selected winner as a confirmation setting without labeling that selection history. Optional tuning multiplies compute; it is not free.

### B. Literature and protocol freeze

While the pilot runs, build a related-work table with columns: source, task, student size, teacher setup, quantization backend, hardware, result, and exactly what your study adds. Start with Hinton et al. (2015), teacher-assistant distillation (2019), and PyTorch's KD tutorial. Search specifically for tiny CNN width sweeps, capacity mismatch, INT8 overhead/crossover, and CPU benchmarking. This session's search establishes substantial prior work, not exhaustive novelty clearance.

Read at least 8–12 closely related primary papers and record their experiments, not just abstracts. Have a mentor check the proposed distinction. If there is no defensible gap, refine the question, dataset, hardware, or baseline before large runs. An arbitrary renamed loss or trivial adaptive weight is not a substitute for that work.

Write a protocol note containing the exact question, hypotheses, datasets, widths, seeds, training schedule, LR choices, KD settings, metrics, hardware, and analysis plan. The kit's confirmation `plan.json` is a technical freeze; the scientific rationale belongs in your log.

### C. Confirmation campaign

Root: `MyDrive/EdgeVision/research_v3/confirm_v1`.

- Datasets: CIFAR-10 and CIFAR-100.
- 45,000 training images; 5,000 validation images, class balanced.
- 60 epochs (initial plan, revise BEFORE starting if the pilot justifies it).
- Seeds: 42, 123, 456, 789, 2025.
- Same four CE baselines and four KD pairings.
- 80 total training runs across both datasets.
- Once training is complete, final tests use all 10,000 test images per dataset.

This is a proposed initial confirmation budget, not proof that 60 epochs is enough. Convergence and fair optimizer tuning matter more than a round number. Changing a schedule after seeing test results makes the extension exploratory.

Run time is hardware dependent. Estimate it after the first real epoch: median epoch seconds × epochs × planned runs, adding teacher overhead, evaluation, data downloading, and interruptions. Do not assume all runs take as long as W8. A full campaign can require many sessions or days; do not launch it blindly before estimating cost.

### D. Final accuracy analysis

After all confirmation jobs are complete and the protocol is fixed, run the final-test cell. It can evaluate all pending jobs. It does not retrain anything. Then run `analysis.py`.

Inspect individual seeds as well as means. Report KD-minus-CE differences paired by seed, with mean, SD, confidence interval, and sample count. The code's t intervals are approximate and unadjusted for multiple comparisons; report the primary predeclared contrast separately, and label other comparisons exploratory. Five seeds improves the evidence but does not automatically establish significance or practical value.

For correctness differences on the same test images, retained labels/predictions allow additional paired tests or bootstrap intervals. Treat training seeds and images as different uncertainty sources; thousands of images are not thousands of independent training repetitions.

### E. Quantization and hardware analysis

Run paired FP32/INT8 benchmarks after the test freeze. The notebook supplies a demonstration run and commands to expand it to all widths, threads 1 and 2, and batches 1 and 16.

Calibration uses 1,000 clean images from the training split. Conversion fuses Conv/BN/ReLU and records the selected engine. Compare FP32 and INT8 accuracy, checkpoint storage, median round-mean forward latency, and paired round ratios.

Each benchmark records raw rounds, randomized measurement order, CPU identity, torch/torchvision versions, backend, thread count, batch size, and calibration indices. It times forward passes only. A round average is not per-request tail latency; do not call its maximum or 95th percentile “request p95.”

Repeat the width/batch/thread grid in at least three sessions, keeping within-session FP32/INT8 pairing. Before claiming portable edge behavior, repeat on a second CPU—your laptop, a borrowed machine, or a Raspberry Pi if available. No purchase is required to begin. A Colab-only paper must limit its hardware claims to its measured server CPUs.

The kit uses PyTorch eager static quantization as a controlled baseline. It does not include a complete deployment comparison across ONNX Runtime, TFLite, torchao, embedded toolchains, or energy measurements. Those are possible extensions; choose an extension only if your research claim requires it and implement/verify it before making that claim.

For actual deployment RAM, profile resident memory or use the target toolchain's memory report. For energy, use measured power/energy instrumentation with its limitations recorded. Do not infer either from parameter counts.

## 8. Interpreting outcomes without forcing a positive story

- If KD repeatedly helps W16 but hurts W8, investigate capacity limits and teacher behavior. Compare with the already-established capacity-gap literature.
- If a smaller teacher helps more than a wider teacher, measure teacher validation accuracy and calibration rather than assuming “larger is better.”
- If INT8 becomes faster only at larger widths/batches, describe a backend/hardware-specific crossover and replicate it.
- If neither result is stable, improve the protocol or report an honest reproduction/negative finding. Do not quietly drop seeds or select favorable machines.
- If all gains are tiny relative to uncertainty, do not label a new method successful.

A simple CE student with enough training is a necessary baseline. For a stronger paper, add a credible compact architecture or teacher-assistant baseline with a matched parameter/latency budget. The kit implements the initial controlled family, not every possible literature baseline. Implementing the most relevant external baseline is a research milestone after the literature review, not a task that can be finalized without identifying that source.

## 9. Research log and debugging

After each session, write: date, run root, change/hypothesis, commands, completed epochs, unexpected behavior, and next action. Preserve failed runs. Keep separate folders for exploratory, tuned, and confirmation experiments.

Common problems:

- `FileNotFoundError`: first run Drive mount and code mirror. Check the printed paths; do not guess a new output directory.
- `No module named ...`: run dependency/import cell. If torch and torchvision mismatch, use a fresh Colab runtime and its supplied matched pair, then rerun the smoke test.
- `Teacher data protocol mismatch`: you selected a checkpoint trained on a different split/dataset. Let the suite create the matched teacher; old checkpoints are for historical analysis.
- `Configuration/source changed`: restore the original code/settings or start a new root. Do not bypass this check to overwrite a half-finished experiment.
- `PyTorch version changed`: restore the original version pair or begin a separate run. Record all environment changes.
- CUDA deterministic-operation error: retain the traceback; do not silently disable determinism. Test a supported alternative and document it.
- Drive write failure/full storage: free space carefully, rerun mount, inspect the prior checkpoint, and repeat the command. Do not delete your original results to make room without another copy.
- Quantization unsupported operator/backend: record torch version/engine and traceback. FP32 training remains usable; resolve conversion before publishing INT8 claims.
- Very slow CPU smoke: restrict CPU threads if needed and allow it to finish; do not treat synthetic accuracy as scientific evidence.

No dummy data, synthetic smoke output, or unexecuted code is paper evidence.

## 10. Paper writing and submission sequence

Use `PAPER_OUTLINE.md` after the literature/protocol steps, and fill results only from verified output files. Draft Introduction and Methods while confirmation runs execute. Write Results and Discussion after final testing and hardware replication.

Have another person reproduce a reduced run from the shared code and inspect the tables. Check every claim against a source/result. State limitations: chosen architectures, datasets, hyperparameter budgets, seed count, CPUs/backends, preprocessing exclusion, checkpoint size vs RAM, and any missing deployment validation.

Pick an appropriate venue after assessing the contribution and checking its CURRENT author guidelines, scope, submission dates, fees, AI-assistance policy, anonymization rules, and artifact requirements. A preprint is not peer-reviewed publication. No specific venue acceptance or top-conference suitability is promised here.

Release code with pinned tested dependencies, a commit hash, protocol notes, raw metrics, figures, and a reproducibility command. Keep dataset downloads and bulky runtime checkpoints out of git unless intentionally managed; publish suitable artifacts separately. Decide authorship based on actual contributions with your mentor, and follow the venue's disclosure policy for AI assistance. Understand the experiment and manuscript yourself; you remain responsible for its correctness.

## 11. What I can and cannot finish for you from this session

I can inspect your files, repair/write code, create notebooks, audit statistics, design controlled experiments, and help draft/revise a manuscript grounded in returned results. I have done the code/guide preparation here.

I cannot guarantee novelty, reliable gains, paper acceptance, or persistent Colab GPU availability. The available Drive connector reads notebook files but does not execute their GPU runtime. This execution workspace does not have PyTorch installed. Consequently I syntax-checked the code and validated notebook/source structure and archive calculations, but DID NOT run the new PyTorch training, resume check, quantization, or full experiment suite here. They must pass the supplied Colab verification before use.

This is a complete runnable starting workflow plus a detailed path to submission, not a finished novel paper and not proof that every future research decision is already settled. The external baseline choice, full novelty review, real experiments, hardware replication, scientific interpretation, and venue-specific submission remain necessary work.

## Sources to read

- Colab FAQ: https://research.google.com/colaboratory/faq.html
- Hinton, Vinyals, Dean (2015): https://arxiv.org/abs/1503.02531
- Mirzadeh et al., teacher-assistant distillation: https://arxiv.org/abs/1902.03393
- Official PyTorch KD tutorial: https://docs.pytorch.org/tutorials/beginner/knowledge_distillation_tutorial.html

Your uploaded ZIP, scripts, and current saved Colab notebook are the sources of the project-specific audit.
