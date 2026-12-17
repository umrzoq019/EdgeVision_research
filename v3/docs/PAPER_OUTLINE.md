# Manuscript planning document — not a completed research paper

Working title: **Capacity and Backend Limits of Distillation and INT8 Inference in Extremely Small Convolutional Networks**

This title describes a candidate study. Do not claim novelty until related-work comparison supports it.

## Abstract

Write last. Use five parts: problem; precise study design; number of datasets/seeds/CPUs; actual principal results with uncertainty; bounded implication. Do not insert predicted improvements. Historical preliminary results must be labeled as such and kept separate from the new protocol.

## 1. Introduction

Describe the gap between parameter/storage reductions and useful inference efficiency. State the exact empirical question and its practical scope. Explain why very small models may behave differently from typical large-model compression studies, citing evidence. List contributions only when verified: controlled capacity map, replicated hardware crossover, or reproducible negative result. Avoid claims of robotics/navigation performance from CIFAR classification.

## 2. Related work

Build a comparison table for 8–12 closest primary sources: KD; teacher capacity/assistant methods; tiny CNN compression; post-training quantization; CPU inference overhead; benchmark methodology. Cite original work. Explicitly distinguish your experiment from the closest prior study. A new project name is not a scientific distinction.

## 3. Methods

Specify dataset versions, class counts, fixed split seed, exact saved indices, train/validation/test sizes, normalization, augmentation, widths, layer definitions, parameter counting, CE and KD losses, optimizer/schedule, teacher freezing, selection protocol, and all seeds.

KD loss:
L = (1-w) CE(z_s,y) + w T² KL(softmax(z_t/T) || softmax(z_s/T)).

Explain that the teacher and student see the same augmented image. State that all model selection uses validation and that confirmation tests were opened after freezing the protocol. Describe any exploratory changes separately.

For efficiency: CPU model, OS, library versions, engine, threads, batch sizes, warmup, repeats, randomized pairing, timing definition, calibration source, checkpoint serialization method, and what is excluded. Distinguish bytes on disk, parameter storage, and runtime memory.

## 4. Experimental design

Primary contrast: predeclare ONE main KD pairing/dataset or a specific capacity interaction before final testing. Report remaining comparisons as secondary/exploratory, or use a justified multiplicity-aware analysis. Match training budgets and provide a sufficiently trained CE control. Add the closest literature baseline identified by the related-work review.

Use at least two datasets and five initialization seeds for the proposed confirmation study. Use at least two CPUs if claiming cross-hardware behavior. Fixed-split seed variability does not measure variability across all possible dataset splits.

## 5. Results

Required tables:

1. Dataset/protocol/run counts and model capacities.
2. CE vs KD: individual seeds, mean ± SD, paired gain and interval.
3. Teacher strength and student gain by capacity pairing.
4. FP32 vs INT8: accuracy change, storage bytes, latency, raw round ratios, CPU/engine.
5. Relevant baseline comparison and ablations with equal tuning budgets.

Required figures:

1. Validation learning curves establishing convergence.
2. Accuracy vs parameter count with uncertainty.
3. Paired KD gain vs student width, separated by teacher.
4. FP32/INT8 speedup vs width, separated by CPU/thread/batch setting.
5. Accuracy–latency Pareto plot per specified hardware session, including uncertainty caveats.

The kit generates initial capacity charts and evidence tables. Final paper graphics beyond these require plotting the completed results; do not substitute an illustration for measured data.

## 6. Discussion

Distinguish observation, supported explanation, and untested hypothesis. For INT8 overhead explanations, collect profiler/operator timings rather than asserting a cause from total latency alone. Discuss small/negative effects, competing mechanisms, and whether the result generalizes beyond the tested backend.

## 7. Limitations

Small architecture family; CIFAR images; tuning budget; fixed splits; seed sample size; hardware/backend specificity; forward-only timing; serialized size not deployment RAM; no energy measurements unless added; no robot deployment unless performed. State how these limit each conclusion.

## 8. Conclusion

One bounded contribution grounded in actual measurements. No “state of the art” without the corresponding comparison, and no dependable improvement if intervals and replications do not support it.

## Appendix and artifact

Exact run commands and plan; code/dependency commit hashes; split indices; full per-seed tables; hyperparameter selection history; raw benchmark rounds; environment metadata; checkpoints or documented regeneration; reproducibility instructions; failed/excluded-run policy.

## Completion gates

- [ ] Closest prior work identified and novelty claim reviewed.
- [ ] Resume/KD smoke passes in target environment.
- [ ] Pilot curves and teacher quality checked.
- [ ] Protocol/primary claim/tuning budget frozen before confirmation testing.
- [ ] All confirmation runs complete; full tests and retained predictions verified.
- [ ] Necessary relevant baseline and ablations implemented and evaluated.
- [ ] Timing replicated; hardware claims match measured devices.
- [ ] All tables/figures trace back to raw files; no cherry-picked seeds.
- [ ] Independent reduced reproduction and mentor review completed.
- [ ] Current venue requirements checked; manuscript and artifact formatted.
- [ ] Submission made by author after reviewing the actual final manuscript.
