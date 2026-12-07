# How I’m speeding up FMM-JEPA

<a id="speed-fix-in-progress"></a>

## Food101 speed replay

**Final replay, 3 December 2026.** All **24 registered seeds** completed 8,000 updates on the same 10,100 Food101 training images and frozen-probe evaluation on the same 5,050 test images. The last seed was scored at 17:31 UTC. The original FMM-JEPA and both ViT results come from their archived matched runs. [Per-seed results](../results/tables/tiled_food101_replay.csv) · [Verified summary](../results/tiled_food101_replay.json)

| Model | Frozen-probe top-1 | Seconds per update | Active GPU-hours per scored seed |
| --- | ---: | ---: | ---: |
| Earlier tiled FMM-JEPA | 18.9794% | 2.451 | 6.066 |
| Original FMM-JEPA | 18.9785% | 2.813 | 6.872 |
| Standard ViT | 16.6444% | 2.449 | 6.051 |
| Wide ViT | 16.4901% | 2.457 | 6.078 |

The tiled model beat standard ViT in **23 of 24** seeds and wide ViT in **22 of 24**. Its mean paired gains were **2.335 percentage points** over standard ViT (nominal 95% paired interval 1.649–3.021) and **2.489 points** over wide ViT (1.782–3.197). These intervals summarize training-seed variation on the fixed test set.

Compared with original FMM, the earlier tiled model changed 14 of 121,200 top-1 predictions across all seeds and test images. The number correct matched on 23 seeds. Seed 14 had one more correct prediction. The paired mean accuracy difference was +0.00083 points (95% interval −0.00088 to +0.00253). The replay specified no accuracy-equivalence margin. [Changed predictions](../results/tables/tiled_food101_prediction_changes.csv) · [Prediction audit](../notebooks/94_audit_and_export_tiled_food101.ipynb)

The earlier tiled FMM had a lower median update time on every seed. Averaging the 24 seed medians over updates 3–8,000 gives **12.87% less time per update** than original FMM. Each seed saved **48.36 active GPU-minutes** on average (11.73%), including training, checkpointing and the final probe. Both FMM arms have settled charges for every seed. Two archived ViT runs include conservative charges after interruptions.

The training runner pinned the tiled implementation with SHA-256 `d6f57afe9e2409c14a7d7d7757f64096383049dd7c4a498893f90129c4a78553`. Notebook 05 contains the subsequent backward-pass corrections. The table measures the earlier implementation. [Kernel history and validation](#replace-the-local-gather-with-a-tiled-reduction)

## Validate the corrected public kernel

On an A100-SXM4-40GB, the public loader’s corrected tiled path passed the output, gradient, parameter-update and checkpoint-resume checks. It improved full-update time in **all six matched blocks** with inputs already on the GPU. Median times were **1.609 s** for the tiled path and **1.698 s** for the gathered reference. These blocks compare two implementations of FMM-JEPA. The 24-seed replay above measures training and frozen-probe accuracy for the earlier kernel. [Matched A100 receipt](../results/public_tiled_training_validation.json) · [Run the validation notebook](REPRODUCING.md#5-test-the-default-implementation-on-an-a100)

## What the original study measured

The 24-seed study used the original FMM-JEPA mixer. It improved frozen-probe accuracy at 8,000 updates and took **48.1 minutes longer on average** than wide ViT, including checkpoint writes and diagnostics. The step timer excluded the first two updates of each run. Over the remaining 7,998, FMM-JEPA spent 361 ms more on compute and 2 ms less on input preparation per update, on average. [Paired training times](../results/tables/accuracy_and_extra_training_time.csv) · [Paired step components](../results/tables/step_component_paired_differences.csv)

## Profile a complete training update

I profiled the original model on real Food101 batches in FP32 on one A100. Each optimizer update processed 128 images as eight microbatches of 16. I timed the student’s forward and backward passes and the EMA teacher’s forward pass separately for the two attention branches.

| Attention work | Student forward | Student backward | Teacher forward | Total per update |
| --- | ---: | ---: | ---: | ---: |
| Local attention | 30 ms | 62 ms | 27 ms | 119 ms |
| Global attention | 54 ms | 149 ms | 38 ms | 242 ms |

These are mean CUDA-stream timings over five measured updates after two warmup updates. Totals are calculated before rounding. Shared projections, the gate, the predictor, and the rest of the training step sit outside these branch totals. [Profile and local kernel measurements](../results/attention_profile.json)

## Replace the local gather with a tiled reduction

In the local branch, each visible patch attends to at most nine visible patches on the original grid, including itself. The original path builds a tensor of the neighboring keys and values for every query. At the full teacher shape, that gather alone contains **216 MiB** per layer and microbatch (16 images × 3 heads × 1,024 queries × 9 slots × 2 vectors × 64 coordinates × 4 bytes).

The replacement works on a tile of queries at a time. It reads each valid neighbor directly and maintains a running maximum, a softmax normalizer, and a weighted sum of values. Dividing the sum by the normalizer evaluates the same local softmax in exact arithmetic. The backward pass reconstructs the weights and uses the saved output to compute gradients. Masked gaps and padded positions are handled on the original patch grid. [Reference mixer](../recovered_source/experiments/19_compute_and_gate/operator.ipynb) · [Mathematical formulation](ATTENTION.md)

FlashAttention (Dao et al., NeurIPS 2022) showed how to tile exact attention and recompute attention weights during the backward pass to reduce GPU memory traffic. The kernel timed here applies those techniques to at most nine visible grid neighbors per query. [FlashAttention paper](https://proceedings.neurips.cc/paper_files/paper/2022/hash/67d57c32e20fd0a7a302cb81d36e40d5-Abstract.html)

The **benchmarked kernel** used FP32, 64-dimensional heads, and a radius-one neighborhood. It passed 80 numerical checks on the original fixtures, including a small double-precision reference and full teacher and masked student inputs. In the isolated teacher forward benchmark, its incremental peak allocation above live inputs fell from **240 MiB to 48.19 MiB**. [Benchmarked kernel](https://github.com/BoredDuffa/fmm-jepa/blob/7f45d120270fe8840d71d1485828ee3f08704c19/notebooks/05_tiled_local_attention.ipynb) · [Original measurements](../results/attention_profile.json)

The audit reproduced two FP32 gradient errors. With two equal logits of 16,777,216, the tiled kernel's saved log-normalizer lost the log(2) term and backward gave each neighbor weight 1 instead of ½. The corrected kernel saves the row maximum and shifted sum separately. With a large shared value coordinate, both the original reference and the first tiled kernel could lose a real gradient. The public implementations now subtract the output from each value before the gradient dot product. The corrected tiled kernel passed **88 CUDA checks on an A100**, including exact regressions for both cases. The notebook also checks the portable reference against closed-form examples and a dense double-precision calculation on CPU. [Current kernel and tests](../notebooks/05_tiled_local_attention.ipynb) · [A100 test results](../results/tiled_attention_equivalence.json)

## Replay real training on the same GPU

The replay used the benchmarked kernel above. Both FMM-JEPA variants started from the same model and optimizer checkpoint at update 1,000. Wide ViT started from its own checkpoint at the same seed and update. Each timing block used the same images, augmentations, and masks across all three arms. Six consecutive blocks covered all six execution orders. Each invocation ran two warmup updates followed by three measured updates.

| Implementation | Mean seconds per training update | Median peak allocation per invocation |
| --- | ---: | ---: |
| Original FMM-JEPA | 2.476 | 2.750 GiB |
| Tiled FMM-JEPA | 2.383 | 2.210 GiB |
| Wide ViT | 2.159 | 1.768 GiB |

Update times average the 18 measured updates per arm and include input preparation and GPU compute. Warmup, checkpoint I/O and notebook orchestration are excluded from those times. Memory is the median of six peak PyTorch CUDA allocations, one per five-update invocation. Each invocation’s peak appears on all three timed rows for that block. The public CPU audit recomputes these summaries directly. [All 54 timing records](../results/tables/tiled_replay_timing_blocks.csv) · [Run the audit](REPRODUCING.md#1-recount-the-24-seed-result)

Tiling saved **93 ms per update (3.8% of the original time)** and reduced median peak allocation by **19.6%**. All six block means improved, with savings from **52 to 173 ms**. The mean saving closed **29.4%** of the original-to-wide replay gap, leaving **224 ms per update**. The one-step comparison passed its loss, gradient, and parameter-update tolerances, including the EMA teacher. Reloading after one tiled update reproduced the uninterrupted training state and losses at the end of the second update.

![Matched A100 timing for each of the six blocks. Tiling improves on the original FMM-JEPA in every block, and wide ViT is faster throughout.](../results/figures/tiled_attention_replay.png)

The 93 ms mean saving fell short of the **180 ms target** set from the earlier fixed-update study. The nominal 95% paired Student *t* interval was 45–142 ms, calculated from the six within-block mean differences with five degrees of freedom. It describes timing variation in this one sequence on one A100. The six-block training replay predates the backward-pass correction. Its timings apply to the benchmarked revision. The released weights use the original untiled implementation. [Replay summary and validation checks](../results/tiled_attention_replay.json)

## Matched A100 updates with the corrected public kernel

Notebook 07 timed the released corrected tiled kernel against the corrected gathered reference on one A100 40 GB. Both used the same public EMA encoder tensors, seeded predictor, fresh AdamW optimizer, FP32 inputs and masks. Each update processed 128 images in eight microbatches. The corrected tiled path was faster in **6 of 6 paired blocks**, with median update times of **1.609 s tiled** and **1.698 s gathered** and a median paired speedup of **1.055×**. The loss, gradients, parameter update and checkpoint resume checks passed.

These are complete JEPA compute updates on fixed inputs already resident on the GPU. They exclude input preparation, transfers, compilation, restore, disk I/O and probe evaluation. The 24-seed frozen-probe evidence in the opening section applies to the earlier tiled revision. [Notebook 07](../notebooks/07_validate_tiled_training.ipynb) · [Corrected A100 receipt](../results/public_tiled_training_validation.json)

## Further optimization and accuracy checks

The student’s global backward pass accounted for **149 ms** in the original profile. My next experiment is to profile it again with the tiled local path enabled and time feature projection and normalization, summary construction, and summary readout separately. The measurements will guide where to try fusing operations to reduce intermediate tensor reads and writes, or where to improve the matrix products.

I also plan to test **32 images × 4 accumulation passes** against the current **16 × 8**. Both process 128 images per optimizer update. Larger microbatches give the GPU more work per launch and may increase padding for masked sequences. I’ll test both settings on FMM-JEPA and wide ViT on the same GPU, using matched data and masks, and check full-update time, memory, numerical agreement, and checkpoint continuation.

The first held-out comparison at equal active training time is complete on RESISC45. Wide ViT had the higher mean at six hours, while FMM-JEPA had the higher mean at 8,000 updates. The synthetic A100 sweep also found that the full-update speed ranking changed as image size increased. [Benchmark results at both budgets and across image sizes](BENCHMARKS.md)
