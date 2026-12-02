# How I’m speeding up FMM-JEPA

## Speed fix in progress

**2 December 2026.** Training for the faster version has finished across all 24 seeds. In the six-seed preview, faster FMM-JEPA **matched the original’s reported top-1 accuracy on every seed**, averaging **18.97%**. It took **2.456 seconds per update**, down from **2.813 seconds** and close to both ViT controls. I’m targeting a public release by the end of the week of 30 November.

Each cell shows frozen linear-probe top-1 accuracy, rounded to two decimal places, followed by seconds per optimizer update. The original model and ViT scores can be checked against the released study data. [Original per-seed accuracy records](../results/tables/confirmation_endpoints.csv)

| Seed | Faster FMM-JEPA | Original FMM-JEPA | Standard ViT | Wide ViT |
| --- | ---: | ---: | ---: | ---: |
| 1 | 19.05% · 2.459 s | 19.05% · 2.817 s | 14.34% · 2.496 s | 14.63% · 2.466 s |
| 2 | 18.44% · 2.438 s | 18.44% · 2.812 s | 16.99% · 2.432 s | 16.53% · 2.487 s |
| 3 | 18.71% · 2.479 s | 18.71% · 2.816 s | 17.56% · 2.451 s | 17.60% · 2.455 s |
| 4 | 19.37% · 2.459 s | 19.37% · 2.798 s | 16.48% · 2.435 s | 16.04% · 2.443 s |
| 5 | 18.81% · 2.433 s | 18.81% · 2.819 s | 15.62% · 2.443 s | 14.53% · 2.469 s |
| 6 | 19.45% · 2.470 s | 19.45% · 2.815 s | 16.57% · 2.432 s | 16.42% · 2.434 s |
| **Six-seed mean** | **18.97% · 2.456 s** | **18.97% · 2.813 s** | **16.26% · 2.448 s** | **15.96% · 2.459 s** |

The faster version led both ViT controls on all six seeds shown. It averaged **3.01 percentage points above Wide ViT** and **2.71 above Standard ViT**, with step times within **3 ms of Wide ViT** and **8 ms of Standard ViT** on the reported means. Compared with original FMM-JEPA, it saved about **357 ms per update (12.7%)** and **49 minutes of elapsed training time** per run.

<details>
<summary>Elapsed training time by seed</summary>

| Seed | Faster FMM-JEPA | Original FMM-JEPA | Standard ViT | Wide ViT |
| --- | ---: | ---: | ---: | ---: |
| 1 | 6h 06m | 6h 53m | 6h 10m | 6h 10m |
| 2 | 6h 03m | 6h 57m | 6h 01m | 6h 09m |
| 3 | 6h 09m | 6h 54m | 6h 04m | 6h 04m |
| 4 | 6h 05m | 6h 51m | 6h 01m | 6h 02m |
| 5 | 6h 02m | 6h 53m | 6h 02m | 6h 06m |
| 6 | 6h 06m | 6h 53m | 6h 00m | 6h 01m |
| **Reported six-seed mean** | **6h 05m** | **6h 54m** | **6h 03m** | **6h 06m** |

</details>

The faster version’s readout above covers six seeds. The full 24-seed frozen-probe results will show whether the same pattern holds across the completed runs. The original model’s published 24-seed gain over Wide ViT was **2.49 percentage points**. [Original study protocol](STUDY.md)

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

## Further optimization and accuracy checks

The student’s global backward pass accounted for **149 ms** in the original profile. My next experiment is to profile it again with the tiled local path enabled and time feature projection and normalization, summary construction, and summary readout separately. The measurements will guide where to try fusing operations to reduce intermediate tensor reads and writes, or where to improve the matrix products.

I also plan to test **32 images × 4 accumulation passes** against the current **16 × 8**. Both process 128 images per optimizer update. Larger microbatches give the GPU more work per launch and may increase padding for masked sequences. I’ll test both settings on FMM-JEPA and wide ViT on the same GPU, using matched data and masks, and check full-update time, memory, numerical agreement, and checkpoint continuation.

For the accuracy comparison, the goal is to measure frozen-probe accuracy at the **same elapsed GPU time**. A full Food101 comparison needs both the optimized encoder and wide ViT trained on the same full training split.
