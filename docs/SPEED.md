# How I’m speeding up FMM-JEPA

<a id="speed-fix-in-progress"></a>

## Food101 speed replay

**Interim snapshot, 3 December 2026 at 13:25 UTC.** The faster FMM-JEPA completed 21 of 24 registered seeds. Seeds 22–24 were still training. Each model used 8,000 updates on the same 10,100 Food101 training images. The frozen linear classifier for each seed scored the same 5,050 evaluation images. The original FMM-JEPA and both ViT scores come from their archived matched runs.

| Model | Frozen-probe top-1 | Seconds per update | Active GPU-hours per scored seed |
| --- | ---: | ---: | ---: |
| Tiled FMM-JEPA | 18.98% | 2.452 | 6.07 |
| Original FMM-JEPA | 18.98% | 2.810 | 6.87 |
| Standard ViT | 16.65% | 2.448 | 6.05 |
| Wide ViT | 16.56% | 2.455 | 6.08 |

The tiled model beat standard ViT in 20 of 21 seeds and wide ViT in 19. Against original FMM-JEPA, top-1 accuracy matched on 20 seeds. On seed 14 the tiled model classified one additional image correctly. The step statistic averages each seed's median over updates 3–8,000. Active GPU time includes training, checkpointing and the final probe. All 21 FMM comparisons have settled charges for both arms. Two archived ViT runs include conservative charges after interruptions.

The training runner pinned the tiled implementation with SHA-256 `d6f57afe9e2409c14a7d7d7757f64096383049dd7c4a498893f90129c4a78553`. Notebook 05 contains the subsequent backward-pass corrections. The table measures the earlier implementation. [Kernel history and validation](#replace-the-local-gather-with-a-tiled-reduction)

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
