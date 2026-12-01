# How I’m speeding up FMM-JEPA

The 24-seed study used the original FMM-JEPA mixer. It improved frozen-probe accuracy at 8,000 updates and took an average of 48 minutes longer than wide ViT. The timing breakdown placed almost all of the difference in model compute. [Figure atlas](../results/fmm_jepa_figure_atlas.pdf)

## Profile a complete training update

I profiled the original model on real Food101 batches in FP32 on one A100. Each optimizer update processed 128 images as eight microbatches of 16. I timed the student’s forward and backward passes and the EMA teacher’s forward pass separately for the two attention branches.

| Attention work | Student forward | Student backward | Teacher forward | Total per update |
| --- | ---: | ---: | ---: | ---: |
| Local attention | 30 ms | 62 ms | 27 ms | 119 ms |
| Global attention | 54 ms | 149 ms | 38 ms | 242 ms |

These component timings come from a short instrumented replay. Totals are calculated before rounding. Shared projections, the gate, the predictor, and the rest of the training step sit outside these branch totals. [Profile and local kernel measurements](../results/attention_profile.json)

## Replace the local gather with a tiled reduction

Each patch attends to at most nine visible patches on the original grid, including itself. The original path builds a tensor of the neighboring keys and values for every query. At the full teacher shape, that gather alone contains **216 MiB** of FP32 values per layer and microbatch.

The replacement works on a tile of queries at a time. It reads each valid neighbor directly and maintains a running maximum, a softmax normalizer, and a weighted sum of values. Dividing the sum by the normalizer gives the same local softmax output. The backward pass reconstructs the weights using the saved log-normalizer and uses the saved output to compute gradients. Masked gaps and padded positions are handled on the original patch grid. The global summaries, gate, and prediction objective use the original definitions. [Reference mixer](../recovered_source/experiments/19_compute_and_gate/operator.ipynb) · [Mathematical formulation](ATTENTION.md)

The tiled kernel is specialized for FP32, 64-dimensional heads, and a radius-one neighborhood. It passed **80 numerical checks**, including comparisons against a small double-precision reference and tests on full teacher and masked student inputs. In the isolated teacher forward benchmark, incremental peak allocation fell from **240 MiB to about 48 MiB**. [Profile and local kernel measurements](../results/attention_profile.json)

Run the [public tiled attention notebook](../notebooks/05_tiled_local_attention.ipynb) for the kernel, CUDA checks, and operator microbenchmark. Its default CPU mode checks the reference fallback against a dense oracle. The CUDA mode exercises the optimized kernel.

## Replay real training on the same GPU

Both FMM-JEPA variants started from the same model and optimizer checkpoint at update 1,000. Wide ViT started from its own checkpoint at the same seed and update. The three arms received the same images, augmentations, and masks in each of six timing blocks, with three measured updates per block and balanced execution order.

| Implementation | Seconds per full training update | Peak allocation |
| --- | ---: | ---: |
| Original FMM-JEPA | 2.476 | 2.750 GiB |
| Tiled FMM-JEPA | 2.383 | 2.210 GiB |
| Wide ViT | 2.159 | 1.768 GiB |

Tiling saved **93 ms per update (3.8%)** and reduced peak allocation by **19.6%**. It improved timing in all six blocks and closed **29.4%** of the measured gap to wide ViT, leaving **224 ms per update**. The one-step comparison passed the loss, gradient, and parameter-update checks, including the EMA teacher. The separate save-and-resume check reproduced the uninterrupted tiled run exactly over the tested continuation.

![Matched A100 timing for each of the six blocks. Tiling improves on the original FMM-JEPA in every block, and wide ViT is faster throughout.](../results/figures/tiled_attention_replay.png)

The plotted 180 ms target was set using the earlier fixed-update study. The replay measures speed, memory, and short-run numerical agreement for one seed. Accuracy after a full training run with the tiled implementation remains open. The released weights use the original study implementation. [Replay data and validation checks](../results/tiled_attention_replay.json)

## Target the global backward pass next

The student’s global backward pass accounted for **149 ms** in the original profile. My next experiment is to profile it again with the tiled local path enabled and time feature projection and normalization, summary construction, and summary readout separately. The measurements will guide where to try fusing operations to reduce intermediate tensor reads and writes, or where to improve the matrix products.

I also plan to test **32 images × 4 accumulation passes** against the current **16 × 8**. Both process 128 images per optimizer update. Larger microbatches give the GPU more work per launch and may increase padding for masked sequences. I’ll test both settings on FMM-JEPA and wide ViT on the same GPU, using matched data and masks, and check full-update time, memory, numerical agreement, and checkpoint continuation.

For the accuracy comparison, the goal is to measure frozen-probe accuracy at the **same elapsed GPU time**. A full Food101 comparison needs both the optimized encoder and wide ViT trained on the same full training split.
