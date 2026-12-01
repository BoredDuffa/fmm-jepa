# Speed and memory

The 24-seed study used the original FMM-JEPA mixer. At 8,000 updates it improved frozen-probe accuracy and used more training time and memory. Per-seed timings and the input preparation versus compute breakdown are in the [figure atlas](../results/fmm_jepa_figure_atlas.pdf).

## Tiled local attention replay

A later engineering experiment evaluated a tiled implementation of the same radius-one neighborhood softmax. It started from update 1,000 for the first registered seed. Each arm ran six timing blocks on one A100, with three measured updates per block and matched image and mask traces.

| Implementation | Seconds per full training update | Peak allocation |
| --- | ---: | ---: |
| Original FMM-JEPA | 2.476 | 2.750 GiB |
| Tiled FMM-JEPA | 2.383 | 2.210 GiB |
| Wide ViT | 2.159 | 1.768 GiB |

The tiled path reduced mean update time by **3.8%** and peak allocation by **19.6%** relative to the original path. It recovered **29.4% of the original time gap** to wide ViT. The halfway target and wide-ViT parity were unmet. The one-step numerical and checkpoint continuation comparisons passed within their recorded tolerances.

These timing blocks describe machine variation for one seed. They do not measure accuracy or transfer after training with the tiled implementation. The released weights and notebook examples use the original study implementation. An equal-GPU-time comparison is still needed to establish an accuracy result for the speed work.

[Machine-readable replay summary and paired timing blocks](../results/tiled_attention_replay.json)
