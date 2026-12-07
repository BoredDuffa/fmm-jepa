# FMM-JEPA benchmark update

**7 December 2026.** The same architecture can lead on accuracy at a fixed number of updates and trail at a fixed training time. The Food101 replay measures the effect of speeding up local attention. RESISC45 tests both budgets on held-out images. A separate A100 sweep measures how update time changes with image size.

## Food101 · 24 completed replay seeds

| Encoder | Mean frozen-probe top-1 | Seconds per update |
| --- | ---: | ---: |
| Earlier tiled FMM-JEPA | 18.9794% | 2.451 |
| Original FMM-JEPA | 18.9785% | 2.813 |
| Standard ViT | 16.6444% | 2.449 |
| Wide ViT | 16.4901% | 2.457 |

Over 8,000 updates per seed, tiling reduced mean per-seed median step time by **12.87%** and saved **48.36 active GPU-minutes per seed** on average. Of 121,200 paired top-1 predictions, 14 changed and the total number of correct predictions increased by one. The corrected kernel selected by the public loader passed a separate A100 update and resume test. [Replay details and validation](SPEED.md#food101-speed-replay) · [Per-seed scores and timing](../results/tables/tiled_food101_replay.csv)

## RESISC45 · held-out scene classification

All three models trained on the same 18,892 training images. Frozen linear classifiers scored the same 6,300 held-out images for each arm. Each budget used the same three matched seeds at 256-pixel resolution with 128 image exposures per optimizer update.

| Training budget | Faster FMM-JEPA | Standard ViT | Wide ViT | FMM minus Wide ViT (97.5% paired interval) |
| --- | ---: | ---: | ---: | ---: |
| 8,000 updates | 60.86% | 59.63% | 59.53% | +1.33 pp [−2.05, +4.70] |
| 6 active training hours | 61.98% | 62.65% | 62.93% | −0.95 pp [−13.44, +11.55] |

FMM-JEPA led Wide ViT on three of three seeds at equal updates and one of three at equal active time. At six hours, FMM-JEPA completed 8,622 updates on average and Wide ViT completed 9,528. Both intervals include zero. The registered superiority criterion required both primary lower bounds to exceed **+0.5 percentage points** and was unmet. The per-seed table includes accuracy counts, eligible training time and accepted updates for all 18 endpoints. [Per-seed endpoint data](../results/tables/resisc45_endpoints.csv)

## A100 scaling · synthetic full training updates

With two images per update and 8×8 patches, tiled FMM-JEPA took longer than both ViTs at **384×384** and less time at **512×512** on all three matched fixtures at each size. At **1,024×1,024**, the median paired reduction in update time was about **22%** against both controls. These runs used synthetic inputs already on one A100. In a separate 256×256, batch-128 synthetic test, both ViTs were faster. Image size, mask length, batch size, precision and backend all affect the comparison. [Scaling report](https://github.com/BoredDuffa/fmm-jepa/blob/20747f31ebaa229a24ffab2865e348b9072a6f97/research/reports/phase2_scaling_findings.md) · [Matched timing data](https://github.com/BoredDuffa/fmm-jepa/blob/20747f31ebaa229a24ffab2865e348b9072a6f97/research/reports/phase2_results/matched-update-timings.csv)

![Median paired training-update time saved by FMM-JEPA against Wide ViT at eight image sizes. The gain crosses zero between 384 and 512 pixels.](../results/figures/a100_scaling_crossover.png)

## Caltech-256 · development pilot

The pilot compares the same three encoder designs at 8,000 updates and six active hours. The last verified snapshot contained **6 of 18** development scores. The pilot is paused and the held-out test is pending.
