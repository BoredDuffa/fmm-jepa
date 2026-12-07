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

The six-hour runs also give a concrete speed target. For each seed, divide 21,600 seconds by Wide ViT’s accepted update count to get the mean step time FMM-JEPA would need to match its training exposure, assuming no charged retries before that update. Relative to the observed FMM-JEPA step times, the required reductions average **9.50%** across the three seeds. This target concerns the number of images seen. Accuracy at that speed remains an empirical question. [Endpoint clocks and update counts](../results/tables/resisc45_endpoints.csv)

## A100 scaling · synthetic full training updates

With two images per update and 8×8 patches, tiled FMM-JEPA took longer than both ViTs at **384×384** and less time at **512×512** on all three matched fixtures at each size. At **1,024×1,024**, the median paired reduction in update time was about **22%** against both controls. These runs used synthetic inputs already on one A100. In a separate 256×256, batch-128 synthetic test, both ViTs were faster. Image size, mask length, batch size, precision and backend all affect the comparison. [Scaling report](https://github.com/BoredDuffa/fmm-jepa/blob/20747f31ebaa229a24ffab2865e348b9072a6f97/research/reports/phase2_scaling_findings.md) · [Matched timing data](https://github.com/BoredDuffa/fmm-jepa/blob/20747f31ebaa229a24ffab2865e348b9072a6f97/research/reports/phase2_results/matched-update-timings.csv)

![Median paired training-update time saved by FMM-JEPA against Wide ViT at eight image sizes. The gain crosses zero between 384 and 512 pixels.](../results/figures/a100_scaling_crossover.png)

## What scales linearly

For one encoder head with $N$ padded token slots, feature rank $R$, head width $d$, and $L$ possible local neighbours per query, the modelled forward mixing contractions use $N(4Rd + R + 2Ld + 2d)$ scalar multiplications. That is $O(N)$ when $R$, $d$, and $L$ stay fixed. If rank grows with the token count, the bound grows with it. The proofs give $O(N\log N)$ for logarithmic rank and $O(N^{3/2})$ for square-root rank, with head width and neighbourhood size fixed. [Lean operation counts](https://github.com/BoredDuffa/fmm-jepa/blob/20747f31ebaa229a24ffab2865e348b9072a6f97/research/formal/FMMJEPA/TimeComplexity.lean) · [Lean rank bounds](https://github.com/BoredDuffa/fmm-jepa/blob/20747f31ebaa229a24ffab2865e348b9072a6f97/research/formal/FMMJEPA/RankRegimes.lean)

The full JEPA update also runs a dense predictor. For one predictor head and layer, each call on $P$ padded context and target slots takes $2dP^2$ score and value multiplications, with $d$ the predictor head width. Under the current target policy, the target slot count grows in proportion to the number of image patches, so this term gives the full update a quadratic arithmetic lower bound. [Lean predictor bounds](https://github.com/BoredDuffa/fmm-jepa/blob/20747f31ebaa229a24ffab2865e348b9072a6f97/research/formal/FMMJEPA/PredictorSequenceCost.lean) · [Target policy and scaling analysis](https://github.com/BoredDuffa/fmm-jepa/blob/20747f31ebaa229a24ffab2865e348b9072a6f97/research/reports/phase2_scaling_findings.md) · [Pinned Lean verification receipt](https://github.com/BoredDuffa/fmm-jepa/blob/20747f31ebaa229a24ffab2865e348b9072a6f97/research/reports/formal_verification.json)

The A100 sweep measures step time. The accuracy experiments measure what the encoders learned at fixed updates or fixed training time. A theoretical convergence rate for training remains open.

## Caltech-256 · development pilot

In the first matched wave, each encoder trained for **8,000 updates** and the frozen probes scored the same **2,560 development images**. [Endpoint counts and timings](../results/tables/caltech256_development_first_wave.csv)

| Encoder | Correct / 2,560 | Frozen-probe top-1 | Active seconds per update |
| --- | ---: | ---: | ---: |
| Faster FMM-JEPA | 572 | 22.34% | 3.026 |
| Standard ViT | 473 | 18.48% | 2.760 |
| Wide ViT | 465 | 18.16% | 2.757 |

On this development seed, faster FMM-JEPA scored **4.18 percentage points above Wide ViT** and took about **9.8% longer per update**. The overall pilot covers equal updates and six active hours. The last verified snapshot had scored **6 of 18** development endpoints. The table covers the three endpoints from the first equal-update seed. The pilot is paused and the held-out comparison remains pending.
