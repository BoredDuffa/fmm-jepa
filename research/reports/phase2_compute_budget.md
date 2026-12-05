# Compute plan for scaling and the two dataset benchmarks

## Phase 2 approval and scope

The preliminary synthetic sweep has a ceiling of **4 active A100-hours on one physical A100**. Screening can consume at most 1 hour, and the extension at most 3. The extension requires a review of the screening receipts. CPU checks and archived observations do not constitute an accelerator scaling result.

| Wave | Resolution in pixels, patch 8 | Microbatch × accumulation | Independent blocks per arm and size | Number of arm blocks | Planning range | Hard ceiling |
|---|---|---|---:|---:|---:|---:|
| Screen | 64, 128, 192, 256 | 2 × 1 | 3 | 72 | 0.3–1 A100-hour | 1 hour |
| Extend | 384, 512, 768, 1024 | 2 × 1 | 3 | 72 | shared with anchor | 3 hours including anchor |
| Production-shape anchor | 256 | 16 × 8 | 3 | 18 | 0.5–3 A100-hours for extension plus anchor | within extension |

Each block includes separate warmups, multiple component stages, a synchronized complete training update and, in the first repetition, separate profiler replays. The timing ranges above are planning judgments. Large-grid runtimes and backend availability have not been inferred from Food101 accuracy data. Out-of-memory, unsupported FP32 fused attention, timeouts and unmeasured conditions are reported. There is no promise that all 162 blocks fit. If a cloud provider bills an entire multi-GPU instance, active job hours and the provider invoice can differ.

## Phase 3 and 4 planning inputs

The estimates below use the 21 complete matched Food101 seeds in the implementation freeze. Original and tiled training used 8,000 successful updates, 256-pixel images, patch size 8, microbatch 16 and accumulation 8, for 128 image exposures per optimizer update. The historical tiled-FMM training trajectory used the archived backward convention. Timing transfer to the corrected architecture and a new dataset requires pilot measurements. Sources are the [21-seed summary at the architecture freeze](https://github.com/BoredDuffa/fmm-jepa/blob/92df0c8f761aca4d3a6fc9e1879857f4837f33ba/results/tiled_food101_replay.json) and [same-revision engineering rows](https://github.com/BoredDuffa/fmm-jepa/blob/92df0c8f761aca4d3a6fc9e1879857f4837f33ba/results/tables/tiled_food101_replay.csv).

| Arm | Mean charged training seconds / update | Mean frozen probe charge (s) | Mean full active hours / Food101 seed |
|---|---:|---:|---:|
| Tiled FMM | 2.71937 | 87.86 | 6.06744 |
| Standard ViT | 2.71215 | 81.25 | 6.04956 |
| Wider ViT | 2.72492 | 82.20 | 6.07821 |

The training and probe columns come from the per-job campaign ledgers for seeds 2026111801–2026111821. One interrupted reservation on standard ViT and one on wide ViT received a conservative full charge. The right column agrees with the public per-seed export. These are aggregate costs, including runner and checkpoint handling. A median step-latency measurement would understate the GPU allocation needed for a run.

For a proposed training membership of size $N$, effective batch 128, and $E$ complete exposure-equivalent epochs with continuous sampling, use $U=\lceil EN/128\rceil$. For $n$ matched seed triplets with per-arm training costs $c_a$ seconds/update, the equal-update training budget is $nU\sum_a c_a/3600$ active GPU-hours. A forced epoch-boundary drop or pad alters $U$. Freeze the exact membership and sampling rule first. At equal-compute budget $C$ training GPU-hours per arm, the separate comparator training experiment uses $3nC$ GPU-hours. Add frozen embedding extraction/probes, development, setup, recovery and storage to both estimates. The figures below illustrate planning choices; final confirmation size follows the development pilot's precision/power calculation.

| Dataset scenario | Examples in proposed training membership | Equal-update budget | Updates per arm | Training GPU-hours for 24 triplets | Ideal wall days on 3 equally loaded A100s |
|---|---:|---:|---:|---:|---:|
| ImageNet-100 | 114,027 | 50 exposure-equivalent epochs | 44,542 | 2,422.0 | 33.64 |
| ImageNet-100 | 114,027 | 100 exposure-equivalent epochs | 89,084 | 4,844.1 | 67.28 |
| RESISC45 | 18,892 | 50 exposure-equivalent epochs | 7,380 | 401.3 | 5.57 |
| RESISC45 | 18,892 | 100 exposure-equivalent epochs | 14,760 | 802.6 | 11.15 |
| Either dataset | depends on frozen split | Same 8,000 updates as Food101 | 8,000 | 435.0 | 6.04 |

The current candidate ImageNet-100 split has **114,027 train, 12,662 development and 5,000 final examples**. The previously quoted 126,689 included the development examples. Its pixel audit is pending. RESISC45 preparation retained **18,892 train, 6,299 development and 6,300 test examples**; the earlier 18,900 was the pre-audit training assumption. Only training membership enters the update calculations above. At 8,000 updates the candidate memberships receive approximately **8.98 ImageNet-100 or 54.20 RESISC45 exposure-equivalent epochs**. The earlier full-source assumptions would have implied 49,488/98,976 ImageNet updates or 7,383/14,766 RESISC updates at 50/100 epochs. The GPU-hour rates are historical Food101 measurements. Neither dataset has a measured training rate under this plan. See the [dataset provenance and split protocol](../protocols/dataset_provenance.md).

At an independent equal-compute cap of 6 training GPU-hours per arm, add **432 training GPU-hours per dataset** for 24 triplets. For the 8,000-update design plus the separate 6-hour design this is about **867 training GPU-hours per dataset**, before evaluation. Applying the Food101 probe duration unchanged would add about 1.68 GPU-hours per 24-triplet experiment, but probe time depends on membership and class count. Three development triplets at 8,000 updates cost about 54.4 training GPU-hours per dataset; those seeds must stay out of confirmation. Twelve confirmation triplets cost half of the 24-triplet totals. These future benchmark workloads have no spend authorization under the Phase 2 cap.

At 8,000 updates, 12 triplets mean 36 training runs. Finishing those within 40 hours on three devices would require a 3-hour-20-minute full run per arm. Assuming a five-minute probe, training would need to average at most 1.4625 seconds/update. The historical charged training time in the table averages 2.719 seconds/update; future-dataset cost projections do not assume that improvement.

## Cost risks and next measurement

Larger images change the full teacher grid and the predictor's dense attention sequences. CPU decode, augmentation, storage throughput, checkpoint hashing and resume overhead can change end-to-end speed even at a fixed grid. The historical trainer appended per-update traces and rewrote cumulative traces and checkpoint state at regular boundaries. One Food101 job produced approximately 207 MB of trace JSON at 8,000 updates. Until the longer runner is measured, extrapolation to about 89,000 updates may materially understate I/O cost. Keep the primary representation architecture frozen while addressing any separately justified data/runner engineering.

Record the actual rate per billed instance-hour and the number of billed GPUs before converting GPU-hours into money. An equal-update pilot at registered input shapes on each licensed dataset supplies the missing throughput, trace-growth and evaluation measurements. It also supplies variance for choosing the number of confirmation seeds.
