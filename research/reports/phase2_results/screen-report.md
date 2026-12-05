# Phase 2 measurement report

Device class: gpu. Verified 72 unique block receipts.

Block status counts: {'COMPLETE': 72}.
Measurement status counts: {'MEASURED': 972}.

Eligible fitted curves: 192. Observed crossover brackets: 6.

The primary sweep uses batch 2 and accumulation 1. The batch 16 × 8 anchor appears only in the raw tables.

## Measurements at the largest measured primary grid

| Arm | Stage | Grid tokens | Repetitions | Median seconds | Range (s) |
|---|---|---:|---:|---:|---:|
| archived_fmm | attention_forward | 1024 | 3 | 0.00391 | 0.00374–0.00468 |
| archived_fmm | student_backward | 1024 | 3 | 0.02656 | 0.02580–0.03033 |
| archived_fmm | ema_teacher_forward | 1024 | 3 | 0.01766 | 0.01766–0.02022 |
| archived_fmm | predictor_forward | 1024 | 3 | 0.01925 | 0.01924–0.02247 |
| archived_fmm | complete_update | 1024 | 3 | 0.14392 | 0.14180–0.16956 |
| reference_fmm | attention_forward | 1024 | 3 | 0.00391 | 0.00371–0.00456 |
| reference_fmm | student_backward | 1024 | 3 | 0.02532 | 0.02530–0.04071 |
| reference_fmm | ema_teacher_forward | 1024 | 3 | 0.01750 | 0.01721–0.02039 |
| reference_fmm | predictor_forward | 1024 | 3 | 0.01983 | 0.01907–0.02205 |
| reference_fmm | complete_update | 1024 | 3 | 0.15162 | 0.13856–0.16556 |
| tiled_fmm | attention_forward | 1024 | 3 | 0.00328 | 0.00322–0.00390 |
| tiled_fmm | student_backward | 1024 | 3 | 0.02267 | 0.02224–0.02670 |
| tiled_fmm | ema_teacher_forward | 1024 | 3 | 0.01579 | 0.01566–0.01802 |
| tiled_fmm | predictor_forward | 1024 | 3 | 0.01945 | 0.01883–0.02232 |
| tiled_fmm | complete_update | 1024 | 3 | 0.13382 | 0.13327–0.16098 |
| vit | attention_forward | 1024 | 3 | 0.00047 | 0.00046–0.00050 |
| vit | student_backward | 1024 | 3 | 0.00939 | 0.00877–0.01126 |
| vit | ema_teacher_forward | 1024 | 3 | 0.00713 | 0.00698–0.00845 |
| vit | predictor_forward | 1024 | 3 | 0.01927 | 0.01917–0.02232 |
| vit | complete_update | 1024 | 3 | 0.10806 | 0.10274–0.12987 |
| vit_fused | attention_forward | 1024 | 3 | 0.00046 | 0.00045–0.00051 |
| vit_fused | student_backward | 1024 | 3 | 0.00942 | 0.00874–0.01085 |
| vit_fused | ema_teacher_forward | 1024 | 3 | 0.00712 | 0.00704–0.00803 |
| vit_fused | predictor_forward | 1024 | 3 | 0.01931 | 0.01895–0.02285 |
| vit_fused | complete_update | 1024 | 3 | 0.10880 | 0.10180–0.11111 |
| vit_wide | attention_forward | 1024 | 3 | 0.00050 | 0.00049–0.00052 |
| vit_wide | student_backward | 1024 | 3 | 0.00938 | 0.00869–0.01103 |
| vit_wide | ema_teacher_forward | 1024 | 3 | 0.00712 | 0.00686–0.00797 |
| vit_wide | predictor_forward | 1024 | 3 | 0.01926 | 0.01911–0.02335 |
| vit_wide | complete_update | 1024 | 3 | 0.10771 | 0.10226–0.11055 |

The 95% timing interval is not estimated from three repetitions. Shaded ranges show the observed minimum and maximum. See observations.csv for measured components, actual backend evidence, memory, kernel execution and host launch timings. OOMs and unsupported backends are retained in blocks.csv and observations.csv. These fits are exploratory and apply only over measured grids.
