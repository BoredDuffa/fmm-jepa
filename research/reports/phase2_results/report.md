# Phase 2 measurement report

Device class: gpu. Verified 162 unique block receipts.

Block status counts: {'COMPLETE': 162}.
Measurement status counts: {'MEASURED': 2187}.

Fitted curves: 240. Finite positive validation predictions in every fold: 222. Observed pairwise crossover brackets: 37.

The primary sweep uses batch 2 and accumulation 1. The batch 16 × 8 anchor is reported separately in the complete matched-update table and findings.

## Measurements at the largest measured primary grid

| Arm | Stage | Grid tokens | Repetitions | Median seconds | Range (s) |
|---|---|---:|---:|---:|---:|
| archived_fmm | attention_forward | 16384 | 3 | 0.00558 | 0.00438–0.00569 |
| archived_fmm | student_backward | 16384 | 3 | 0.06221 | 0.05920–0.07149 |
| archived_fmm | ema_teacher_forward | 16384 | 3 | 0.03958 | 0.03903–0.03973 |
| archived_fmm | predictor_forward | 16384 | 3 | 0.10856 | 0.08100–0.13661 |
| archived_fmm | complete_update | 16384 | 3 | 4.43441 | 3.03590–5.56624 |
| reference_fmm | attention_forward | 16384 | 3 | 0.00580 | 0.00426–0.00625 |
| reference_fmm | student_backward | 16384 | 3 | 0.06291 | 0.05744–0.07216 |
| reference_fmm | ema_teacher_forward | 16384 | 3 | 0.03928 | 0.03912–0.03979 |
| reference_fmm | predictor_forward | 16384 | 3 | 0.10871 | 0.08093–0.13714 |
| reference_fmm | complete_update | 16384 | 3 | 4.43240 | 3.03667–5.56656 |
| tiled_fmm | attention_forward | 16384 | 3 | 0.00473 | 0.00393–0.00518 |
| tiled_fmm | student_backward | 16384 | 3 | 0.05809 | 0.04975–0.05814 |
| tiled_fmm | ema_teacher_forward | 16384 | 3 | 0.03569 | 0.03502–0.03987 |
| tiled_fmm | predictor_forward | 16384 | 3 | 0.10929 | 0.08462–0.13744 |
| tiled_fmm | complete_update | 16384 | 3 | 4.41329 | 3.02067–5.54650 |
| vit | attention_forward | 16384 | 3 | 0.00596 | 0.00366–0.00968 |
| vit | student_backward | 16384 | 3 | 1.22631 | 0.71994–1.62312 |
| vit | ema_teacher_forward | 16384 | 3 | 0.09766 | 0.09756–0.10333 |
| vit | predictor_forward | 16384 | 3 | 0.10893 | 0.08068–0.13629 |
| vit | complete_update | 16384 | 3 | 5.65678 | 3.76152–7.18085 |
| vit_fused | attention_forward | 16384 | 3 | 0.00603 | 0.00369–0.00756 |
| vit_fused | student_backward | 16384 | 3 | 1.22631 | 0.71983–1.62301 |
| vit_fused | ema_teacher_forward | 16384 | 3 | 0.09748 | 0.09719–0.09758 |
| vit_fused | predictor_forward | 16384 | 3 | 0.10900 | 0.08101–0.13652 |
| vit_fused | complete_update | 16384 | 3 | 5.65683 | 3.76244–7.17731 |
| vit_wide | attention_forward | 16384 | 3 | 0.00598 | 0.00372–0.00967 |
| vit_wide | student_backward | 16384 | 3 | 1.22789 | 0.72438–1.62330 |
| vit_wide | ema_teacher_forward | 16384 | 3 | 0.09806 | 0.09764–0.11293 |
| vit_wide | predictor_forward | 16384 | 3 | 0.11016 | 0.08026–0.13618 |
| vit_wide | complete_update | 16384 | 3 | 5.65865 | 3.76203–7.18347 |

Summaries and fits use completed blocks whose numerical and backend checks did not flag a discrepancy. Raw tables preserve partial stages and failures. The 95% timing interval is not estimated from three repetitions. Shaded ranges show the observed minimum and maximum. See observations.csv for measured components, actual backend evidence, memory, kernel execution and host launch timings. OOMs and unsupported backends are retained in blocks.csv and observations.csv. These fits are exploratory and apply only over measured grids.
