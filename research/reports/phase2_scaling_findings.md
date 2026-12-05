# Where the frozen FMM-JEPA changes speed

**Tiled FMM-JEPA changed from slower to faster than both dense ViTs between 2,304 and 4,096 original-grid patches on the tested A100 at effective batch two.** At 16,384 patches its median full update took 4.413 s against 5.657 s for standard ViT. At the historical 256-pixel, effective-batch-128 shape, the direction reversed. Tiled took 1.623 s versus 1.426 s for standard ViT, while saving 5.11% paired time against corrected gathered FMM. These are execution results on synthetic device-resident inputs.

All 162 randomized architecture–shape–block combinations finished: 72 screening blocks followed by 90 extension blocks. The campaign measured 2,187 component timings and completed 432 profiler replays. The screen charged 740.115 s and the reviewed extension 1,649.370 s, or **0.664 active A100-hours total**. There were no OOMs, timeouts, profiling failures or numerical discrepancies among checked cases. All 81 FMM oracle checks passed. The dense controls passed 48 checks, and 33 dense checks exceeded the registered size limit for the explicit quadratic FP32 oracle. Those 33 timings remain observed but their outputs and gradients were not oracle-checked at those shapes.

![Timing of the complete update, isolated attention and implementation gain](phase2_results/overview.svg)

The left panel shows complete update medians. The middle panel compares the fastest observed dense attention among three tags with tiled FMM within each mask fixture; values above one favor tiled. The right panel compares tiled with corrected gathered FMM. Shading spans the three observations at each grid.

## Complete updates across the primary sweep

Wall times are seconds per synthetic update with microbatch two and one accumulation. Percentage time saved is the median of the three within-fixture percentages relative to standard ViT. Negative values mean the tiled update took longer.

| Original patches | Image width | Archived FMM | Gathered FMM | Tiled FMM | Standard ViT | Wide ViT | Forced dense | Paired time saved vs standard ViT |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 64 | 0.132 | 0.133 | 0.151 | 0.084 | 0.085 | 0.090 | −53.83% |
| 256 | 128 | 0.138 | 0.155 | 0.131 | 0.094 | 0.093 | 0.091 | −41.36% |
| 576 | 192 | 0.141 | 0.141 | 0.132 | 0.099 | 0.093 | 0.094 | −43.39% |
| 1,024 | 256 | 0.144 | 0.152 | 0.134 | 0.108 | 0.108 | 0.109 | −23.95% |
| 2,304 | 384 | 0.195 | 0.193 | 0.189 | 0.172 | 0.177 | 0.173 | −5.45% |
| 4,096 | 512 | 0.378 | 0.383 | 0.371 | 0.416 | 0.416 | 0.417 | +10.72% |
| 9,216 | 768 | 1.465 | 1.474 | 1.450 | 1.806 | 1.801 | 1.805 | +19.71% |
| 16,384 | 1,024 | 4.434 | 4.432 | 4.413 | 5.657 | 5.659 | 5.657 | +21.98% |

## Historical training-shape anchor

At 256 pixels with 16 examples per microbatch and eight accumulation steps, all three full updates favored tiled over gathered FMM, and all three favored both dense ViTs over tiled. The paired time saved by tiling relative to gathered FMM was 5.11%, with observed range 4.92–6.09%. In the same fixtures, tiled took 13.78% longer than standard ViT (13.10–15.25%). The profiled tiled full update called the tiled path 64 times. Each smaller-batch profiled update called it eight times.

| Model | Median seconds/update | Observed range | Median images/s | Median peak allocated GiB |
|---|---:|---:|---:|---:|
| Archived FMM | 1.694 | 1.670–1.992 | 75.57 | 2.694 |
| Corrected gathered FMM | 1.710 | 1.693–2.009 | 74.85 | 2.688 |
| Tiled FMM | 1.623 | 1.590–1.910 | 78.88 | 2.195 |
| Standard ViT | 1.426 | 1.380–1.689 | 89.76 | 1.764 |
| Wide ViT | 1.389 | 1.384–1.740 | 92.14 | 1.781 |
| Forced efficient dense | 1.398 | 1.368–1.650 | 91.58 | 1.765 |

## What the timer includes

Six implementations ran on the same NVIDIA A100-SXM4-40GB in deterministic FP32 with TF32 disabled. Each image size uses three independent synthetic image/mask fixtures and seeded, randomized arm order. The public masker, patch size eight, encoder geometry, dense target predictor, optimizer and EMA match the released implementation. The seed used for model initialization is fixed across all timing replicates. The student sees the compact padded context, the teacher sees the full grid, and the predictor evaluates four distinct context-plus-target sequences. Different masks can produce noticeably different runtimes within one grid. The uncertainties below are observed ranges over three blocks, not population confidence intervals.

The archived FMM uses its original backward computation. The corrected gathered and tiled variants use the validated derivative. Standard and widened ViT are the two historical dense releases. A sixth control explicitly requests an eligible fused SDPA backend at the same precision and mask. All arms include the same public JEPA loss and four target predictions. Every trial warms the selected operator and optimizer state before its measured update. Synchronization bounds the measured wall time. Inputs already reside on the device. These timings do not estimate image-decoding or storage cost, or measure downstream accuracy.

**Isolated attention** means the complete Q/K/V attention calculation after input projection. The FMM value covers its learned feature maps, global summaries, local-neighbor indexing, local attention and convex mixture. Its dense control runs masked SDPA. It excludes shared QKV/output projections and the MLP. **Local attention** is the narrower branch benchmark with its neighbor indices already prepared; it includes gathered K/V materialization in the reference implementation. The isolated encoder benchmark includes a complete full-grid forward and directional backward. Student backward instead uses the compact mask, with its forward graph prepared before timing. Predictor-forward and full-update timings come from different timed calls, so their ratio describes pressure from the predictor without serving as an additive breakdown.

## Paired timing at the historical image size with batch two

At 256 pixels, or 1,024 original patches, with microbatch two and one accumulation, the independent medians were 133.82 ms for tiled FMM, 151.62 ms for corrected gathered FMM, 108.06 ms for standard ViT and 107.71 ms for wide ViT. The ratio of the two FMM medians gives 11.74% time saved. The paired median of the three percentage savings is 3.41%, with observed range 2.77–12.10%. The paired estimator compares like masks within their randomized block.

| Block | Corrected gathered (ms) | Tiled (ms) | Paired time saved | Actual order within this grid |
|---:|---:|---:|---:|---|
| 0 | 165.56 | 160.98 | 2.77% | forced dense, standard ViT, archived FMM, gathered FMM, wide ViT, tiled FMM |
| 1 | 151.62 | 133.27 | 12.10% | tiled FMM, gathered FMM, forced dense, wide ViT, archived FMM, standard ViT |
| 2 | 138.56 | 133.82 | 3.41% | tiled FMM, gathered FMM, forced dense, archived FMM, standard ViT, wide ViT |

The [full matched table](phase2_results/matched-update-timings.csv) contains all six arms, the shuffled order and paired time savings for every fixture and for the separate effective-batch-128 anchor.

## Registered predictions and computational regimes

**H1 · Local allocation.** Tiling reduced the incremental peak of isolated local attention at each grid. The median paired reductions were 30.45, 55.90, 123.79 and 213.63 MiB at 2,304, 4,096, 9,216 and 16,384 original patches. Avoiding gathered neighbor tensors saves memory even where the dense ViT has lower absolute memory across the entire model. At 16,384 patches the medians of total peak allocated memory per complete update were 3.277 GiB tiled, 4.029 GiB gathered and 2.613 GiB standard ViT.

**H2 · Isolated attention.** The comparison divides the fastest observed dense time by tiled FMM time in each paired fixture. The three dense tags have the same isolated Q/K/V geometry. Using their minimum favors the dense control and can reward measurement noise. Forward attention changed direction between 9,216 and 16,384 original patches. At 16,384, the median ratio was 1.259×, with observed range 0.932–1.460×; tiled won on two of three masks. Backward crossed earlier, between 1,024 and 2,304 patches, and reached 25.99× at the last grid. Restricting the comparison to default versus forced standard-width dense attention gives the same two crossover brackets. These brackets apply to the observed masked shapes and backend on this A100.

**H3 · Predictor-forward share.** The prediction of a growing predictor-forward fraction was contradicted. For tiled FMM the median within-block ratio declined from 14.82% at 64 original patches to 6.36% at 4,096, 3.68% at 9,216 and 2.48% at 16,384. Predictor-forward runtime can rise in absolute terms while its fraction of the full update falls. Predictor backward was not timed independently, so the data cannot apportion the residual wall time to it.

**H4 · Local versus end-to-end benefit.** At every sampled grid tiling saved a larger fraction of local-branch time than whole-update time relative to mathematically corrected gathered FMM. At 16,384 patches the paired median savings were 61.61% locally and 0.43% per full update. Most of the large-grid time advantage over ViT also appears in gathered FMM. The results distinguish an efficient encoder architecture at large grids from the narrower engineering gain attributable to replacing local gathering.

**H5 · Dense backend.** The real profiled default and explicitly forced dense operators both used PyTorch's efficient SDPA family. Flash attention was ineligible under the registered FP32 masked settings. Unchanged dense predictor kernels also appeared inside the FMM model. Only block zero was profiled for each arm and shape. The other repetitions can have different padding. Identical observed backend families make the explicit control a replication check here; these runs cannot isolate the effect of switching dense backend. See the [per-stage dispatch records](phase2_results/backend-by-stage.csv).

## Bottlenecks and interpretation

At 9,216 patches the whole, full-grid encoder forward plus directional backward took a median 0.086 s tiled versus 1.612 s for standard ViT. On the compact student mask, backward took 0.033 s tiled versus 0.385 s standard. The complete update gap was narrower at 1.450 versus 1.806 s because both arms also run the target teacher, four dense predictor paths, optimizer and update checks. In the profiled matched block the tiled update issued 5,997 CUDA launch API calls, compared with 4,139 for standard ViT. Its summed kernel execution was shorter, about 1.389 versus 1.755 s. At the smallest grid, isolated attention forward issued 118 versus 11 launch API calls, with cumulative host launch durations of 0.943 versus 0.115 ms. Its complete update issued 5,425 versus 3,555 launches. These measurements show how the greater number of operations can hurt the tiled path on small inputs, while the much shorter backward computation favors it on large inputs. The measured device durations and host dispatch calls can overlap.

The speedup is conditional on image size, compact mask lengths, physical A100, deterministic FP32 and batch size. At effective batch two, standard ViT won the full-update comparison through 2,304 original patches and tiled FMM won every paired full update from 4,096 through 16,384. At 16,384 patches the paired median full-update savings against standard ViT were 21.98%, corresponding to about 1.28× throughput at the same batch. This synthetic result provides evidence about implementation behavior and leaves real-data accuracy and end-to-end data pipeline throughput open.


## Exploratory fits and mathematical questions

For each of 48 arm–stage combinations, the analysis compared five size models on median runtime, giving 240 fits. Of these, 222 produced finite positive predictions on every held-out grid. The other 18 remain in the tables with their failed validation status. It left out an entire grid size when scoring predictive error. For complete updates the intercept-plus-linear-plus-quadratic form had the smallest leave-one-grid-out log RMSE for tiled FMM (0.0669) and standard ViT (0.0616). Pure quadratic-plus-intercept models scored 0.1169 and 0.1232. Single power laws scored 1.1272 and 1.1389, and the unconstrained affine-linear fits predicted nonpositive times on at least one held-out grid. The empirical sublinear power exponents for these eight-point regressions are poor descriptions of the measured transition. None of the fitted exponents establishes asymptotic complexity. The residual figure shows individual stages and the tables retain the poorly fitting models. [Fits](phase2_results/scaling-models.csv) · [Residuals](phase2_results/residuals.svg)

### Crossover estimate against standard ViT

Let $G$ count original-grid patches and put $x=G/1024$. Subtract the standard ViT complete-update fit from the tiled FMM fit to get

$$
\Delta T(x)=0.04239225-0.000184585x-0.005002646x^2\quad\text{seconds}.
$$

The positive root is $x\approx2.893$, or **2,962 patches**. An 8-pixel patch side gives a square-equivalent image width of $8\sqrt{2962}\approx435$ pixels. This interpolates the eight observed A100 sizes at microbatch two. The directly observed bracket is still 2,304 to 4,096 patches, corresponding to 384–512 pixels. The fit includes the whole JEPA step and uses the original grid as its coordinate. It cannot supply an exact crossover for other masks, batch sizes or GPU backends. [Fit coefficients](phase2_results/scaling-models.csv) · [Measured brackets](phase2_results/crossover-brackets.csv)

The finite-rank global encoder and bounded local neighborhood explain why the encoder can use fewer operations on long sequences. The complete system also runs a dense predictor with shape-dependent padding and a backward pass. A model in terms of actual valid/padded context and target lengths may account for the within-grid variation more directly than original-grid size alone. At the largest grid the forward crossover varies with the mask, and the four-target backward contribution was not isolated. These are concrete open questions for a future scaling theory.

### Why the dense predictor gives quadratic work

Each of the four predictor calls concatenates all padded context slots and one padded target block, so $P_b=N_c+N_{t,b}$ for block $b$. With microbatch $B$, two layers, four heads and head width 32, the two forward dense contractions use
$$
W_{\rm pred}=2B\cdot2\cdot4\cdot32\sum_{b=1}^{4}P_b^2.
$$
The value mask removes invalid contributions without reducing the dense dimensions.

Write $G=s^2$ for a square patch grid with $s\ge10$. A normal target draws area fraction $a\in[0.15,0.20]$ and aspect ratio $r\in[0.75,1.5]$. Both unrounded sides $s\sqrt{a/r}$ and $s\sqrt{ar}$ exceed $0.3s$. Nearest-integer rounding removes at most $1/2$ per side, leaving at least $s/4$. Clipping to the grid preserves that bound. The per-block singleton retry fallback fails the production minimum of two target cells. If all whole-mask proposals fail, the wrapper chooses a square of side $\lfloor s\sqrt{0.15}\rfloor\ge s/4$. At $s\ge10$ this square and its complement meet the target and context minima. These dimension bounds use the source's scalar arithmetic model for supported finite grids.

Thus every valid target has at least $G/16$ cells. Padding preserves this lower bound, and neither padded context nor padded target can exceed $G$. Consequently $G/16\le P_b\le2G$ and $8BG^2\le W_{\rm pred}\le8192BG^2$. The whole update has at least this much work. Positive-density context is unnecessary for the argument. A clipped context rectangle can contain fewer cells than its nominal area before the target union is removed. [Sampler](../../recovered_source/fmm_jepa/data.ipynb) · [Production wrapper](../experiments/01_matched_training.ipynb) · [Predictor](../../recovered_source/fmm_jepa/models.ipynb)

At the 256-pixel training shape the $32\times32$ grid gives a stronger finite bound. Each rounded target side is at least ten. For a rectangle with fewer than 143 cells, the smaller side is ten with larger side at most 14, or eleven with larger side at most 12. The pre-rounding area would be at most $10.5\cdot14.5=152.25$, below the minimum proposed area $0.15\cdot1024=153.6$. The whole-mask fallback is $12\times12$. Adding the four guaranteed context slots gives at least **147 positions per predictor call**, before any extra batch padding. The product bounds do not assign a fraction of A100 runtime or imply a materialized square attention tensor.

The [reproduction guide and checksummed public receipts](phase2_results/README.md) include all input hashes, order, component runtimes, memory peaks, hardware identity, releases and analysis instructions. The separate [dataset compute plan](phase2_compute_budget.md) estimates ImageNet-100 and RESISC45 costs from archived real-data training throughput. A synthetic B2 scaling speedup does not justify substituting that throughput into those budgets.

The [independent raw-receipt audit](../verification/phase2_adversarial_review.md) reconstructed mask pairing, execution order, candidate contrasts and crossover directions.
