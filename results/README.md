# FMM-JEPA figure atlas

24 paired Food101 training seeds, 72 final readouts and 8,000 updates per model. Start with the [figure atlas PDF](fmm_jepa_figure_atlas.pdf).

To recalculate a figure's headline, start with the [reproduction guide](../docs/REPRODUCING.md). The [prediction table](tables/confirmation_predictions.csv.gz) contains each model's top-1 class for each test image. The [membership table](data/food101_membership.csv.gz) maps the study's image IDs and class numbers to the original Food-101 files.

Each numbered figure is one PDF page after the index. The paired interval uses seeds as the unit. Historical use of the fixed Food101 test membership is unverified.

The subsequent speed replay used the same Food101 training subset, 24 seeds, update budget and probe. Its table covers four implementations and identifies which kernel produced the tiled results. [Replay summary](tiled_food101_replay.json) · [Scores and timings by seed](tables/tiled_food101_replay.csv) · [Recount the tiled predictions](../notebooks/94_audit_and_export_tiled_food101.ipynb)

The December benchmark update includes held-out RESISC45 results, the synthetic A100 scaling sweep, and the first Caltech-256 development wave. The Caltech table contains the three aggregate endpoints for the first equal-update seed. [Benchmark update](../docs/BENCHMARKS.md) · [Caltech development endpoints](tables/caltech256_development_first_wave.csv)

**01 · FMM-JEPA clears the prespecified gain against wide ViT**   [SVG](figures/01_primary-effect.svg) · [PNG](figures/01_primary-effect.png)

Bars in the right panel show 95% paired t intervals across seeds. The primary interval lies above the 0.5-point target. The standard ViT comparison is supplementary.

**02 · The three encoders across every training seed**   [SVG](figures/02_seed-triplets.svg) · [PNG](figures/02_seed-triplets.png)

The segments show variation among architectures under one seed. The y-axis is zoomed to show the differences. Full-precision values are in confirmation_endpoints.csv.

**03 · When did FMM-JEPA beat both controls?**   [SVG](figures/03_paired-gains.svg) · [PNG](figures/03_paired-gains.png)

FMM-JEPA beat standard ViT on 23 of 24 seeds and wide ViT on 22 of 24. Positive values favor FMM-JEPA on both axes.

**04 · Linear separability and nearest-neighbor accuracy**   [SVG](figures/04_readout-sensitivity.svg) · [PNG](figures/04_readout-sensitivity.png)

Against wide ViT the mean gain was +2.49 pp with a fitted linear classifier and +0.73 pp with 20-NN. The latter is a secondary representation diagnostic.

**05 · Where the models agree and disagree**   [SVG](figures/05_matched-correctness.svg) · [PNG](figures/05_matched-correctness.png)

The average accuracy gain equals the FMM-JEPA-only correct share minus the control-only correct share.

**06 · Which images are classified correctly more often?**   [SVG](figures/06_image-consistency.svg) · [PNG](figures/06_image-consistency.png)

Above the dashed diagonal, FMM-JEPA classified the image correctly on more seeds. Empty cells are gray.

**07 · Accuracy gains across all 101 food classes**   [SVG](figures/07_all-class-gains.svg) · [PNG](figures/07_all-class-gains.png)

Blue marks gains and red marks declines. FMM-JEPA led wide ViT on 79 of 101 classes. Each class contains 50 fixed images evaluated across 24 seeds.

**08 · Which foods are most often mistaken for one another?**   [SVG](figures/08_frequent-confusions.svg) · [PNG](figures/08_frequent-confusions.png)

Read each row from true food to predicted food. Marks farther left indicate fewer errors of that type.

**09 · The cost of 8,000 training updates**   [SVG](figures/09_training_resources.svg) · [PNG](figures/09_training_resources.png)

Dots show individual runs. Diamonds and labels give the median. Throughput uses all 72 runs. Time and memory omit Standard ViT seed 13 because its earlier invocation history is incomplete.

**10 · How the training objective evolved**   [SVG](figures/10_training_dynamics.svg) · [PNG](figures/10_training_dynamics.png)

Each architecture learns its own EMA targets. These curves describe optimization. The frozen linear probe measures downstream accuracy.

**11 · Where training step time went**   [SVG](figures/11_training_step_components.svg) · [PNG](figures/11_training_step_components.png)

Bars give mean seconds across 24 seeds. Points show matched seeds and diamonds show means. Positive differences are slower for FMM-JEPA.

**12 · What did each accuracy gain cost in training time?**   [SVG](figures/12_time-and-accuracy.svg) · [PNG](figures/12_time-and-accuracy.png)

Each mean uses seeds with complete timing for both architectures. This equal-update comparison leaves the accuracy achievable at equal training time open.

**13 · The development pilot**   [SVG](figures/13_pilot-seed-accuracy.svg) · [PNG](figures/13_pilot-seed-accuracy.png)

Frozen probes on 2,020 images (development). These pilot seeds informed the confirmation sample size and are excluded from the 24-seed estimates.

**14 · The earlier 30-minute Food101 comparison**   [SVG](figures/14_historical-equal-time.svg) · [PNG](figures/14_historical-equal-time.png)

The paired 95% interval crosses the 0.5-point target. Values are recorded aggregates from the earlier conversation. Complete per-seed artifacts await revalidation.
