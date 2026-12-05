# RESISC45 as the first transfer benchmark

The project owner moved NWPU-RESISC45 ahead of the deferred ImageNet-100 benchmark on 3 December 2026. Select a replacement natural-image dataset after the RESISC45 study. Keep the preliminary ImageNet-100 metadata and original cross-dataset planning records for provenance.

## Fixed image splits

| Role | Images | Label access |
|---|---:|---|
| Train | 18,892 | Training view and frozen-probe fitting |
| Development | 6,299 | Reserved |
| Test | 6,300 | Held out for one registered final score |

All 45 classes are represented. The existing pixel audit quarantined nine source rows. Geographic separation is unverified because geographic metadata was unavailable. The test-input index contains only opaque sample identifiers and the answer key is protected separately. Use the existing checksums and pinned 256-pixel dataset. [Pixel and membership audit](../analysis/dataset_audit/report.json) · [Data provenance](dataset_provenance.md)

## Approved full train-and-test run

Train faster FMM-JEPA, standard ViT-JEPA and wide ViT-JEPA on the same fit split. The approved fixed-size comparison uses three fresh matched seeds under each of two training budgets. The equal-update arms use 8,000 successful updates. The independent equal-time arms each receive six hours of synchronized active training. Each update uses 128 image exposures (16 images across eight accumulation passes) at the frozen 256-pixel, patch-8 configuration. Fit frozen linear probes using training embeddings and evaluate the final fixed endpoints on the sealed test split. Reserve the development labels. The seed IDs are 2026120301, 2026120302 and 2026120303. The practical margin against wide ViT is +0.5 percentage points, with two-sided 97.5% paired intervals for each primary training-budget contrast. Standard ViT is descriptive. Three seed triplets describe an initial held-out comparison with wide uncertainty.

There are 18 arm runs including the two designs. The historical charged Food101 rates project about 109 active A100-hours before RESISC45-specific input, restart and probe overhead. The approved ceiling is 144 A100-hours and 48 hours elapsed on GPUs 1–3 of the existing VM. The launcher measures production-shape checkpoint overhead and verifies continuation before starting full training. The independent fixed-size registration binds this one family to the sealed test key. The 48-hour envelope includes preflight, checkpoints, frozen probes and scoring. [Runtime inputs](../reports/phase2_compute_budget.md) · [Transfer workflows](../experiments/README.md)

## Computational readout

Once the run has scored the complete locked family, run the [computational comparison notebook](../analysis/resisc45_computational_comparison.ipynb) on the same VM with the final metrics and protocol digests. It joins those scores to matching checkpoints, training traces and probe receipts. The output reports successful-update latency, throughput, observed attempt charges, worker wall time and allocated memory. It also hashes each input and preserves unknown durations. Provider billing requires a separate billing receipt.
