# Research log

## 3 December 2026 — baseline audit and theory setup

Inspected public commit `92df0c8f761aca4d3a6fc9e1879857f4837f33ba` before authoring research infrastructure. It already contains the trained weights, full original Food101 seed triplets, numerical regression fixtures, a matched training-step validator and an earlier-revision tiled replay. It contains no Lean project or cross-dataset training results. The architecture manifest hashes the exact loader, operator sources, configuration, numerical test receipt and weight manifest against the Git objects.

The encoder rebuilds topology once per forward. The student and teacher build it independently. The public training model calls the predictor once per target block; each call concatenates context with that block and invokes dense SDPA. The validation path also checks `unique` positions, disjoint context/target indices and synchronously materialises diagnostics. These operations are part of end-to-end timing. The dot-product count for an attention head does not pay for them.

The dataset mirrors advertise 126,689 train and 5,000 validation examples for ImageNet-100 and splits of 18,900 / 6,300 / 6,300 for RESISC45. Pixel data, leakage audits and new accuracy outcomes have separate provenance. No gain on either dataset follows from the Food101 result. [Sources and access](literature/SOURCES.md)

## Formal baseline accepted

The Lean 4.28.0/Mathlib build passed on CPU. The independent audit registered 50 reviewed mathematical statements, inspected all 225 project declarations and found only the permitted standard axioms. Mutation tests detected a weakened auxiliary bound even when the theorem statement text and proof were unchanged. The source-linked verification report records the compiler, Mathlib commit and all checked file digests. The same build remains accessible through the command line when the Lean MCP is unavailable. [Formal verification](reports/formal_verification.json) · [Adversarial review](verification/adversarial_review.md)

Five FP64 CPU fixtures on the authorised VM compared eight analytic gradients with the actual public operator. The largest absolute gradient difference was 5.56e−16; the largest directional finite-difference error was 3.12e−10. In a separate fixture with ten isolated patches and three learned features, the full mixture had rank ten; singular values four and five of the separated five-by-five block were below 6e−18. [Numerical verification](reports/numerical_reference.json)

The approved Phase 2 budget is 14,400 active A100-seconds on one physical GPU from 1–3. The first stage is capped at 3,600 seconds. The higher-resolution extension has a separate 10,800-second cap and requires review of the actual screening results. The same notebook passed CPU smoke and idempotent restart tests. These allocations apply to the synthetic study only. [Compute plan](reports/phase2_compute_budget.md)

## Precision stress and CI status

A rank-64 global feature fixture at head width 64 and scale 3.9 gives a positive real affinity of 4.965e−29. Quantising probabilities to FP16 destroyed the overlap on this input, even with subsequent FP64 dot-product arithmetic. FP32 and BF16 retained it on this fixture. Across two synthetic image grids, the largest observed FP32-versus-FP64 relative error in twenty layer/output comparisons with the actual checkpoint was 4.21e−7. [Reproducible notebook](analysis/precision_limits.ipynb) · [Receipt](reports/precision_limits.json)

GitHub accepted the draft research PR. Its three CPU workflows were queued but did not start because of the repository owner's existing Actions billing lock. The independent Lean run and target-VM CPU notebook receipts record the checks that executed. The synthetic GPU study uses the authorised VM directly. [Pull request and check status](https://github.com/BoredDuffa/fmm-jepa/pull/1)

## Dataset preparation without scoring

All 31,500 RESISC45 images were inspected on the study VM. Eight exact duplicate groups and two additional perceptual candidate pairs were found. The predetermined quarantine retained 18,892 training, 6,299 development and 6,300 test examples. No GPS tags were present to verify geographic separation. The test input export contains sample IDs only. For ImageNet-100, the immutable Parquet row locations and all 100 ordered synsets were independently checked; pixel access and duplicate screening remain pending. [Audit report and shareable memberships](analysis/dataset_audit/README.md)

## Corrected public A100 validation

Notebook 07 executed the corrected FP32 public model at 256 pixels with 16 examples per microbatch and eight accumulation passes per optimiser update. It recorded 64 real tiled local calls versus zero on the corrected gathered control, identical first-update loss and maximum absolute gradient difference 4.66e−10. Reloading the first checkpoint reproduced the second update exactly, including optimiser, RNG, input position and model. All six timed pairs favoured tiling. The median full update took 1.609 versus 1.698 seconds, with a median paired ratio of 1.055×. Data were device-resident and weights started from the public Food101 EMA release. This is training-path acceptance; each representation-accuracy result remains attached to its own trained revision. The synthetic scaling hypotheses and driver were published at commit `f6b5864` before the first A100 scaling measurement. [Public acceptance receipt](../results/public_tiled_training_validation.json) · [Preregistered predictions](hypotheses/phase2_scaling.md)

## Frozen dense-head rank diagnostic

Eight hash-selected Food101 training images and two released first-seed ViT checkpoints provided 384 directed long-range blocks. The optimal unconstrained relative Frobenius error at rank 64 had median 0.084% and maximum 3.31% for standard ViT; for wide ViT the median was 0.160% and the maximum was 7.47%. These are lower bounds on the error of a single FMM head if it is required to reproduce those dense attention blocks. The accuracy objective does not impose that requirement. [Notebook](analysis/food101_far_spectra.ipynb) · [Block spectra and image identities](reports/food101_far_spectra.json)

The extended Lean audit now covers 63 independently reviewed claims and 285 project declarations, preserving the original 50 registry entries. New results show when mask translation preserves local adjacency, how a mask can permanently disconnect local paths, and how the sum of single-head global ranks bounds the nonlocal correction of a product of fixed scalar mixing matrices. [Verification receipt](reports/formal_verification.json) · [Theorem statement registry](registry/theorems.json)

The accounting appendix adds three reviewed statements to make 66 total. Lean recovers the three online trainable counts and their shared 446,400-parameter predictor from the component formulas. An equal-time endpoint can fall short of its cap by less than the next crossing update plus any intervening charged retries, conditional on complete measured charges and a durable checkpoint. The runner explicitly flags an interrupted charge/checkpoint gap as ineligible. [Accounting proofs](formal/FMMJEPA/StudyAccounting.lean) · [Validated runner](experiments/README.md)

The historical tiled Food101 replay finished all 24 registered seeds on 3 December. The updated export contains 96 unique scored model/seed records after accounting for the shared controls. Compared with original gathered FMM, the historical tiled implementation reduced mean per-seed median step time from 2.813 to 2.451 seconds, a 12.87% reduction, and saved 48.36 charged GPU-minutes per seed. The two tiled/original linear-probe accuracies rounded to 18.98%; there were 14 changed top-1 predictions across 121,200 paired image/seed decisions and one additional correct prediction. The 24-seed advantage over standard and wide ViT was 2.335 and 2.489 percentage points respectively. These accuracy measures belong to kernel `d6f57afe`; the corrected release used for the scaling study has a separate validation receipt. [24-seed export](../results/tiled_food101_replay.json)

## Preliminary scaling study completed

Six implementations, eight image sizes and one production-shaped check yielded 162 completed blocks on one A100, with 2,187 measured stages and 432 separate profiler replays. The screen charged 740.115 seconds and the extension 1,649.370 seconds. At effective batch two, all three full updates at 512, 768 and 1,024 pixels favoured corrected tiled FMM over both ViTs. At 256 pixels and effective batch 128, it took 1.623 seconds versus 1.426 for standard ViT and 1.389 for wide ViT. Three paired synthetic fixtures per setting limit uncertainty claims. The 33 large dense blocks that exceeded the numerical oracle's registered size limit remain unverified by that oracle. GPU 1 was released after the last block. [Study and plots](reports/phase2_scaling_findings.md) · [Independent reconstruction](verification/phase2_adversarial_review.md)

## Rank scaling and confirmation seed planning

Six additional Lean results transfer a feature-rank growth bound to the exact one-head forward contraction count. They cover bounded, logarithmic, square-root, fractional-power and linear rank with fixed head width and local neighbourhood size. They leave the rank needed to maintain image accuracy open. The kernel audit covers 72 reviewed statements and all 303 declarations. [Lean proofs](formal/FMMJEPA/RankRegimes.lean) · [Mathematical manuscript](reports/manuscript.pdf)

The registered sample-size calculation uses development-only FMM-minus-wide count differences under both training budgets. In a five-seed synthetic fixture, independent R and SciPy calculations selected 31 fresh pairs. A cap of 30 failed the precision target and a cap of 24 also failed the marginal power target for equal time. These fixture counts verify the decision procedure. Each transfer dataset still requires its own scientific pilot to select a sample size. [Protocol](protocols/confirmation_design.md) · [CPU arithmetic receipt](reports/paired_planning_validation.json)

The authorized VM completed the train/probe/score CPU fixture for six RESISC45 endpoints. Thirty-four synthetic checks covered both dataset registrations, separate approval per paid stage, one immutable confirmation per pilot, exact registration resume and rejection of changed scoring receipts. The paired confirmation analysis passed a separate 18-endpoint fixture. It produces both primary intervals, descriptive standard-ViT comparisons and leave-one-pair-out sensitivity from the locked aggregate scores. Actual transfer pilots and confirmation scores remain pending. [Workflow and receipt](experiments/README.md) · [Analysis fixture](reports/paired_confirmation_fixture.json)

## Interim synthesis

The Phase 6 evidence index links 96 historical Food101 endpoints, 5,760 blockwise training records, 162 synthetic timing blocks, 2,187 measured stages and the 72 registered statements to their original artifacts. The interim report reconciles the accuracy and timing findings and documents the differences in model revision, workload and evidence strength. Both transfer studies remain unscored. [Evidence index](reports/unified_evidence.json) · [Interim report](reports/interim_synthesis.md)

## RESISC45 held-out comparison launched

The owner moved RESISC45 first and approved a direct fixed-size comparison with standard and wide ViT. Three matched seeds run both 8,000 successful updates and a separate six-hour active-time condition. All fit and probe training uses the audited 18,892-image training view. The 6,300 test labels are sealed until the 18 blind endpoint receipts lock. The 48-hour envelope includes at most 144 A100-hours on GPUs 1–3.

The production-shape A100 preflight verified exact resumed state for all three models and measured the per-step timed checkpoint overhead. It projected approximately 39.5 elapsed hours for training, probes and scoring. This is a feasibility estimate at launch, not an observed campaign duration. [Registration scope](protocols/resisc45_first.md) · [A100 preflight](reports/resisc45_fixed_preflight.json)

## Dense predictor floor during the RESISC45 benchmark

The actual mask sampler gives a lower bound through target size even when target overlap and context clipping leave few visible context tokens. On supported square patch grids of side at least ten, each padded target contains at least one sixteenth of the original grid. At the 32×32 production grid, the stronger finite bound is 143 target cells plus at least four context cells. The four dense predictor calls therefore have at least 147 positions each at that shape.

The fixed predictor architecture contributes quadratic logical forward contractions in the grid count. This gives a lower bound for the full training update. Arithmetic and measured runtime remain separately observable. [Derivation and source geometry](reports/phase2_scaling_findings.md#why-the-dense-predictor-gives-quadratic-work) · [Lean model](formal/FMMJEPA/PredictorSequenceCost.lean)

Lean verified six new predictor-count statements and audited 311 declarations in a 78-statement registry. All 72 existing statements remained byte-identical. [Formal audit](reports/formal_verification.json)
