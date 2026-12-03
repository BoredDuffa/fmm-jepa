# FMM-JEPA research programme

The frozen model is the public FP32 global–local encoder and its dense JEPA predictor. The baseline commit, notebook hashes, study configuration and kernel revisions are recorded in [the architecture manifest](registry/architecture.json). The original 24-triplet Food101 study measured the gathered encoder. The tiled Food101 training replay and the corrected public implementation have different kernel hashes. A seed readout or timing measurement belongs to the revision that produced it.

| Order | Scientific question | Gate and evidence |
|---|---|---|
| Infrastructure | Can another researcher rebuild and inspect each proof? | Pinned Lean and Mathlib, kernel build, transitive axiom audit, immutable statement checks, numerical checks and independent statement review. |
| Phase 2 | At which token counts do the operator, encoder and full update change computational regime? | Controlled measurements across all registered arms, real backend identification, uncertainties, OOM records, model residuals and bottleneck report. |
| Phase 3 | Does the representation advantage generalise to ImageNet-100? | Development-only pilot, prospectively sealed sample size, both equal-update and equal-time matched arms and audited final predictions. |
| Phase 4 | Does the advantage transfer to remote sensing? | Same two comparisons with fixed RESISC45 memberships and a spatial leakage audit. |
| Phase 5, concurrent | What follows from finite-grid attention algebra, and under which cost and precision assumptions? | Registered statements, compiled proofs where designated, counterexamples, independent reviews and source mapping. |
| Phase 6 | Which conclusions survive across methods, datasets and budget regimes? | Audit every conclusion against its evidence; preserve failed runs, estimates and unresolved questions. |

## Roles and review

The mathematical researcher writes informal derivations and boundary cases. The formaliser builds the Lean declarations. A second reviewer tries to disprove each claim and checks quantifiers, masks, boundary cases and links to the intended statement. Implementation verification separately compares PyTorch/Triton with numerical oracles. Experimental work controls randomisation, provenance, resource charges and registration. Synthesis ties results to specific data, revisions and mathematical assumptions. Record the author and reviewer separately before accepting a mathematical result. CPU verification is sufficient to check an exact theorem; a real GPU receipt is needed for measured accelerator claims.

## Reproduction and status

Reuse [the original mathematical description](../docs/ATTENTION.md), [the Food101 protocol](../docs/STUDY.md), [CPU and GPU operator tests](../notebooks/05_tiled_local_attention.ipynb), [matched full-update checks](../notebooks/07_validate_tiled_training.ipynb) and [the prediction and timing audit](../notebooks/94_audit_and_export_tiled_food101.ipynb). The [research log](RESEARCH_LOG.md) records new evidence. Draft plans do not count as data, and an empirical scaling exponent does not certify asymptotic complexity.

The formal audit verified 72 reviewed statements and inspected 303 project declarations. [Theorem records](registry/theorems.json) · [Proof and numerical traceability](verification/traceability.md) · [Mathematical manuscript](reports/manuscript.pdf) · [Phase 2 compute budget](reports/phase2_compute_budget.md)

[Dataset access, splits and duplicate handling](protocols/dataset_provenance.md) · [Materialised public membership audit](analysis/dataset_audit/README.md) · [Original and historical tiled Food101 contrasts](reports/food101_contrasts.csv)

[Validated three-arm training and blinded probe notebooks](experiments/README.md) · [Registered pilot decision](protocols/confirmation_design.md#registered-development-to-confirmation-decision) · [Paired-seed power scenarios](reports/paired_power.csv) · [Corrected end-to-end A100 acceptance](../results/public_tiled_training_validation.json)

## Status after the A100 scaling experiment

The 162-block preliminary study completed on GPU 1. At microbatch two, the full-update ordering changed between 384 and 512 pixels on the sampled grids. At 256 pixels with 16 examples and eight accumulation passes, both ViT controls were faster. The two work regimes answer different deployment questions. The 24-seed Food101 experiment and its historical tiled replay supply the frozen-probe comparisons on the existing benchmark. [Scaling findings and tables](reports/phase2_scaling_findings.md) · [Independent audit](verification/phase2_adversarial_review.md) · [All historical Food101 arms](reports/food101_runs.csv)

ImageNet-100 has verified class identities and provisional split memberships. Pixel access was deferred by the project owner. Consequently its leakage audit, development pilot, sample-size registration and confirmation remain pending. The RESISC45 split audit and three-arm CPU runner acceptance are complete. Its powered representation experiment follows ImageNet-100 in the agreed sequence. Neither transfer experiment has a GPU allocation or a held-out score. Phase 6 synthesis awaits these comparisons.

## Phase 6 evidence

The [interim report](reports/interim_synthesis.md) reconciles Food101 accuracy, synthetic timing, formal results and numerical validation. The [evidence index](reports/unified_evidence.json) points to the records with source checksums and observational units. The [transfer synthesis notebook](analysis/transfer_synthesis.ipynb) will process registered confirmations as they become available. The final cross-dataset conclusions await both studies.
