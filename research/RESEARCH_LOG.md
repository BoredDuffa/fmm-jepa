# Research log

## 3 December 2026 — baseline audit and theory setup

Inspected public commit `92df0c8f761aca4d3a6fc9e1879857f4837f33ba` before authoring research infrastructure. It already contains the trained weights, full original Food101 seed triplets, numerical regression fixtures, a matched training-step validator and an earlier-revision tiled replay. It contains no Lean project or cross-dataset training results. The architecture manifest hashes the exact loader, operator sources, configuration, numerical test receipt and weight manifest against the Git objects.

The encoder rebuilds topology once per forward. The student and teacher build it independently. The public training model calls the predictor once per target block; each call concatenates context with that block and invokes dense SDPA. The validation path also checks `unique` positions, disjoint context/target indices and synchronously materialises diagnostics. These operations are part of end-to-end timing. The dot-product count for an attention head does not pay for them.

The dataset mirrors advertise 126,689 train and 5,000 validation examples for ImageNet-100 and splits of 18,900 / 6,300 / 6,300 for RESISC45. Pixel data, leakage audits and new accuracy outcomes have separate provenance. No gain on either dataset follows from the Food101 result. [Sources and access](literature/SOURCES.md)

## Formal baseline accepted

The Lean 4.28.0/Mathlib build passed on CPU. The independent audit registered 50 reviewed mathematical statements, inspected all 225 project declarations and found only the permitted standard axioms. Mutation tests detected a weakened auxiliary bound even when the theorem statement text and proof were unchanged. The source-linked verification report records the compiler, Mathlib commit and all checked file digests. The same build remains accessible through the command line when the Lean MCP is unavailable. [Formal verification](reports/formal_verification.json) · [Adversarial review](verification/adversarial_review.md)

Five FP64 CPU fixtures on the authorised VM compared eight analytic gradients with the actual public operator. The largest absolute gradient difference was 5.56e−16; the largest directional finite-difference error was 3.12e−10. In a separate fixture with ten isolated patches and three learned features, the full mixture had rank ten; singular values four and five of the separated five-by-five block were below 6e−18. [Numerical verification](reports/numerical_reference.json)

The approved Phase 2 budget is 14,400 active A100-seconds on one physical GPU from 1–3. The first stage is capped at 3,600 seconds. The higher-resolution extension has a separate 10,800-second cap and requires review of the actual screening results. The same notebook passed CPU smoke and idempotent restart tests. These allocations apply to the synthetic study only. [Compute plan](reports/phase2_compute_budget.md)
