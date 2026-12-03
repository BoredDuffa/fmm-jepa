# A100 scaling evidence

The measured models use the frozen public encoder and complete JEPA at commit `92df0c8f761aca4d3a6fc9e1879857f4837f33ba`. The timing driver and five hypotheses were public at `f6b5864` before the first GPU block. The independent [Phase 1 receipt](../../../results/public_tiled_training_validation.json) records the real-weight training and resume checks that cleared the corrected reference. The synthetic timing study uses standard seeded model initialization (seed 2026111801), randomly generated device-resident images and the published mask sampler. Every arm receives the same inputs and masks within a block.

## Read the data

| File | Contents |
|---|---|
| `overview.svg`, `overview.pdf` | Complete-update timing, isolated global–local versus fastest observed dense attention, and the isolated versus whole-update benefit of tiling. Shading spans the three observed blocks. |
| `runtime.svg`, `allocated.svg`, `reserved.svg` | Eight timing and memory panels at fixed batch. The three blocks vary the synthetic fixture and arm order. |
| `residuals.svg`, `scaling-models.csv`, `residuals.csv` | Candidate regressions, held-out-grid diagnostics and residuals. Model coefficients in token coordinates are scaled relative to 1,024 original-grid patches. |
| `matched-update-timings.csv`, `execution-order.csv` | Every matched update in seconds, within-block differences, real execution order and charged attempt duration. |
| `observations.csv`, `summary.csv`, `blocks.csv` | Raw component metrics and geometry, observed min/median/max summaries, numerical checks, failures and unsupported configurations. |
| `backend-by-stage.csv` | Profiler events from block zero for each arm and shape. A dense predictor event in an FMM update belongs to that predictor. Isolated attention events identify the encoder operator's backend. |
| `prediction-blocks.csv`, `prediction-summary.csv`, `prediction-H2-crossover-brackets.csv` | Paired measurements for the five registered predictions and directly observed sign-change brackets against both the faster standard-width policy and the fastest of all three dense tags. Wide ViT has the same isolated Q/K/V geometry as standard ViT. |
| `paired-differences.csv`, `crossover-brackets.csv` | Tiled minus each individual control in seconds and observed adjacent brackets. Interpolation is descriptive. |
| `coverage.json`, `environment.json`, `gpu_budget.json` | Completed and attempted scope, software and GPU identity, preprocessing gate and charged time including failures. |
| `screen-review.json`, `screen-report.md` | Screening evidence and the decision made before starting the extension. |
| `publication-provenance.json` | SHA-256 mappings for every immutable original and public derivative, including both checkpoint manifests, the original private archive and the public allocation pseudonym. |
| `reproduction.json` | SHA-256 digests of the analysis and measurement notebooks, the original receipt archive, and individual outputs. |
| `raw-receipts.tar.gz` | Public derivative of each worker JSON, manifests, resume check, hardware metadata, budget ledger, extension review and original-to-public digest mapping. |

## Regenerate the tables and figures

On the project instance, create an output directory, unpack `raw-receipts.tar.gz` into it, and set `FMM_P2_OUT` to its absolute path. From the repository root, run the [analysis notebook](../../analysis/phase2_scaling_analysis.ipynb) top-to-bottom with `FMM_P2_ANALYSIS=gpu` and `CUDA_VISIBLE_DEVICES=""`. The selector reads GPU receipts and all analysis runs on CPU. The notebook verifies each worker JSON against the stage manifest, then writes to `$FMM_P2_OUT/analysis/gpu`. The combined checksummed inputs support regeneration after the paid allocation has ended. Rendered SVG/PDF metadata can vary by Matplotlib version or timestamp. The [measurement notebook](../../exploratory/phase2_scaling.ipynb) documents the timing scope, exact GPU stages, warmup, precision and resume policy.

The complete update includes the student and its gradients, four predictor calls, full-image EMA teacher forward, optimizer, checks and EMA update. Only this stage at microbatch 16 and eight accumulation steps represents an effective batch of 128. Data loading, augmentation, storage, probing and checkpoint I/O are outside the timed span. Wall time and GPU event span cover synchronized elapsed time. Kernel sums and host launch API sums come from separate profiling replays and can overlap. Absolute allocated and reserved peaks include starting allocations. Subtract the starting allocation for the incremental local-operator comparison.


## Integrity and hardware privacy

The private original archive has SHA-256 `afae500feb50b6b168375c5c3ada1fe414d461df528006afdef8c1f1ede0c7c0`. The public archive has SHA-256 `60d59c8dae55e6ff6c5d3db468085104e866906804fa3991d9eb9d5bf9e47cb0`. Both original stage manifests, all original worker digests and their public counterparts are listed in [publication-provenance.json](publication-provenance.json). Original private hashes refer to the unchanged on-instance records.

The [publication notebook](../../analysis/publish_phase2_receipts.ipynb) replaces the single physical GPU identifier in each of 162 blocks and both bookkeeping files with the same stable SHA-256 pseudonym, and rebuilds the linked checksums. Reversing this single string substitution recovered the entire original byte stream for every scientific block. After a fresh extraction of the public archive, the CPU analysis reproduced all 11 identifier-free CSVs byte-for-byte, all 2,349 rows in the two receipt-annotated CSVs aside from their identifiers, and all five rendered plots pixel-for-pixel. The original screen-review output hashes still describe the private evidence inspected before spending on the extension.
