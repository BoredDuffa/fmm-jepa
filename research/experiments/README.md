# Cross-dataset JEPA experiments

These three notebooks serve ImageNet-100 and RESISC45. Their default path uses CPU, five RESISC45 classes, 25 retained training images, ten retained development images and 32×32 inputs. It compares all three full architectures, including the predictor and EMA teacher. This fixture validates implementation and continuation. Cross-dataset accuracy estimates require separately allocated, registered studies.

| Notebook | Inputs and output |
|---|---|
| [Matched training](01_matched_training.ipynb) | Reads the retained training IDs and SHA-256-verified Parquet image column. Saves the predetermined equal-update or equal-active-time endpoint, synchronized training charges, sample/crop/mask traces and rolling model/optimizer/EMA/RNG/sampler checkpoints. |
| [Frozen probe](02_frozen_probe.ipynb) | Reads a final eligible EMA checkpoint, fit IDs and either dev rows or label-free test input IDs. Fits the original Food101 FP64 convex solver and issues top-five linear predictions and the secondary raw-cosine majority 20-NN label for every query ID. |
| [Locked family scoring](03_score_locked_family.ipynb) | Recounts development predictions in acceptance mode. In confirmation, locks every preregistered seed × three encoders × two budgets before permitting one key reveal. Outputs per-class counts and per-seed accuracy. |

## Run the engineering acceptance

Use the supplied research instance with the frozen checkout, the custody notebook's approved local RESISC45 Parquet and its `full/shareable` receipts, PyTorch, PyArrow, Pillow, NumPy, filelock and Jupyter. Open the notebooks in the order above and click Run All. For a terminal run from the project directory, select the research environment's kernel.

```console
CUDA_VISIBLE_DEVICES='' \
jupyter execute --kernel_name=fmm-jepa-a100 --timeout=900 \
  research/experiments/01_matched_training.ipynb \
  research/experiments/02_frozen_probe.ipynb \
  research/experiments/03_score_locked_family.ipynb
```

`FMM_MATCHED_ROOT` selects the persistent project-data directory. `FMM_MATCHED_VIEWS` can override the default `artifacts/dataset-integrity-v1/full/shareable` location with an independently verified export. Archived preprocessing and the source of the mask sampler are identified in the training notebook. Pilot and confirmation datasets retain the frozen 256-pixel, patch-8 model. Acceptance fixes two updates or three active CPU seconds and uses real training and development views. The observed CPU update counts under the three-second allowance are machine- and load-dependent. The acceptance run ID includes the training and probe source hashes, so changed engineering fixtures have separate checkpoints.

## Register a later study

The Phase 3 and 4 compute allocations and final registrations are pending. The [protocol fields](registration_fields.json) document the exact runner inputs; `null` values require actual registrations. A future study supplies the signed-off JSON as `FMM_MATCHED_PROTOCOL`, pins its bytes using `FMM_MATCHED_PROTOCOL_SHA256`, and passes `FMM_MATCHED_SEED`, `FMM_MATCHED_ARM` and `FMM_MATCHED_DESIGN` for one job. Each stage has a separate registered run ID. Accepted arms are `kernel`, `vit` and `vit_wide`; designs are `updates` and `time`. Expose the single reserved A100 as `cuda:0`. Complete, approved ImageNet-100 image files additionally require `FMM_APPROVED_IMAGENET_PARQUET`. Metadata-only sparse projections cannot pass the image-shard checksum. [Study design](../protocols/confirmation_design.md)

Each paid stage needs its own operator-supplied authorization record. Set `FMM_MATCHED_AUTHORIZATION_FILE` to the approved JSON and put its exact byte SHA-256 and unique authorization ID in the protocol’s `compute_authorization` object. The receipt fields are `schema: matched-jepa/compute-authorization-v1`, `authorization_id`, `dataset`, `stage`, `run_id` and `approved_active_gpu_seconds_per_arm`. Keep the file and digest for exact resumes. A registration or sample-size result alone does not grant compute. This check binds the supplied authorization to a job; the operator controls receipt issuance and actual allocation.

Before starting the pilot, register at least three distinct development seeds, an empty confirmation seed list and the SHA-256 of the [sample-size notebook](../analysis/paired_power.ipynb) in `power_notebook_sha256`. Complete `sample_size_rule` with the family alpha, marginal power, maximum interval half-width in percentage points, null margin, alternative gain, upper-SD confidence level, positive SD floor in percentage points and maximum affordable pair count. The first run binds the exact registration bytes and the training, probing, scoring and power notebook digests to the development run ID.

After all three arms and both budget designs have completed for every pilot seed, run Notebook 03 with the same development registration. It verifies the ordered development membership, predictions and eligible checkpoints, recounts the integer top-1 scores, and applies the registered power and precision rules to both FMM-minus-wide contrasts. Read `artifacts/cross-dataset/<development_run_id>/development-family/decision.json` for paired counts, the per-design variance calculations, the selected common pair count and the evidence hashes. The standard ViT development scores are preserved with the family.

For a feasible decision, copy the three printed links (`development_run_id`, `development_protocol_sha256`, `development_decision_sha256`) into a separately authorized confirmation registration. Keep the same pilot seeds and scientific settings, choose exactly the selected number of fresh disjoint confirmation seeds, and use a distinct run ID. The runner rechecks the linked development evidence and decision before opening images for training. The first accepted confirmation pins its exact protocol hash to that pilot decision under a lock. An exact resume uses the same approval, seed family and run ID. A second family cannot reuse the decision. An underpowered-at-cap decision records the shortfall and provides no confirmation count.

The full job verifies the first two updates across uninterrupted and restored training before the long run. Updates use the archived warmup/cosine LR and EMA schedules. The equal-time schedule uses fraction of charged active time, with the same registered nominal-step look-ahead for all three models. Both clocks cover input preparation, the synchronized student/predictor/teacher update and its recorded diagnostics. Checkpoints, initial dispatcher inspection, development acceptance and frozen-probe fitting have separate costs. Count preflight, shared data preparation, recovery, probe and reservation costs when estimating billed expenditure. The trial's worker wall seconds include checkpoint I/O; active training seconds do not. The time design persists every accepted boundary to select the immediately preceding checkpoint if the next update crosses the allowance. It records both the unused endpoint slack and the actual crossing-attempt charge. The training code reports an unobservable hard-stop tail explicitly and excludes such equal-time outcomes from scoring.

The attempt ledger commits each synchronized update's charge before the model checkpoint is published. Each timed checkpoint records the corresponding attempt ID. On resume, the runner compares the number, step range and last ID of completed charges with the restored model. An interruption between the two commits produces a durable `budget_ineligible` receipt and stops further training on that arm. An interruption after both commits resumes at the saved boundary. The CPU acceptance injects both interruptions, verifies the observed outcomes and reopens the receipts to check that charges and checkpoints stay fixed.

## Fixed RESISC45 held-out comparison

The approved [RESISC45 study](../protocols/resisc45_first.md) uses three fixed matched seeds with both budgets. The dedicated authorization and registration both set `fixed_confirmation: true`, with no pilot seeds or pilot decision. The trainer binds the exact registration to the sealed test-key identity. The other registered studies use the pilot-selected workflow above.

The [RESISC45 launcher](04_run_resisc45_fixed.ipynb) reads the persistent launch receipt through `FMM_RESISC_LAUNCH`. Run with `FMM_RESISC_MODE=preflight`, inspect `preflight.json` beside the receipt, then run with `FMM_RESISC_MODE=run` after a pass. Use the same receipt and deadline when resuming. The launcher rotates all three arms across the assigned GPUs, locks all 18 blind prediction endpoints, scores the single held-out family and runs the paired analysis. The status receipt and per-worker logs are beside the launch record.

## Reservation and billing limits

`time_seconds` fixes the scientific active-time allowance. `approved_active_gpu_seconds_per_arm` is checked before each training attempt, so the final attempt can cross it. Preflight trains separate short trials, and loading, checkpoint writes, feature extraction, CPU probe fitting, idle intervals and recovery may all occupy a rented VM. Worker wall-time receipts describe individual jobs. Rental exposure starts and ends at the provider's recorded allocation boundaries.

For a hard allocation limit, reserve capacity with a facility-enforced walltime or a provider-enforced release deadline, then record the allocation ID, allocated GPU count, charge rate, start and release deadlines in the stage registration. Count the entire reservation, including all preflights and probes that retain the allocation. If a VM bills all four GPUs while one worker can see one GPU, four GPU-hours accrue per VM hour. A pool of `H` allocated GPU-hours on a continuously billed `G`-GPU host permits at most `H / G` wall hours across the whole reservation, with room for termination and billing granularity. For a currency cap include VM, storage and other billable resources at their approved rates.

On a shared VM, a tenant job deadline releases only that tenant's work. Enforcing a limit on the whole rental requires an allocation boundary controlled by the provider or facility and authority over that allocation. The independent job must never stop another user's VM. Verify expiry and the billing boundary before running a study under a hard cap. No scheduler or cloud allocation is provisioned by these notebooks.

## Recovery and visibility

The per-arm `manifest.json` under `checkpoints/cross-dataset/<run-id>/<design>/<seed>/<arm>/` identifies the latest and best saved files. To resume, rerun with the original protocol and environment. The loader rechecks the checksum, sample cursor and epoch, schedule, optimizer and RNG states, teacher mode and deterministic teacher output. Full precision uses no scaler. The probe caches fixed image-ID feature shards, the solver's rolling checkpoints and prediction parts. The shared `artifacts/cross-dataset/<run-id>/` tree contains predictions and score receipts. Image caches, embeddings, resumable weights and the test-label key stay in private storage. The optional key reveal is a separate `03` invocation with the observed `FMM_MATCHED_REVEAL_SHA256` of the complete family lock. Tuning and blind prediction generation never need that key.
