# Project Working Agreement

## Notebook-only implementation

- Put all project code in Jupyter notebooks (`.ipynb`). This includes data inspection, preprocessing, simulation, model definitions, training, evaluation, ablations, visualizations, and export steps.
- Do not create new standalone implementation files such as `.py`, `.sh`, `.R`, or compiled source files. Shell commands may be used inside notebook cells when necessary.
- Non-code support artifacts are allowed when required, including this `AGENTS.md`, environment or dependency metadata, configuration data, datasets, logs, figures, and model checkpoints. Do not move executable project logic into them.
- When an execution instance is supplied by the user, run project code only on that authorized instance. Do not move training or data to another machine or hosted service without explicit permission.
- If no execution instance is available, notebook authoring and lightweight structural validation are allowed, but do not represent an unexecuted long run as validated.

## Notebook readability and reproducibility

- Treat every notebook as a reader-facing, top-to-bottom runnable artifact rather than a scratchpad.
- Put the goal, assumptions, instance requirements, parameters, paths, random seed, and resume controls near the top.
- Use concise Markdown headings and small, focused code cells. Separate setup, data preparation, model definition, training, evaluation, and conclusions.
- Avoid hidden state and out-of-order dependencies. A fresh kernel must be able to run the notebook from top to bottom.
- Keep outputs bounded and readable; write large logs, predictions, figures, and checkpoints to explicit artifact directories.
- Execute notebooks top-to-bottom on the supplied instance before declaring them complete. If execution is not possible, report the precise missing dependency, credential, data, or hardware requirement and give the exact rerun command.

## Mandatory checkpointing and resume support

- Treat any computation expected to run longer than 15 minutes, any multi-epoch training job, and any expensive preprocessing or evaluation job as a long run.
- Make every long run resumable before starting the full run. Perform a short save-and-resume smoke test first.
- Store checkpoints on persistent storage configured near the top of the notebook; never rely on an ephemeral temporary directory.
- During training, save at least:
  - model state;
  - optimizer, scheduler, and mixed-precision scaler state when used;
  - epoch, global step, best metric, and early-stopping state;
  - Python, NumPy, PyTorch CPU, and PyTorch CUDA random-number states;
  - experiment configuration, model and data parameters, seed, and dataset split/version identifiers;
  - distributed sampler epoch and any sharding metadata required to resume a distributed job.
- Save a resumable `latest` checkpoint at least every 15 minutes and at every epoch boundary, plus a `best` checkpoint when the monitored validation metric improves.
- Write checkpoints atomically where practical: write to a temporary file or directory, validate it, and then rename it to the final checkpoint name.
- Retain the best checkpoint and a small rolling set of recent checkpoints so one corrupted write does not destroy the only recovery point.
- On notebook startup, detect the newest valid checkpoint and resume from it by default. Require an explicit `START_FRESH = True`-style parameter to discard prior progress.
- Print the selected checkpoint path, restored epoch/global step, and resume status in notebook output.
- In distributed training, coordinate checkpointing across ranks and avoid concurrent writes to the same file; normally rank 0 writes replicated state, while sharded strategies must use their supported distributed-checkpoint mechanism.
- For long preprocessing and evaluation, checkpoint progress with deterministic shards and a manifest of completed work. Make reruns idempotent and skip already validated shards.
- Attempt a final checkpoint on controlled interruption or handled failure, while relying on periodic checkpoints for hard instance termination.
- After resuming, run a consistency check confirming that the restored step, optimizer state, and representative model output or metric agree with the state saved before interruption.

## Handoff requirements

- Leave the notebook with clear cells for environment verification, fresh-start versus resume selection, checkpoint inspection, training, evaluation, and artifact locations.
- At handoff, state whether the notebook executed successfully on the supplied instance, which checkpoint was last written, and the exact cell or command used to resume.
