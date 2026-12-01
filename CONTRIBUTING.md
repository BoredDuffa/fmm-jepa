# Contributing to FMM-JEPA

Start with the [reproduction guide](docs/REPRODUCING.md) to check the published predictions or refit the first-seed probes. To change the mixer, use the [training sandbox](notebooks/03_training_sandbox.ipynb) to exercise its forward and backward paths on the same inputs as the controls.

For a proposed comparison, explain the question and provide the baseline, dataset and split, seed or seeds, hardware, precision, and update or wall-time budget. Include per-seed measurements and results for all attempted runs. When optimizing the implementation, verify numerical agreement with the reference and measure complete training steps with the same inputs and hardware. Report throughput, peak allocated memory, and accuracy if the experiment measures them.

Keep executable research changes in `.ipynb` notebooks. Provide a small Run All example. For a long experiment, follow the checkpoint and resume requirements in [AGENTS.md](AGENTS.md). Use data you have permission to share. For a bug report, include the notebook name, environment, and the smallest input that reproduces the issue.

## CPU smoke tests

The [GitHub Actions workflow](https://github.com/BoredDuffa/fmm-jepa/actions/workflows/cpu-notebooks.yml) runs notebooks 00–05 on CPU, including the 24-seed prediction audit. With the repository requirements installed, run the same checks from the checkout root. The [first-seed refit](docs/REPRODUCING.md#2-fit-the-three-probes-on-cpu) is a separate experiment.

```bash
FMM_TILED_DEVICE=cpu jupyter execute --timeout=150 notebooks/0[0-5]_*.ipynb
```

The tiled attention notebook also has a CUDA mode for its optimized kernel and numerical checks.

[Share feedback or report an issue](https://github.com/BoredDuffa/fmm-jepa/issues/new?template=project-feedback.yml)
