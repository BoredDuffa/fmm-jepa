# Contributing to FMM-JEPA

Start with the [architecture and study protocol](docs/STUDY.md), then run the [result audit](notebooks/01_audit_food101.ipynb) and [training sandbox](notebooks/03_training_sandbox.ipynb). The reference implementation is stored as notebook cells. The sandbox builds each arm so you can change the mixer and exercise its forward and backward paths.

For a proposed comparison, explain the question and provide the baseline, dataset and split, seed or seeds, hardware, precision, and update or wall-time budget. Include per-seed measurements and results for all attempted runs. When optimizing the implementation, verify numerical agreement with the reference and measure complete training steps with the same inputs and hardware. Report throughput, peak allocated memory, and accuracy if the experiment measures them.

Keep executable research changes in `.ipynb` notebooks. Provide a small Run All example. For a long experiment, follow the checkpoint and resume requirements in [AGENTS.md](AGENTS.md). Use data you have permission to share. For a bug report, include the notebook name, environment, and the smallest input that reproduces the issue.

[Share feedback or report an issue](https://github.com/BoredDuffa/fmm-jepa/issues/new?template=project-feedback.yml)
