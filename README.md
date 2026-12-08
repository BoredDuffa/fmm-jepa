# FMM-JEPA

**A learned global–local encoder for self-supervised vision. In 24 paired Food101 runs, it improved frozen-probe accuracy by 2.49 percentage points over a near-parameter-matched ViT.**

I plan to test FMM-JEPA on more datasets over time to see how well the Food101 findings carry over. [Suggest a dataset](#feedback-and-ideas)

Use the trained image encoder, audit every seed, or try a new attention variant from a notebook. On supported NVIDIA A100s, the public loader selects the corrected tiled local-attention implementation for FMM-JEPA.

[Training speed](#training-speed) · [Kernel fixes](#kernel-bug-fixes-and-validation) · [More benchmarks](#benchmarks-beyond-food-101) · [Complexity and Lean proofs](#complexity-and-lean-proofs)

[Reproduce the result](#reproduce-the-food101-result) · [Get embeddings](notebooks/02_image_embeddings.ipynb) · [Related work](#related-work) · [Read the model card](MODEL_CARD.md) · [Contribute](CONTRIBUTING.md) · [Share feedback](#feedback-and-ideas)

<a id="speed-is-the-next-question"></a>

## Training speed

In the **24-seed Food-101 replay**, the first tiled kernel cut the mean per-seed median step time from **2.813 s to 2.451 s**, a **12.9% reduction**. Wide ViT averaged **2.457 s** on the same measure. Tiling saved **48.36 active GPU-minutes per seed** on average, and both FMM-JEPA versions averaged **18.98%** frozen-probe top-1 accuracy to two decimal places. [Replay methods](docs/SPEED.md#food101-speed-replay) · [Per-seed scores and timings](results/tables/tiled_food101_replay.csv)

[![Paired step times for original and tiled FMM-JEPA. Tiling reduced the median time on all 24 Food-101 seeds.](results/figures/food101_tiled_replay_paired.png)](docs/SPEED.md#food101-speed-replay)

The tiled kernel reads each query’s neighbours directly and streams the local softmax. Backward recomputes the attention weights from saved normalisation statistics. The original gather, early single-seed benchmark, and memory measurements are documented in the speed notes. [From profiling to tiling](docs/SPEED.md#replace-the-local-gather-with-a-tiled-reduction)

### Kernel bug fixes and validation

The numerical audit found two FP32 backward-pass issues. The current public implementation includes both corrections.

| Issue | Correction |
| --- | --- |
| With very large equal scores, storing the log-normaliser as one FP32 number could lose the correction for multiple neighbours and give incorrect weights in backward. | Save the row maximum and the shifted exponential sum separately. |
| Large shared components in value vectors could cause cancellation in the score gradient. | Subtract the attention output from each value before taking the gradient dot product. |

The corrected tiled kernel passed **88 numerical checks on A100**. In a separate test with inputs already on the GPU, it passed the training-update and checkpoint-resume checks and was faster than the gathered reference in **6 of 6 matched timing blocks**. The 24-seed Food-101 numbers above come from the earlier tiled kernel. [Numerical examples](docs/ATTENTION.md#local-branch) · [A100 validation receipt](results/public_tiled_training_validation.json) · [Run the checks](docs/REPRODUCING.md#5-test-the-default-implementation-on-an-a100)

If you hit a numerical or timing issue, include the notebook, device, dtype, input shape, and backend if available. [Report an issue](https://github.com/BoredDuffa/fmm-jepa/issues/new?template=project-feedback.yml)

## The result

| Study arm | Trainable encoder parameters | Trainable encoder + predictor | Mean frozen linear-probe top-1 |
| --- | ---: | ---: | ---: |
| **FMM-JEPA** | 1,915,224 | 2,361,624 | **18.98%** |
| Standard ViT | 1,816,896 | 2,263,296 | 16.64% |
| Wide ViT (primary control) | 1,915,456 | 2,361,856 | 16.49% |

The FMM-JEPA encoder had 232 fewer trainable parameters than wide ViT. Each arm used the same 446,400-parameter predictor during training. The released weights contain the frozen EMA encoder.

The paired 95% interval against wide ViT was **+1.78 to +3.20 percentage points**, above the prespecified **+0.5** target. FMM-JEPA led the wide control in **22 of 24 seeds**. Each model trained for **8,000 successful optimizer updates** and was evaluated on the same **5,050 fixed Food101 test images**.

[![Mean frozen linear-probe accuracy by encoder and paired confidence intervals for the gains. The primary interval clears the 0.5-point target.](results/figures/01_primary-effect.png)](results/fmm_jepa_figure_atlas.pdf)

The interval describes training-seed variation under this Food101 protocol. Prior use of the fixed test images could only be partially audited. The result establishes a within-study representation gain. The absolute scores reflect this small-scale training setup.

## Reproduce the Food101 result

**Recount every prediction on CPU.** The checkout includes all 363,600 held-out predictions from the 24 seeds and three encoders. With Git and Python 3.11 installed, run the following in a macOS or Linux terminal. The only download after cloning is the Python environment. [Windows instructions](docs/REPRODUCING.md#1-recount-the-24-seed-result)

```bash
git clone --branch main --depth 1 https://github.com/BoredDuffa/fmm-jepa.git
cd fmm-jepa
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-audit.txt
jupyter nbconvert --execute --to markdown --no-input --stdout notebooks/01_audit_food101.ipynb
```

Look for **+2.49 pp [+1.78, +3.20], 22/24 wins** against wide ViT. Each seed contributes one paired difference. [See the audit notebook](notebooks/01_audit_food101.ipynb)

**Refit a classifier yourself.** A second CPU notebook starts three classifiers from scratch using the released frozen embeddings for seed `2026111801`. Its target is that seed’s result for each encoder. Repeating the original 72 encoder-training runs still requires the original training runner. [Probe refit, Windows commands, and exact data splits](docs/REPRODUCING.md)

## Benchmarks beyond Food-101

### RESISC45 at equal updates and equal GPU time

FMM-JEPA had the higher mean frozen-probe accuracy at **8,000 updates**, and Wide ViT had the higher mean at **six active training hours**. Both comparisons against Wide ViT used three paired seeds and the same **6,300 held-out images**. Their 97.5% paired intervals both include zero. [Benchmark protocol and accuracy table](docs/BENCHMARKS.md#resisc45--held-out-scene-classification) · [Per-seed results](results/tables/resisc45_endpoints.csv)

[![RESISC45 held-out accuracy difference against Wide ViT. The mean gain was 1.33 percentage points at 8,000 updates and minus 0.95 at six active hours. Both paired intervals include zero.](results/figures/resisc45_training_budget.png)](docs/BENCHMARKS.md#resisc45--held-out-scene-classification)

### Caltech-256 development pilot

At 8,000 updates, the first matched development seed scored **22.34% for FMM-JEPA**, **18.48% for Standard ViT**, and **18.16% for Wide ViT**. That comparison covers one training seed and 2,560 development images. Held-out evaluation is pending. [Development results and timing](docs/BENCHMARKS.md#caltech-256--development-pilot)

## How it works

The encoder splits an image into patches. Each block learns how much to use two kinds of context. A **global branch** summarizes all visible patches using learned query and key features. A **local branch** uses exact softmax over visible neighbors on the original patch grid. A learned gate mixes their contributions separately for each attention head. During JEPA training, a predictor uses the visible context to predict embeddings of masked patches from a moving-average target encoder.

```mermaid
flowchart LR
    A["Visible image patches"] --> B["Learned global summaries"]
    A --> C["Local softmax on the patch grid"]
    B --> D["Learned per-head gate"]
    C --> D
    D --> E["Patch embeddings"]
    E --> F["Mean pooling for image embeddings"]
```

Each head mixes a global summary and an exact neighborhood softmax. For global output $g_i$, local output $\ell_i$, and a learned gate $\gamma$, the output is $y_i=(1-\gamma)g_i+\gamma\ell_i$.

[Mathematical formulation](docs/ATTENTION.md) · [Experiment protocol](docs/STUDY.md)

### Complexity and Lean proofs

**Encoder attention mixing is $O(N)$ at fixed rank.** For $N$ padded patch-token slots, feature rank $R$, head width $d$, and at most $L$ neighbours per patch, Lean checks that the forward mixing contractions use $N(4Rd + R + 2Ld + 2d)$ scalar multiplications per head. This grows linearly in $N$ when $R$, $d$, and $L$ stay fixed. [Lean operation-count proof](https://github.com/BoredDuffa/fmm-jepa/blob/20747f31ebaa229a24ffab2865e348b9072a6f97/research/formal/FMMJEPA/TimeComplexity.lean)

**The full training update still contains quadratic work.** The dense JEPA predictor does pairwise attention over its context and target slots. Under the current masking policy, the target lengths grow with the number of image patches, giving the update a quadratic arithmetic lower bound. GPU step time is measured separately. [Lean predictor proof](https://github.com/BoredDuffa/fmm-jepa/blob/20747f31ebaa229a24ffab2865e348b9072a6f97/research/formal/FMMJEPA/PredictorSequenceCost.lean) · [Assumptions and rank bounds](docs/BENCHMARKS.md#what-scales-linearly)

[![Forward multiplication counts on linear axes. FMM-JEPA mixing grows linearly at fixed rank, head width and neighbourhood size. Dense ViT attention grows quadratically.](results/figures/attention_complexity.png)](docs/BENCHMARKS.md#what-scales-linearly)

### Measured A100 scaling

With synthetic inputs already on one A100, two images per update, and 8×8 patches, the full tiled FMM-JEPA update was slower than both ViT controls at **384×384** and faster at **512×512** on all three matched fixtures at each size. At **1,024×1,024**, it used about **22% less time per update** than either control in the paired medians. [Scaling methods and timing data](docs/BENCHMARKS.md#a100-scaling--synthetic-full-training-updates)

[![Synthetic A100 sweep of paired full-update time savings versus Wide ViT. The measured advantage changes sign between 384 and 512 pixels.](results/figures/a100_scaling_crossover.png)](docs/BENCHMARKS.md#a100-scaling--synthetic-full-training-updates)

## Related work

- **I-JEPA** (Assran et al., CVPR 2023) trains a model to predict representations of hidden image regions from visible context. FMM-JEPA keeps that task and changes how the encoder mixes information across patches. [I-JEPA paper](https://openaccess.thecvf.com/content/CVPR2023/html/Assran_Self-Supervised_Learning_From_Images_With_a_Joint-Embedding_Predictive_Architecture_CVPR_2023_paper.html)
- **FMMformer** (Nguyen et al., NeurIPS 2021) is a direct architectural precedent. It combines local, banded attention with low-rank global attention and learns weights for the two contributions. In FMM-JEPA, each head mixes a learned summary of all visible patches with softmax attention over its neighbors on the original image grid. [FMMformer paper, §3.3](https://proceedings.neurips.cc/paper/2021/file/f621585df244e9596dc70a39b579efb1-Paper.pdf#page=6)
- **TransNeXt** (Shi, CVPR 2024) combines attention to nearby patches with attention to spatially pooled image tokens. FMM-JEPA builds its global summary from learned key features at every visible patch and reads it using each patch’s query features. [TransNeXt paper, Figure 3](https://openaccess.thecvf.com/content/CVPR2024/papers/Shi_TransNeXt_Robust_Foveal_Visual_Perception_for_Vision_Transformers_CVPR_2024_paper.pdf#page=4)

The **+2.49 percentage-point** Food-101 result is a comparison with the widened ViT trained in this study. Standard ViT was the other control. A head-to-head comparison with FMMformer or TransNeXt remains open. [Study protocol and dataset source](docs/STUDY.md)

## Use the model

From the activated checkout above, install the model dependencies and open the embedding example. For a CPU-only install on Linux or Windows, use the [PyTorch CPU install command](docs/REPRODUCING.md#2-fit-the-three-probes-on-cpu) first. The example uses the included encoder weights. Set `IMAGE_PATH` to try your own image. For A100 execution, use a CUDA-enabled PyTorch build and Triton. The automatic path supports FP32, 64-dimensional heads and a one-patch neighborhood radius. Use `load_encoder(root, arm='kernel', device='cpu')` for CPU inference or pass `local_backend='reference'` to select the PyTorch implementation explicitly.

```bash
python -m pip install -r requirements.txt
python -m jupyterlab notebooks/02_image_embeddings.ipynb
```

| If you want to… | Start here |
| --- | --- |
| Refit the probes for the first released seed | [Fit three classifiers to real Food101 embeddings](notebooks/06_refit_food101_probes.ipynb) |
| Use the model on your own image | [Load the trained encoder and extract embeddings](notebooks/02_image_embeddings.ipynb) |
| Compare the three encoders on your own labeled images | [Run a small frozen-probe experiment](notebooks/04_compare_on_your_images.ipynb) |
| Change the mixer or check a new training idea | [Run a short, matched JEPA training example](notebooks/03_training_sandbox.ipynb) |
| Run the tiled kernel or check its numerical agreement | [Tiled attention and tests](notebooks/05_tiled_local_attention.ipynb) |
| Test a full training update with the default kernel | [Matched A100 training, timing and checkpoint recovery](notebooks/07_validate_tiled_training.ipynb) |
| Verify the per-seed accuracy and training time of the earlier tiled kernel | [Food101 speed replay audit](notebooks/94_audit_and_export_tiled_food101.ipynb) |
| Inspect the actual local and global operators | [Baseline operator](recovered_source/experiments/19_compute_and_gate/operator.ipynb) · [Learned feature definitions](recovered_source/experiments/18_learned_kernel/operator.ipynb) |

[Full figure atlas](results/fmm_jepa_figure_atlas.pdf) · [Figure index and tables](results/README.md) · [Cite this project](CITATION.cff)

## Research roadmap

| Stage | What I want to learn |
| --- | --- |
| **Measured** | The 24-seed Food101 replay is complete. RESISC45 has held-out scores at equal updates and equal active training time. Synthetic A100 tests measured how full-update time changes with image size. |
| **In development** | Caltech-256 pilot comparing FMM-JEPA with both ViT controls at both training budgets. |
| **Open** | Profile global backward and test larger microbatches. Measure whether the large-image speed crossover holds on real images and compare accuracy at equal GPU time in more settings. |

### Longer-term research direction

My goal is to develop methods and tools for joint-embedding models that learn latent spaces for reasoning, prediction, and other tasks. An application I’m particularly interested in is detecting structural breaks in time series.

[Speed method, timings, and validation](docs/SPEED.md)

## Feedback and ideas

If you spot an error, have a correction, or see a way to improve FMM-JEPA, I’d love to hear from you. Ideas for experiments and new applications are especially welcome. A short note is enough.

You’re welcome to suggest any dataset you’d like me to try. **Openly licensed datasets hosted on Hugging Face** are especially helpful. Please include a link if you have one.

[Drop me a message on GitHub](https://github.com/BoredDuffa/fmm-jepa/issues/new?template=project-feedback.yml)

## License

The project code, documentation and released encoder tensors are under the [MIT License](LICENSE). Food101 images are obtained separately from the dataset provider.
