# Food101 study protocol

The study changed the JEPA encoder while keeping the masked latent-prediction task. It compared standard ViT, widened ViT, and FMM-JEPA over the same 24 training seeds. The primary contrast was the FMM-JEPA minus wide ViT difference in frozen linear-probe accuracy after 8,000 successful optimizer updates.

| Setting | Study value |
| --- | --- |
| Seed cohorts | Pilot 2026111701–2026111704 and confirmation 2026111801–2026111824 |
| Data | 10,100 training images, 2,020 development images and 5,050 fixed test images |
| Image and patches | 256 × 256 RGB, 8 × 8 patch size |
| Encoder | Width 192, four blocks and three heads |
| MLP width | 768 for FMM-JEPA and standard ViT, 832 for wide ViT |
| FMM-JEPA mixer | 64 learned features per head, local Chebyshev radius one, learned per-head gate |
| Batch and update budget | 16 images × 8 gradient-accumulation steps, 8,000 successful updates |
| Readout | Mean of final LayerNorm patches from the frozen EMA encoder, then a fitted linear probe |
| Primary statistical unit | Paired training seed. Two-sided Student t interval at 95% |
| Prespecified practical target | +0.5 percentage points against wide ViT |

The [registered result](../results/tables/registered_confirmation_analysis.json) reports inference conditional on the fixed data, memberships, and protocol. It uses 24 seed differences. The 5,050 test images are shared across seeds and models. The four development pilot triplets are excluded from the final estimate. The archived 30-minute Food101 study in Figure 14 followed a different protocol and its completed per-seed artifacts await revalidation.

The three released EMA encoders can be loaded on the same images. The [audit notebook](../notebooks/01_audit_food101.ipynb) derives the reported scores from per-run correct counts, recomputes the paired interval and win counts, and checks the published summary. The public workflow reproduces the summary statistics. Recreating the complete training and probe campaign requires the original training archive, including the registered sample memberships and training runner. During release preparation, the [archive export notebook](../notebooks/90_export_from_study_archive.ipynb) rehashed all 72 predictions files, counted correct predictions, verified membership, and matched the released tensor digests to the recorded probe receipts. The short [training sandbox](../notebooks/03_training_sandbox.ipynb) exercises the released architecture on synthetic inputs for development.

## Prior work and naming

FMM-JEPA is inspired by the separation of near and far interactions in the fast multipole method. It directly evaluates its learned finite kernel with global summaries and applies a separately normalized neighborhood softmax. The FMM name reflects the inspiration. The predictor uses dense attention and whole-model speed is measured empirically.

- Assran et al. (2023), [Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture](https://arxiv.org/abs/2301.08243)
- Nguyen et al. (2021), [FMMformer: Efficient and Flexible Transformer via Decomposed Near-field and Far-field Attention](https://proceedings.neurips.cc/paper/2021/hash/f621585df244e9596dc70a39b579efb1-Abstract.html)
- Bossard et al. (2014), [Food-101 dataset](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/)

The study protocol records archived and portable tagged-source hashes separately. Three portable source notebooks resolve their root from the loader. The archive export verifies that this is the only source change for those notebooks.

[Figures and tables](../results/README.md) · [Source hashes](../results/study_protocol.json) · [Weight manifest](../weights/manifest.json)
