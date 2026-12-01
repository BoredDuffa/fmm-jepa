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

## What the accuracy measures

The EMA encoder produced one mean-pooled embedding per image. The primary probe standardized each feature using the 10,100 training images, then fitted a 101-class linear softmax classifier on their labels. The objective was mean cross-entropy plus $\tfrac{10^{-4}}{2}\lVert W\rVert_F^2$, with an unpenalized bias. Figure 4 also reports a secondary readout. It took the 20 closest training embeddings by cosine similarity and used a majority vote. The small ridge-classifier example for your own images uses a separate objective. [Transfer example](../notebooks/04_compare_on_your_images.ipynb)

For each registered seed, the paired gain in percentage points is 100 times the difference in correct counts divided by 5,050. Each of the 24 differences receives equal weight. Their mean was **+2.4884 pp**, their sample standard deviation was **1.6756 pp** and their standard error was **0.3420 pp**. The two-sided 95% Student interval with 23 degrees of freedom was **[+1.7809, +3.1960] pp**. Both the mean and the interval's lower endpoint exceeded the prespecified +0.5 pp target. The reported two-sided $p=2.10\times10^{-7}$ tests a mean gain of **zero**. [Registered analysis](../results/tables/registered_confirmation_analysis.json) · [Per-seed correct counts](../results/tables/confirmation_endpoints.csv)

The training subset, evaluation images and readout protocol were fixed across seeds. The interval quantifies variation from training under those conditions. The 121,200 image–seed decisions per arm in Figure 5 reuse the same 5,050 images. Class gains and error counts are descriptive. The historical ledger could only partially establish prior use of the test images.

Four separate development pilot triplets informed the sample size and were excluded from confirmation. Their paired standard deviation was 1.66 pp. At the cap of 24 pairs, this gave about 29% projected power to detect a true +0.5 pp mean gain against zero, below the 80% planning goal. The earlier 30-minute experiment in Figure 14 used a different protocol. Its published values come from historical aggregates, with individual seed records unavailable for an independent recomputation. [Pilot results](../results/tables/pilot_endpoints.csv) · [Historical aggregates](../results/tables/historical_reported_results.json)

## Reproduce the checks

- **From a public checkout**, recount correct predictions for every image, seed and encoder, then recompute both paired comparisons. The notebook checks the reported standard errors, intervals, win counts and zero-effect tests. [Reproduction commands](REPRODUCING.md) · [Public audit notebook](../notebooks/01_audit_food101.ipynb)
- **With the public first-seed feature bundle**, fit the three linear classifiers again and compare their predictions. [Probe refit](../notebooks/06_refit_food101_probes.ipynb)
- **With the original archive**, reconstruct the predictions from the saved classifier weights and frozen embeddings. The independent audit matched every one of the 363,600 top-1 decisions, the training objective and gradient norm of all 72 fitted probes, and every cosine 20-neighbor score. The class, image and confusion tables also matched the archived predictions. [Archived readout audit](../notebooks/91_verify_archived_readouts.ipynb)
- **For encoder training**, the ordered image memberships and configuration are public. An exact rerun still requires the original campaign runner and training pipeline. The public training example uses synthetic inputs. [Memberships and input layout](REPRODUCING.md#3-use-the-same-images-for-a-new-experiment) · [Training sandbox](../notebooks/03_training_sandbox.ipynb)

## Prior work and naming

FMM-JEPA is inspired by the separation of near and far interactions in the fast multipole method. It directly evaluates its learned finite kernel with global summaries and applies a separately normalized neighborhood softmax. The FMM name reflects the inspiration. The predictor uses dense attention and whole-model speed is measured empirically.

- Assran et al. (2023), [Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture](https://arxiv.org/abs/2301.08243)
- Nguyen et al. (2021), [FMMformer: Efficient and Flexible Transformer via Decomposed Near-field and Far-field Attention](https://proceedings.neurips.cc/paper/2021/hash/f621585df244e9596dc70a39b579efb1-Abstract.html)
- Bossard et al. (2014), [Food-101 dataset](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/)

The study protocol records separate hashes for the archived and portable source. Three portable notebooks resolve their location from the loader. The public reference operator also corrects the order of arithmetic in the local backward pass. Its forward calculation uses the study operations in their original order. Pass `archived_backward=True` to `learned_kernel_attention` to select the original local gradient calculation when comparing implementations. [Reference operator](../recovered_source/experiments/19_compute_and_gate/operator.ipynb) · [Numerical examples](ATTENTION.md)

[Figures and tables](../results/README.md) · [Source hashes](../results/study_protocol.json) · [Weight manifest](../weights/manifest.json)
