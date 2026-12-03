# Reproduce the Food101 experiments

| What do you want to check? | What you start with | What you get |
| --- | --- | --- |
| **The +2.49-point headline** | This checkout, including all 72 sets of predictions | An independent count for each run, both paired comparisons and their intervals. [Notebook 01](../notebooks/01_audit_food101.ipynb) |
| **Whether fitting the classifiers gives the published scores** | Frozen Food101 embeddings for the first registered seed, a 32.4 MB download | Three freshly fitted classifiers and a comparison with the published predictions. [Notebook 06](../notebooks/06_refit_food101_probes.ipynb) |
| **The faster FMM training replay** | The per-seed timings, original predictions and prediction changes in this checkout | Verified frozen-probe scores, paired gains and time saved against each archived control. [Notebook 94](../notebooks/94_audit_and_export_tiled_food101.ipynb) |
| **A new experiment with the encoder** | The released weights and your images | Patch embeddings and a pooled vector. A separate example fits a small ridge probe on your own labeled splits. [Embeddings](../notebooks/02_image_embeddings.ipynb) · [Custom probe](../notebooks/04_compare_on_your_images.ipynb) |

## 1. Recount the 24-seed result

Use the [README quickstart](../README.md#reproduce-the-food101-result) for macOS or Linux. On **Windows**, run these commands in **Command Prompt** with Git and Python 3.11 installed.

```bat
git clone --branch main --depth 1 https://github.com/BoredDuffa/fmm-jepa.git
cd fmm-jepa
py -3.11 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements-audit.txt
jupyter nbconvert --execute --to markdown --no-input --stdout notebooks/01_audit_food101.ipynb
```

The terminal shows fresh output from the notebook. The audit runs on CPU using the tables in the checkout. Look for this primary result.

```text
FMM-JEPA minus vit_wide: +2.49 pp [+1.78, +3.20], 22/24 wins, two-sided p vs zero = 2.1e-07
```

To check one pair by hand, open the compressed prediction CSV. Each row is one test image. Count matches between `label_id` and the column for the encoder and seed. For seed `2026111801`, FMM-JEPA got 962 right and wide ViT got 739 right. That pair contributed $100(962-739)/5050 \approx 4.42$ percentage points. The headline averages all 24 such differences. Its interval describes training-seed variation on this fixed test set. [Prediction rows](../results/tables/confirmation_predictions.csv.gz) · [Per-run totals](../results/tables/confirmation_endpoints.csv) · [Study design](STUDY.md)

The same notebook checks the reported saving of **93 ms per update** from the earlier tiled kernel’s six timing blocks. Running this calculation reads 54 stored timing records. To measure the current operator on your GPU, use the CUDA mode of Notebook 05. The original full training-step replay also used the step-1,000 FMM-JEPA and wide ViT checkpoints, matched batches and a dedicated timing runner. Both FMM-JEPA variants started from the same checkpoint. [Timing records](../results/tables/tiled_replay_timing_blocks.csv) · [Kernel benchmark](../notebooks/05_tiled_local_attention.ipynb) · [Speed study](SPEED.md)

## 2. Fit the three probes on CPU

Continue in the same activated environment. On Linux or Windows, install the tested CPU build of PyTorch.

```bash
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
```

On macOS, use `python -m pip install torch==2.9.1`. Run the following command on any of the three platforms.

```bash
jupyter nbconvert --execute --ExecutePreprocessor.timeout=900 --to markdown --no-input --stdout notebooks/06_refit_food101_probes.ipynb
```

Notebook 06 downloads the embedding bundle on first use and verifies its SHA-256. It fits each classifier using 10,100 training embeddings and their labels, then scores the same 5,050 test images. The three encoders were trained with seed `2026111801` and frozen before feature extraction. This experiment starts at those frozen embeddings. [Embedding bundle](https://github.com/BoredDuffa/fmm-jepa/releases/download/v0.2.0/food101-s2026111801-probe-inputs.npz) · [File and array hashes](../results/first_seed_probe_inputs.json)

| Encoder | Archived correct / 5,050 | Top-1 for this seed |
| --- | ---: | ---: |
| FMM-JEPA | 962 | 19.05% |
| Wide ViT | 739 | 14.63% |
| Standard ViT | 724 | 14.34% |

In the Linux validation run, fitting all three probes on two CPU threads took about one minute and reproduced all 15,150 individual predictions. The notebook prints agreement counts so you can see if your numerical environment changes any decisions.

For offline use, place the downloaded file at `artifacts/reproduction/food101-s2026111801-probe-inputs.npz` inside the checkout, or set `FMM_PROBE_INPUTS` to the file's location. If interrupted, rerun the same command to resume. To fit from scratch again, point `FMM_PROBE_CHECKPOINT_DIR` to a new empty directory. The public release also includes the three EMA encoders for this seed. [Weight manifest](../weights/manifest.json)

## 3. Use the same images for a new experiment

For the embedding and custom-data examples, install the remaining model dependencies with `python -m pip install -r requirements.txt`. From the checkout root, open `python -m jupyterlab notebooks/02_image_embeddings.ipynb` and choose **Run All Cells**.

The ordered membership file has one row per image. It lists 10,100 training images, 2,020 development images and 5,050 test images. Obtain the original Food-101 images from the dataset provider, extract them, and resolve each `image_path` from the extracted `food-101/` directory. For example, the first training row points to `images/apple_pie/874809.jpg`. The training and development subsets both draw from the official training split. [Ordered memberships](../results/data/food101_membership.csv.gz) · [Official Food-101 download](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/)

Use the supplied zero-based `label_id` when scoring. The study sorted class names lexicographically, so `cheese_plate` is 16 and `cheesecake` is 17. Reading the original `meta/classes.txt` in file order would swap those two labels.

The 24-seed study trained three encoder variants for 8,000 successful optimizer updates each and fitted 72 probes. The public release includes the memberships, seeds, configuration, operator source and final predictions. An exact training rerun still needs the original campaign runner and training pipeline. The public training sandbox performs one update on synthetic images. If you have the original archive, Notebook 91 independently reconstructs all 72 readouts from fitted probe weights and frozen embeddings. [Study configuration](../results/study_protocol.json) · [Training sandbox](../notebooks/03_training_sandbox.ipynb) · [Archive verification](../notebooks/91_verify_archived_readouts.ipynb)

The archive export notebooks document how the public inputs were made. Notebook 92 selects the first seed's features and labels. Notebook 93 rebuilds the two compressed CSVs and checks their contents against the registered sources. [Feature export](../notebooks/92_export_reproduction_data.ipynb) · [Prediction and membership export](../notebooks/93_export_reproducibility_data.ipynb)

## 4. Audit the faster FMM training replay

From the activated checkout, run the following command on CPU.

```bash
jupyter nbconvert --execute --to markdown --no-input --stdout notebooks/94_audit_and_export_tiled_food101.ipynb
```

The notebook checks the published files against their SHA-256 hashes. It reconstructs the earlier tiled model’s predictions by applying the listed top-1 changes to the original FMM predictions for the same seed and image. It then recounts each score and compares time per update and time per completed seed. The JSON identifies the exact kernel that ran for 8,000 updates. [Benchmark and kernel revision](../results/tiled_food101_replay.json) · [Per-seed results](../results/tables/tiled_food101_replay.csv) · [Changed predictions](../results/tables/tiled_food101_prediction_changes.csv)

## 5. Test the default implementation on an A100

On a free A100, activate a CUDA-enabled environment with the repository requirements and Triton. Set `FMM_FOOD101_ROOT` to the extracted dataset directory containing `images/`. From the checkout root, run:

```bash
FMM_VALIDATION_MODE=gpu jupyter nbconvert --execute --ExecutePreprocessor.timeout=900 --to markdown --no-input --stdout notebooks/07_validate_tiled_training.ipynb
```

The test uses the same released encoder weights, images, masks and optimizer state for both paths. It checks gradients and parameter updates, reloads the first update’s checkpoint, then times six pairs of complete training updates with the inputs already on the GPU. You can run the CPU preflight without Food101 by setting `FMM_VALIDATION_MODE=cpu`. [Validation notebook](../notebooks/07_validate_tiled_training.ipynb)
