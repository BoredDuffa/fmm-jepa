# FMM-JEPA encoder model card

FMM-JEPA is a research image encoder from the fixed-update Food101 study. It returns patch embeddings and a pooled image embedding that can be used as input to a probe or retrieval experiment.

## Released checkpoint

The release contains the EMA target encoder from the **first registered training seed, 2026111801**, for each of the three study arms. All are the final snapshot at **8,000 successful updates**. This rule allows a same-seed comparison and is independent of observed performance. The accuracy in the README is the mean over the full 24-seed study.

The tensor-only files, source checkpoint hashes, frozen encoder hashes, and matching per-arm readout are documented in the [weight manifest](weights/manifest.json). Image preprocessing and strict checkpoint loading are implemented in the [embedding notebook](notebooks/02_image_embeddings.ipynb).

The released FMM-JEPA encoder contains 1,915,260 parameter values. During training, the online encoder learned 1,915,224 of them and held 36 geometry and temperature scalars fixed. The training predictor added 446,400 trainable parameters. The EMA copy used for inference has all its parameters frozen.

## Default implementation

The public encoder loads the same released EMA tensors with strict state-dictionary and checksum validation. On the supported A100 configuration it runs the corrected tiled local-attention kernel. The loader selects the PyTorch reference for CPU execution. Both `load_encoder` and `build_jepa` accept `local_backend='reference'` for an explicit comparison. The released weights were trained with the original implementation. [Kernel scope and benchmark revisions](docs/SPEED.md)

## Inputs and outputs

- RGB image resized to 256 × 256 with bilinear interpolation. Pixel values are standardized with mean 0.5 and standard deviation 0.5 in each channel.
- 8 × 8 patches in an original 32 × 32 grid. The encoder yields 1,024 vectors with 192 components each for a full image.
- Mean pooling across final normalized patch vectors gives one 192-dimensional image embedding.
- The package contains encoder tensors. It has no classifier head, text interface, optimizer state, or Food101 images.

## Training and evaluation

The model was self-supervised on a class-balanced 10,100-image subset of Food101. The study fitted a separate supervised linear classifier on frozen embeddings and evaluated it on a fixed, balanced 5,050-image subset of the official test split. You can recount predictions for all 24 seeds and refit the three probes for the released seed using the public embeddings. Prior use of the test images could only be partially audited. [Reproduction guide](docs/REPRODUCING.md)

This model is an early research encoder for representation experiments. The reported frozen-probe scores cover the Food101 subset and fixed test membership. The original study used the untiled encoder. A matched 24-seed Food101 replay evaluated an earlier tiled revision. The corrected public kernel has separate A100 numerical, update-timing and restart evidence. [Food101 results and kernel revisions](docs/SPEED.md) · [Corrected kernel validation](results/public_tiled_training_validation.json)

[Study protocol](docs/STUDY.md) · [Recomputed study results](notebooks/01_audit_food101.ipynb)
