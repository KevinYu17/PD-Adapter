# PD-Adapter

**PD-Adapter: Injecting Pseudo Depth into Foundation Models for RGB-PD Semantic Segmentation**

PD-Adapter uses monocular pseudo depth to guide DINOv3 features
for semantic segmentation on NYUv2 and SUNRGB-D.

## Release status

The PD-Adapter source code is available in this repository.
Validation completed so far and remaining limitations are listed below.

Completed checks:
- Fresh-environment dependency installation and CUDA extension compilation.
- Extension backward comparison with the PyTorch reference.
- Seven-channel depth transformation and per-image normalization.
- One full forward pass of the B variant with a synthetic input.
- Configuration imports for all six dataset/model variants.
- Two validation samples loaded from each dataset.

Not yet validated:
- Complete model training.
- Trained-checkpoint compatibility and reproduction of paper accuracy.

Historical configurations were recovered from candidate training logs.
This does not establish that the current source exactly matches every
historical experiment.

## Structure

- models/: model construction, decoders, and bundled encoder sources.
- utils/: training, evaluation, data loading, and metrics.
- local_configs/pd_adapter/: six independent configurations.
- run_train.sh: training entry.
- run_eval.sh: within-dataset, single-scale evaluation entry.

## Setup and usage

See [running instructions](docs/RUNNING.md),
[dataset notes](docs/DATASETS.md), and
[environment inspection](docs/ENVIRONMENT_STATUS.md).

The inspected workstation uses Python 3.10.18 and PyTorch 2.7.1+cu118.
The release environment uses OpenCV 4.8.1.78 with NumPy 1.24.3.
See docs/INSTALL.md and docs/VALIDATED_ENVIRONMENT.json.

Datasets, third-party pretrained weights, and trained segmentation
checkpoints are not included.

## Pretrained model sources

Obtain pretrained models from their original providers:

- [DINOv3](https://github.com/facebookresearch/dinov3)
- [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2)

Preserve the bundled modified source: replacing it with unmodified upstream
code may remove the PD-Adapter implementation.

Expected local filenames are documented in docs/WEIGHTS.md.

## Acknowledgements and licenses

This implementation builds on
[DFormer](https://github.com/VCIP-RGBD/DFormer),
DINOv3, and Depth Anything V2.

See [third-party notices](THIRD_PARTY_NOTICES.md) and component licenses.
The root MIT license does not replace component-specific licenses.
Pretrained model terms must be checked separately from source-code licenses.

## Citation

A bibliographic entry will be added when publication details are available.

See [installation instructions](docs/INSTALL.md) and [weights](docs/WEIGHTS.md).
