# Environment inspection status

This records the existing workstation environment.
It is not yet a validated installation guide.

## Observed versions
- Python: 3.10.18
- PyTorch: 2.7.1+cu118
- torchvision: 0.22.1+cu118
- NumPy: 1.24.3
- opencv-python: 4.12.0.88
- MMCV: 2.1.0
- MMEngine: 0.10.7
- timm: 1.0.19
- tensorboardX: 2.6.4

## Checks completed
- The packages above imported successfully.
- PyTorch reported CUDA available.
- MultiScaleDeformableAttention imported successfully.

## Unresolved items
- pip check reports an OpenCV / NumPy dependency conflict.
- CUDA extension forward and backward execution are not verified.
- Full model execution and a clean installation are not verified.
- The final paper implementation and experiment settings await confirmation.
