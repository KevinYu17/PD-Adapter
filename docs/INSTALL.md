# Installation

The following environment was checked on Linux with an RTX 4090:
Python 3.10.18, PyTorch 2.7.1+cu118, torchvision 0.22.1+cu118,
NumPy 1.24.3, OpenCV 4.8.1.78, and CUDA Toolkit 11.8.

See VALIDATED_ENVIRONMENT.json for package versions and verification limits.
The older ENVIRONMENT_SNAPSHOT.json describes the original workstation
environment, not the validated release environment.

## 1. Create an environment

    conda create -n pd_adapter python=3.10.18 pip -y
    conda activate pd_adapter

## 2. Install PyTorch

    python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118

If access to the official index fails, obtain the matching official Linux
Python 3.10 CUDA 11.8 wheels separately and install the local wheel files.
Do not substitute CPU-only wheels or a different CUDA build.

## 3. Install Python dependencies

Run from the repository root:

    python -m pip install -r requirements.txt
    python -m pip check

The validated OpenCV version is 4.8.1.78.
Do not copy the original workstation's conflicting OpenCV 4.12 setup.
Do not install all bundled upstream requirements files indiscriminately.
Optional upstream demos and legacy decoder branches are outside this setup.

## 4. Build the CUDA extension

Install a CUDA Toolkit with nvcc and a compatible C++ compiler.
The tested machine uses /usr/local/cuda-11.8; adapt this path to your system.

    export CUDA_HOME=/usr/local/cuda-11.8
    export PATH="$CUDA_HOME/bin:$PATH"
    export MAX_JOBS=4
    python -m pip install --no-build-isolation --no-deps ./models/encoders/dinov3-main/dinov3/eval/segmentation/models/utils/ops

The RTX 4090 build was tested with TORCH_CUDA_ARCH_LIST=8.9.
Choose architecture settings appropriate to your GPU when needed.

Verify import:

    python -c "import torch; import MultiScaleDeformableAttention; print('import OK')"

Rebuild the extension when changing the PyTorch/CUDA environment.

## 5. Prepare weights and data

See WEIGHTS.md and DATASETS.md.
Keep the bundled modified DINOv3 and Depth Anything V2 source.

## 6. Run

See RUNNING.md and the run_train.sh / run_eval.sh entry scripts.

The environment passed an extension forward/backward comparison and one
B-model synthetic forward. These checks do not establish full training
correctness, checkpoint compatibility, or reproduction of paper accuracy.
