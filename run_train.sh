#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export PYTHONPATH="$PWD:$PWD/utils${PYTHONPATH:+:$PYTHONPATH}"
VARIANT="${1:?Specify nyuv2_s/b/l or sunrgbd_s/b/l}"
case "$VARIANT" in
    nyuv2_s|nyuv2_b|nyuv2_l|sunrgbd_s|sunrgbd_b|sunrgbd_l) ;;
    *) echo "Unknown variant: $VARIANT" >&2; exit 1 ;;
esac
CONFIG="local_configs.pd_adapter.$VARIANT"

GPUS="${GPUS:-4}"
exec torchrun --standalone --nproc_per_node="$GPUS" utils/train.py --config="$CONFIG" --gpus="$GPUS" --no-sliding --no-compile --syncbn --no-mst --amp --val_amp --no-pad_SUNRGBD --use_seed
