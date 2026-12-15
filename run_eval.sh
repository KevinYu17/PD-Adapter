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

CHECKPOINT="${2:?Specify a trained segmentation checkpoint}"
if [[ ! -f "$CHECKPOINT" ]]; then
    echo "Checkpoint not found: $CHECKPOINT" >&2
    exit 1
fi
exec torchrun --standalone --nproc_per_node=1 utils/eval.py --config="$CONFIG" --gpus=1 --continue_fpath="$CHECKPOINT" --no-sliding --no-compile --syncbn --no-mst --amp --no-pad_SUNRGBD
