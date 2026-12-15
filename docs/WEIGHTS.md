# Pretrained weights

Obtain weights separately from their official providers.
Weights are excluded from this repository.

## DINOv3

Official source: https://github.com/facebookresearch/dinov3

Choose the LVD-1689M pretrained PyTorch backbone for the selected variant.
Follow the provider's access procedure and license terms.

| PD-Adapter variant | Backbone | Expected local filename |
| --- | --- | --- |
| S | ViT-S+/16 | dinov3_vits16plus_pretrain_lvd1689m.pth |
| B | ViT-B/16 | dinov3_vitb16_pretrain_lvd1689m.pth |
| L | ViT-L/16 | dinov3_vitl16_pretrain_lvd1689m.pth |

Place the file under models/encoders/.
Official filenames may include a hash suffix; rename the matching
backbone checkpoint to the expected local filename above.
Do not substitute a different model architecture or training dataset.

## Depth Anything V2

All variants use the relative-depth Base model (vitb).

Official checkpoint:
https://huggingface.co/depth-anything/Depth-Anything-V2-Base

Expected path:
models/encoders/depth_anything_v2_vitb.pth

The Base model is published under CC-BY-NC-4.0.
This is separate from the bundled source-code license.
Use the original PyTorch checkpoint, not a Transformers-converted
or metric-depth checkpoint.

## Trained segmentation checkpoints

The pretrained files above are initialization weights.
They are not trained PD-Adapter segmentation checkpoints.

run_eval.sh requires a trained segmentation checkpoint.
No trained segmentation checkpoints are distributed in this release.

## Bundled source

Keep the modified DINOv3 and Depth Anything V2 source supplied here.
Replacing it with upstream source removes project-specific changes.
