# Third-party notices

Retain original copyright headers, license texts, and attribution notices.
The root MIT license does not replace component-specific licenses.

| Component | Bundled location | License information |
| --- | --- | --- |
| DFormer-derived project code | Project root and supporting modules | Root LICENSE; copyright 2023 VCIP-RGBD |
| DINOv3 | models/encoders/dinov3-main | Bundled LICENSE.md |
| Depth Anything V2 source | models/encoders/Depth-Anything-V2 | Bundled LICENSE; Apache 2.0 |
| MMSegmentation | mmseg | Bundled LICENSE; Apache 2.0 |

## Sources

- https://github.com/VCIP-RGBD/DFormer
- https://github.com/facebookresearch/dinov3
- https://github.com/DepthAnything/Depth-Anything-V2
- https://github.com/open-mmlab/mmsegmentation

## Local modifications

See LOCAL_CHANGES.md in the bundled DINOv3 and Depth Anything V2
directories for the modifications identified during release preparation.

The bundled mmseg/version.py reports 0.29.1.
Its MMCV compatibility assertion has been commented out locally.
Some decoder implementations import mmseg.ops.resize.
Do not replace bundled packages with arbitrary upstream versions.

The deformable-attention extension also contains Meta, SenseTime, and
Deformable DETR attribution headers; retain those embedded notices.

Exact upstream revisions and the complete historical modification list
have not been established. This is not a complete provenance audit.

## Weights and datasets

These are obtained separately and are not included.
Source-code licenses do not replace model-weight or dataset terms.
The Depth Anything V2 Base weights are published under CC-BY-NC-4.0.
See docs/WEIGHTS.md.
