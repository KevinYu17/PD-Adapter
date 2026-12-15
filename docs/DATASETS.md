# Datasets

## Supported configurations

Use local_configs/pd_adapter/:
- NYUv2: 40 classes; 795 training and 654 validation images.
- SUNRGB-D: 37 classes; 5285 training and 5050 validation images.

## Original providers

- NYUv2: https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html
- SUNRGB-D: https://rgbd.cs.princeton.edu/

Obtain the datasets separately and follow their providers' terms.
The repository does not include dataset contents.

## Expected prepared layout

| Dataset directory | RGB | Labels | Depth | Split lists |
| --- | --- | --- | --- | --- |
| NYUDepthv2 | RGB/*.jpg | Label/*.png | Depth/*.png | train.txt, test.txt |
| SUNRGBD | RGB/*.jpg | labels/*.png | Depth/*.png | train.txt, test.txt |

Set the parent directory with:

    export PD_ADAPTER_DATA_ROOT=/path/to/datasets

Run the entry scripts from the repository root.

## Loader behavior

The current loader reads depth files even though PD-Adapter predicts its
pseudo-depth features from RGB. Keep those files for compatibility.
Labels are converted by subtracting one; stored zero labels become the
ignore value 255 with the current uint8 loader.

NYUv2 validation images retain 480x640 resolution.
SUNRGB-D images and labels are resized to 480x480.
The existing color preprocessing has been preserved.

Keep split lists compatible with RGBXDataset.get_path:
for these datasets, it extracts the second slash-separated component.
A bare filename without a slash is not supported by the current parser.

## Verification limits

Two validation samples from each dataset passed shape and label-range
checks on the workstation. This is not a complete dataset audit.
A complete raw-download-to-prepared-layout conversion recipe is not
included; the existing prepared datasets were used for these checks.
