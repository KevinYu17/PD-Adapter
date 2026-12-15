# Training and evaluation

Status: entry scripts have been prepared; end-to-end training and
checkpoint evaluation have not yet been validated.

Activate the Python environment before running either script.
Set PD_ADAPTER_DATA_ROOT to the parent of NYUDepthv2 and SUNRGBD.

Available variants:
nyuv2_s, nyuv2_b, nyuv2_l, sunrgbd_s, sunrgbd_b, sunrgbd_l.

Training example:
CUDA_VISIBLE_DEVICES=0,1,2,3 GPUS=4 bash run_train.sh nyuv2_b

Evaluation example:
CUDA_VISIBLE_DEVICES=0 bash run_eval.sh nyuv2_b /path/to/checkpoint.pth

Evaluation requires a trained segmentation checkpoint.
Third-party pretrained weights must also be obtained separately.
Current evaluation uses strict=False when loading the checkpoint;
review missing and unexpected keys before interpreting results.

These scripts target within-dataset, single-scale validation.
Paper accuracy has not been re-evaluated.
