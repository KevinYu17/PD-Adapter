# Settings recovered from a priority candidate training log.
# Historical source implementation and accuracy are not yet revalidated.
# Source run: NYUDepthv2_dinov3_vits16plus_adapter_20251114-010015
import os
import time
import numpy as np
from easydict import EasyDict

C = EasyDict()
config = C
C.seed = 3407
C.dataset_name = 'NYUDepthv2'
C.root_dir = 'datasets'
C.dataset_path = 'datasets/NYUDepthv2'
C.rgb_root_folder = 'datasets/NYUDepthv2/RGB'
C.rgb_format = '.jpg'
C.gt_root_folder = 'datasets/NYUDepthv2/Label'
C.gt_format = '.png'
C.gt_transform = True
C.x_root_folder = 'datasets/NYUDepthv2/Depth'
C.x_format = '.png'
C.x_is_single_channel = True
C.train_source = 'datasets/NYUDepthv2/train.txt'
C.eval_source = 'datasets/NYUDepthv2/test.txt'
C.is_test = True
C.num_train_imgs = 795
C.num_eval_imgs = 654
C.image_height = 480
C.image_width = 640
C.background = 255
C.pretrained_model = ''
C.aux_rate = 0.0
C.fix_bias = True
C.bn_eps = 0.001
C.bn_momentum = 0.1
C.drop_path_rate = 0.25
C.lr_power = 0.9
C.momentum = 0.9
C.eval_iter = 25
C.eval_stride_rate = 0.6666666666666666
C.pad = False
C.backbone = 'dinov3_vits16plus_adapter'
C.decoder = 'fpn'
C.decoder_embed_dim = 256
C.batch_size = 8
C.lr = 5e-05
C.nepochs = 300
C.num_classes = 40
C.optimizer = 'AdamW'
C.weight_decay = 0.001
C.warm_up_epoch = 10
C.eval_crop_size = [480, 640]
C.eval_flip = True
C.eval_scale_array = [1]
C.checkpoint_start_epoch = 100
C.checkpoint_step = 25
C.train_scale_array = [0.5, 0.75, 1, 1.25, 1.5, 1.75]
C.num_workers = 2
C.class_names = ['wall', 'floor', 'cabinet', 'bed', 'chair', 'sofa', 'table', 'door', 'window', 'bookshelf', 'picture', 'counter', 'blinds', 'desk', 'shelves', 'curtain', 'dresser', 'pillow', 'mirror', 'floor mat', 'clothes', 'ceiling', 'books', 'refridgerator', 'television', 'paper', 'towel', 'shower curtain', 'box', 'whiteboard', 'person', 'night stand', 'toilet', 'sink', 'lamp', 'bathtub', 'bag', 'otherstructure', 'otherfurniture', 'otherprop']

C.norm_mean = np.array([0.485, 0.456, 0.406])
C.norm_std = np.array([0.229, 0.224, 0.225])
C.abs_dir = os.path.realpath(".")
C.niters_per_epoch = C.num_train_imgs // C.batch_size + 1

_stamp = time.strftime("%Y%m%d-%H%M%S")
C.log_dir = os.path.abspath("checkpoints/nyuv2_s_" + _stamp)
C.log_dir_link = C.log_dir
C.tb_dir = os.path.join(C.log_dir, "tb")
C.checkpoint_dir = os.path.join(C.log_dir, "checkpoint")
C.log_file = os.path.join(C.log_dir, "train.log")
C.link_log_file = os.path.join(C.log_dir, "log_last.log")
C.val_log_file = os.path.join(C.log_dir, "val.log")
C.link_val_log_file = os.path.join(C.log_dir, "val_last.log")
os.makedirs(C.log_dir, exist_ok=True)

# External dataset root
_data_root = os.environ.get("PD_ADAPTER_DATA_ROOT")
if _data_root:
    _old_root = C.root_dir
    C.root_dir = os.path.abspath(os.path.expanduser(_data_root))
    for _key in (
        "dataset_path", "rgb_root_folder", "gt_root_folder",
        "x_root_folder", "train_source", "eval_source",
    ):
        C[_key] = os.path.join(
            C.root_dir, os.path.relpath(C[_key], _old_root)
        )
