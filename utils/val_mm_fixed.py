from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap
import pathlib
import matplotlib as mpl
import torch
import argparse
import yaml
import math
import os
import time
from pathlib import Path
from tqdm import tqdm
from tabulate import tabulate
from torch.utils.data import DataLoader
from torch.nn import functional as F
import numpy as np
from pytorch_grad_cam import GradCAM, AblationCAM
from pytorch_grad_cam.utils.model_targets import SemanticSegmentationTarget
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.ablation_layer import AblationLayerVit # 是什么作用？


# from semseg.models import *
# from semseg.datasets import *
# from semseg.augmentations_mm import get_val_augmentation
from utils.metrics_new import Metrics

# from semseg.utils.utils import setup_cudnn
from math import ceil
import numpy as np
from torch.utils.data import DistributedSampler, RandomSampler
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import cv2

# from semseg.utils.utils import fix_seeds, setup_cudnn, cleanup_ddp, setup_ddp, get_logger, cal_flops, print_iou


# def pad_image(img, target_size):
#     rows_to_pad = max(target_size[0] - img.shape[2], 0)
#     cols_to_pad = max(target_size[1] - img.shape[3], 0)
#     padded_img = F.pad(img, (0, cols_to_pad, 0, rows_to_pad), "constant", 0)
#     return padded_img


# @torch.no_grad()
# def sliding_predict(model, image, num_classes, flip=True):
#     image_size = image[0].shape
#     tile_size = (int(ceil(image_size[2] * 1)), int(ceil(image_size[3] * 1)))
#     overlap = 1 / 3

#     stride = ceil(tile_size[0] * (1 - overlap))

#     num_rows = int(ceil((image_size[2] - tile_size[0]) / stride) + 1)
#     num_cols = int(ceil((image_size[3] - tile_size[1]) / stride) + 1)
#     total_predictions = torch.zeros(
#         (num_classes, image_size[2], image_size[3]), device=torch.device("cuda")
#     )
#     count_predictions = torch.zeros(
#         (image_size[2], image_size[3]), device=torch.device("cuda")
#     )
#     tile_counter = 0

#     for row in range(num_rows):
#         for col in range(num_cols):
#             x_min, y_min = int(col * stride), int(row * stride)
#             x_max = min(x_min + tile_size[1], image_size[3])
#             y_max = min(y_min + tile_size[0], image_size[2])

#             img = [modal[:, :, y_min:y_max, x_min:x_max] for modal in image]
#             padded_img = [pad_image(modal, tile_size) for modal in img]
#             tile_counter += 1
#             # print(padded_img[0].shape,padded_img[1].shape)
#             padded_prediction = model(padded_img[0], padded_img[1])
#             if flip:
#                 fliped_img = [padded_modal.flip(-1) for padded_modal in padded_img]
#                 fliped_predictions = model(fliped_img[0], fliped_img[1])
#                 padded_prediction += fliped_predictions.flip(-1)
#             predictions = padded_prediction[:, :, : img[0].shape[2], : img[0].shape[3]]
#             count_predictions[y_min:y_max, x_min:x_max] += 1
#             total_predictions[:, y_min:y_max, x_min:x_max] += predictions.squeeze(0)

#     return total_predictions.unsqueeze(0)


@torch.no_grad()
def evaluate(model, dataloader, config, device, engine, save_dir=None, sliding=False):
    print("Evaluating...")
    model.eval()
    n_classes = config.num_classes
    metrics = Metrics(n_classes, config.background, device)

    if save_dir is not None:
        # 定义要提取特征的目标层
        target_layers = [
            # 可以添加任意多层，例如：
            # "backbone.blocks.2.norm1",
            # "backbone.blocks.2.norm2",
            # "backbone.blocks.2.attn",
            # "backbone.blocks.2.mlp",
            # "backbone.blocks.0",
            # "backbone.blocks.1",
            # "backbone.blocks.2",
            # "backbone.blocks.3",
            # "backbone.blocks.4",
            # "backbone.blocks.5",
            # "backbone.blocks.6",
            # "backbone.blocks.7",
            # "backbone.blocks.8",
            # "backbone.blocks.9",
            # "backbone.blocks.10",
            # "backbone.blocks.11",
            # "backbone.blocks.11.ls2",
            # "backbone.norm",
            # "backbone.head",

            # "backbone.backbone.blocks.11.attn.qkv",
            # "depth_estimator.depth_head.scratch.output_conv2.4",

            # "decode_head.predictor.transformer_self_attention_layers.8.self_attn",
            # "decode_head.predictor.transformer_self_attention_layers.8.self_attn.out_proj",
            # "decode_head.predictor.transformer_self_attention_layers.8.norm",
            # "decode_head.predictor.transformer_self_attention_layers.8.dropout",

            # "decode_head.predictor.transformer_cross_attention_layers.8.multihead_attn",
            # "decode_head.predictor.transformer_cross_attention_layers.8.multihead_attn.out_proj",
            # "decode_head.predictor.transformer_cross_attention_layers.8.norm",
            # "decode_head.predictor.transformer_cross_attention_layers.8.dropout",

            # "decode_head.predictor.transformer_ffn_layers.8.linear1",
            # "decode_head.predictor.transformer_ffn_layers.8.dropout",
            # "decode_head.predictor.transformer_ffn_layers.8.linear2",
            # "decode_head.predictor.transformer_ffn_layers.8.norm",

            "backbone.spm.stem.8",
            "backbone.spm.fc1",
            "backbone.spm.fc2",
            # "backbone.spm.fc3",
            # "backbone.spm.fc4",
            "backbone.norm1",
            "backbone.norm2",
            # "backbone.norm3",
            # "backbone.norm4",
        


        ]
        # 注册钩子
        hooks = register_hooks(model, target_layers)

    for idx, minibatch in enumerate(dataloader):
        # 每张图片处理前清空特征字典
        if 'features' in globals():
            globals()['features'].clear()
            
        if ((idx + 1) % int(len(dataloader) * 0.5) == 0 or idx == 0) and (
            (engine.distributed and (engine.local_rank == 0)) or (not engine.distributed)
        ):
            print(f"Validation Iter: {idx + 1} / {len(dataloader)}")
        images = minibatch["data"]
        labels = minibatch["label"]
        modal_xs = minibatch["modal_x"]
        if len(images.shape) == 3:
            images = images.unsqueeze(0)
        if len(modal_xs.shape) == 3:
            modal_xs = modal_xs.unsqueeze(0)
        if len(labels.shape) == 2:
            labels = labels.unsqueeze(0)
        # print(images.shape,labels.shape)
        images = [images.to(device), modal_xs.to(device)]
        labels = labels.to(device)
        if sliding:
            preds = slide_inference(model, images, modal_xs, config).softmax(dim=1)
        else:
            preds = model(images[0], images[1])
            # preds, all_pred_masks = model(images[0], images[1])
            print("--------------------------------------------------")
            preds = preds.softmax(dim=1)
        # print(preds.shape,labels.shape)
        B, H, W = labels.shape
        metrics.update(preds, labels)
        # for i in range(B):
        #     metrics.update(preds[i].unsqueeze(0), labels[i].unsqueeze(0))
        # metrics.update(preds, labels)

        if save_dir is not None:
            palette = [
                [128, 64, 128],
                [244, 35, 232],
                [70, 70, 70],
                [102, 102, 156],
                [190, 153, 153],
                [153, 153, 153],
                [250, 170, 30],
                [220, 220, 0],
                [107, 142, 35],
                [152, 251, 152],
                [70, 130, 180],
                [220, 20, 60],
                [255, 0, 0],
                [0, 0, 142],
                [0, 0, 70],
                [0, 60, 100],
                [0, 80, 100],
                [0, 0, 230],
                [119, 11, 32],
            ]
            palette = np.array(palette, dtype=np.uint8)
            cmap = ListedColormap(palette)
            names = minibatch["fn"][0].replace(".jpg", "").replace(".png", "").replace("datasets/", "")
            # print(names)
            save_name = save_dir + "/" + names + "_pred.png"
            pathlib.Path(save_name).parent.mkdir(parents=True, exist_ok=True)
            preds = preds.argmax(dim=1).cpu().squeeze().numpy().astype(np.uint8)
            print(preds[:20,:20])
            if config.dataset_name in ["KITTI-360", "EventScape"]:
                preds = palette[preds]
                plt.imsave(save_name, preds)
            elif config.dataset_name in ["NYUDepthv2", "SUNRGBD"]:
                palette = np.load("./utils/nyucmap.npy")
                preds = palette[preds]
                plt.imsave(save_name, preds)
            elif config.dataset_name in ["MFNet"]:
                palette = np.array(
                    [
                        [0, 0, 0],
                        [64, 0, 128],
                        [64, 64, 0],
                        [0, 128, 192],
                        [0, 0, 192],
                        [128, 128, 0],
                        [64, 64, 128],
                        [192, 128, 128],
                        [192, 64, 0],
                    ],
                    dtype=np.uint8,
                )
                preds = palette[preds]
                plt.imsave(save_name, preds)
            else:
                assert 1 == 2
                
            # 保存所有层级的mask
            if 'all_pred_masks' in locals() and all_pred_masks is not None:
                from utils.visualize_predictions import visualize_all_pred_masks
                visualize_all_pred_masks(all_pred_masks, minibatch, config, save_dir)
                
            # 可视化特征图（如果有）
            if 'features' in globals() and len(globals()['features']) > 0:
                # 创建特征图保存目录，确保完整路径存在
                feature_dir = os.path.join(save_dir, "features")
                os.makedirs(feature_dir, exist_ok=True)
                
                # 获取原始图像
                orig_img = images[0][0].cpu()
                
                # 处理原图 - 转换为numpy并反归一化
                img_np = orig_img.permute(1, 2, 0).numpy()  # CHW -> HWH
                mean = np.array([0.485, 0.456, 0.406])
                std = np.array([0.229, 0.224, 0.225])
                img_np = img_np * std + mean
                img_np = np.clip(img_np, 0, 1)
                
                # 动态计算布局：原图 + 分割结果 + 标签 + 特征图
                n_features = len(globals()['features'])
                total_plots = 3 + n_features  # 原图 + 分割结果 + 标签 + 特征图数量
                
                # 计算最优的行列数
                cols = min(4, total_plots)  # 最多4列
                rows = math.ceil(total_plots / cols)
                
                plt.figure(figsize=(5*cols, 4*rows))
                
                # 显示原图
                plt.subplot(rows, cols, 1)
                plt.imshow(img_np)
                plt.title("Original Image", fontsize=12)
                plt.axis('off')
                
                # 显示分割结果
                plt.subplot(rows, cols, 2)
                plt.imshow(preds)
                plt.title("Prediction", fontsize=12)
                plt.axis('off')
                
                # 显示标签（Ground Truth）
                plt.subplot(rows, cols, 3)
                label_img = labels[0].cpu().numpy().astype(np.uint8)
                # 使用相同的调色板显示标签
                if config.dataset_name in ["NYUDepthv2", "SUNRGBD"]:
                    palette = np.load("./utils/nyucmap.npy")
                    label_colored = palette[label_img]
                    print(label_colored.shape)
                    print(label_img[:20,:20])
                    plt.imshow(label_colored)
                else:
                    plt.imshow(label_img, cmap='tab20')
                plt.title("Ground Truth", fontsize=12)
                plt.axis('off')
                
                # 显示所有捕获的特征图
                subplot_idx = 4
                for i, (name, feat) in enumerate(globals()['features'].items()):
                    plt.subplot(rows, cols, subplot_idx)
                    # print(name, feat.shape)
                    # 处理特征图，取通道平均
                    # 首先处理batch维度，确保没有batch维度
                    if feat.dim() == 4 and feat.size(0) == 1:  # [1, C, H, W]
                        feat = feat.squeeze(0)  # 移除batch维度 -> [C, H, W]
                    elif feat.dim() == 3 and feat.size(0) == 1:  # [1, L, C] or [1, H, W]
                        feat = feat.squeeze(0)  # 移除batch维度 -> [L, C] or [H, W]
                    elif feat.dim() == 2 and feat.size(0) == 1:  # [1, C]
                        feat = feat.squeeze(0)  # 移除batch维度 -> [C]
                    
                    # 现在处理没有batch维度的特征
                    if feat.dim() == 3:
                        feature = feat.mean(dim=0).cpu().numpy()
                        # # 检查是否为Transformer形式的特征 [L,c,d] 或 [C,H,W]
                        # if 'attn' in name or 'mlp' in name or 'norm' in name or 'blocks' in name:
                        #     # Transformer形式特征，需要特殊处理
                        #     try:
                        #         # 如果是[L,c,d]形式，先取最后一个维度的平均
                        #         if feat.size(2) > 1:
                        #             feat = feat.mean(dim=2)  # [L,c]
                                
                        #         # 将[L,c]形式的特征重新组织为可视化的形式
                        #         L = feat.size(0)
                        #         c = feat.size(1)
                        #         # 计算近似的网格尺寸
                        #         grid_size = int(math.sqrt(L))
                        #         # 如果L不是完全平方数，调整grid_size
                        #         while L % grid_size != 0 and grid_size > 1:
                        #             grid_size -= 1
                        #         h = grid_size
                        #         w = L // grid_size
                                
                        #         # 重塑为[c,h,w]形式
                        #         feat_reshaped = feat.transpose(0, 1).reshape(c, h, w)
                        #         # 取通道平均得到2D特征图
                        #         feature = feat_reshaped.mean(dim=0).cpu().numpy()
                        #     except Exception as e:
                        #         print(f"特征可视化错误 ({name}): {e}")
                        #         print(f"特征形状: {feat.shape}")
                        #         # 如果重塑失败，简单地将特征展平并重塑为方形
                        #         try:
                        #             # 尝试对第二个维度取平均
                        #             if feat.dim() > 1:
                        #                 flat_feat = feat.mean(dim=1)  # [L]
                        #             else:
                        #                 flat_feat = feat  # 已经是1D
                                    
                        #             # 创建方形可视化
                        #             side = int(math.ceil(math.sqrt(flat_feat.numel())))
                        #             padded = torch.zeros(side*side, device=flat_feat.device)
                        #             padded[:flat_feat.numel()] = flat_feat.reshape(-1)
                        #             feature = padded.reshape(side, side).cpu().numpy()
                        #         except Exception as e2:
                        #             print(f"备用可视化也失败 ({name}): {e2}")
                        #             # 创建一个占位图像
                        #             feature = np.ones((64, 64))
                        # else:
                        #     # 常规3D特征 [C,H,W]
                        #     feature = feat.mean(dim=0).cpu().numpy()
                    elif feat.dim() == 2:
                        # 可能是 [H,W] 或 [L,C]
                        if 'attn' in name or 'mlp' in name or 'norm' in name or 'blocks' in name:
                            if 'attn.qkv' in name:
                                height, width = 30, 40
                                qkv = feat.unsqueeze(0)
                                qkv = qkv.reshape(1, 1205 , 3, 6, 384 // 6)
                                q, k, v = torch.unbind(qkv, 2)
                                q, k, v = [t.transpose(1, 2) for t in [q, k, v]]  # q, k ,v torch.Size([1, 6, 1205, 64]) torch.Size([1, 6, 1205, 64]) torch.Size([1, 6, 1205, 64])
                                q, k, v = q[..., 5:, :], k[..., 5:, :], v[..., 5:, :]
                                scale = 64**-0.5
                                attn = (q @ k.transpose(-2, -1)) * scale
                                attn = attn.softmax(dim=-1)
                                attn_weights = attn.detach()  # 保存注意力权重
        
                                idx_i, idx_j = 24, 15
                                x = attn[..., width * idx_i + idx_j, :]
                                # x = attn @ v
                                x = x.squeeze(0)
                                features = []
                                # 获取原始图像
                                orig_img = images[0][0].cpu()
                                
                                # 处理原图 - 转换为numpy并反归一化
                                img_np = orig_img.permute(1, 2, 0).numpy()  # CHW -> HWH
                                mean = np.array([0.485, 0.456, 0.406])
                                std = np.array([0.229, 0.224, 0.225])
                                img_np = img_np * std + mean
                                img_np = np.clip(img_np, 0, 1)  # 确保值在[0,1]范围内
                                
                                # 计算resize后的坐标位置
                                # 原始特征图尺寸为[30, 40]，resize到[640, 480]
                                # stride为16，所以坐标需要相应缩放
                                point_x = idx_j * (640 // width)  # idx_j对应宽度方向
                                point_y = idx_i * (480 // height)  # idx_i对应高度方向
                                
                                for head_idx in range(6):
                                    head_feat = x[head_idx].reshape(height, width, -1)  # [30, 40, 64]
                                    head_flat_feat = head_feat.to(torch.float32).cpu().numpy()
                                    # head_flat_feat = head_feat.mean(dim=2).cpu().numpy()  # [30, 40]
                                    head_feature = cv2.resize(head_flat_feat, (640, 480))

                                    # 归一化特征图
                                    head_feature = (head_feature - head_feature.min()) / (head_feature.max() - head_feature.min() + 1e-8)
                                    
                                    # 创建热力图
                                    heatmap = cv2.applyColorMap(np.uint8(255 * head_feature), cv2.COLORMAP_JET)
                                    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB) / 255.0
                                    
                                    # 将热力图叠加到原图上
                                    alpha = 0.8  # 透明度
                                    overlaid_img = img_np.copy()
                                    for c in range(3):
                                        overlaid_img[:, :, c] = img_np[:, :, c] * (1 - alpha) + heatmap[:, :, c] * alpha
                                    
                                    # 保存叠加后的图像
                                    fig = plt.figure(figsize=(10, 8))
                                    plt.imshow(overlaid_img)
                                    
                                    # 在图像上标记坐标点
                                    plt.plot(point_x, point_y, 'o', color='red', markersize=10)
                                    
                                    plt.title(f"Attention Head {head_idx}")
                                    plt.axis('off')
                                    index = minibatch["fn"][0].replace(".jpg", "").replace(".png", "").replace("datasets/", "").replace("NYUDepthv2/RGB/", "")
                                    plt.savefig(os.path.join(feature_dir, f"{index}_qkv_feature_{head_idx}.png"), dpi=200, bbox_inches='tight')
                                    plt.close(fig)
                                    
                                    # 保存原始特征用于其他处理
                                    features.append(head_feature)
                                    
                                # 将所有头的特征堆叠在一起
                                feature_single = np.stack(features, axis=2)  # [640, 480, 6]
                                feature = feature_single.reshape(480*6, 640)  # [640, 480, 6]
                                # print(feature.shape)
                            else:
                                # 可能是Transformer特征 [L,C]
                                # 取通道平均
                                height, width = 30, 40
                                feat = feat[5:, :].reshape(height, width, feat.size(-1))
                                flat_feat = feat.mean(dim=2).cpu().numpy()
                                # feature = flat_feat
                                feature = cv2.resize(flat_feat, (640, 480))
                          
                        else:
                            # 可能是空间特征 [H,W]
                            feature = feat.cpu().numpy()
                    elif feat.dim() == 4:
                        # 标准的[B,C,H,W]格式，但B>1
                        feature = feat[0].mean(dim=0).cpu().numpy()
                    else:
                        # 处理其他维度的情况
                        try:
                            if feat.dim() > 4:
                                # 高维特征，尝试重塑为4D
                                feat = feat.reshape(feat.size(0), -1, feat.size(-2), feat.size(-1))
                                feature = feat[0].mean(dim=0).cpu().numpy()
                            elif feat.dim() == 1:
                                # 处理1D特征
                                side = int(math.ceil(math.sqrt(feat.numel())))
                                padded = torch.zeros(side*side, device=feat.device)
                                padded[:feat.numel()] = feat.reshape(-1)
                                feature = padded.reshape(side, side).cpu().numpy()
                            else:
                                # 无法处理的情况，创建一个占位图像
                                print(f"未知特征维度 ({name}): {feat.dim()}, 形状: {feat.shape}")
                                feature = np.ones((64, 64))
                        except Exception as e:
                            print(f"特征处理错误 ({name}): {e}")
                            feature = np.ones((64, 64))
                    
                    # 归一化特征图以便可视化
                    if 'depth_estimator' in name:
                        # 中心裁剪，去除周围一圈像素
                        h, w = feature.shape
                        crop_h, crop_w = int(h * 0.9), int(w * 0.9)  # 裁剪掉10%的边缘
                        start_h, start_w = (h - crop_h) // 2, (w - crop_w) // 2
                        feature = feature[start_h:start_h+crop_h, start_w:start_w+crop_w]
                        # resize回原始大小
                        feature = cv2.resize(feature, (w, h))
                        # 归一化
                        feature = (feature - feature.min()) / (feature.max() - feature.min() + 1e-8)
                    else:
                        feature = (feature - feature.min()) / (feature.max() - feature.min() + 1e-8)
                    
                    # 选择合适的颜色映射
                    cmap = 'plasma' if 'depth' in name.lower() else 'jet'
                    
                    plt.imshow(feature, cmap=cmap)
                    # 使用简化的名称作为标题
                    short_name = name.split('.')[-1] if '.' in name else name
                    plt.title(f"F: {name}", fontsize=12)
                    plt.axis('off')
                    
                    subplot_idx += 1
                
                # 保存图像
                plt.tight_layout()
                index = minibatch["fn"][0].replace(".jpg", "").replace(".png", "").replace("datasets/", "").replace("NYUDepthv2/RGB/", "")
                plt.savefig(os.path.join(feature_dir, f"{index}_features.png"), dpi=200, bbox_inches='tight')
                plt.close()

    # ious, miou = metrics.compute_iou()
    # acc, macc = metrics.compute_pixel_acc()
    # f1, mf1 = metrics.compute_f1()
    if engine.distributed:
        all_metrics = [None for _ in range(engine.world_size)]
        # all_predictions = Metrics(n_classes, config.background, device)
        torch.distributed.all_gather_object(all_metrics, metrics)  # list of lists
    else:
        all_metrics = metrics
    return all_metrics


def slide_inference(model, imgs, modal_xs, config):
    """Inference by sliding-window with overlap.

    If h_crop > h_img or w_crop > w_img, the small patch will be used to
    decode without padding.

    Args:
        inputs (tensor): the tensor should have a shape NxCxHxW,
            which contains all images in the batch.
        batch_img_metas (List[dict]): List of image metainfo where each may
            also contain: 'img_shape', 'scale_factor', 'flip', 'img_path',
            'ori_shape', and 'pad_shape'.
            For details on the values of these keys see
            `mmseg/datasets/pipelines/formatting.py:PackSegInputs`.

    Returns:
        Tensor: The segmentation results, seg_logits from model of each
            input image.
    """

    h_crop, w_crop = config.eval_crop_size

    # new add:
    if h_crop > imgs.shape[-2] or w_crop > imgs.shape[-1]:
        imgs = F.interpolate(imgs, size=(h_crop, w_crop), mode="bilinear", align_corners=True)
        modal_xs = F.interpolate(modal_xs, size=(h_crop, w_crop), mode="bilinear", align_corners=True)

    h_stride, w_stride = [
        int(config.eval_stride_rate * config.eval_crop_size[0]),
        int(config.eval_stride_rate * config.eval_crop_size[1]),
    ]
    batch_size, _, h_img, w_img = imgs.shape
    assert imgs.shape[-2:] == modal_xs.shape[-2:]
    out_channels = config.num_classes
    h_grids = max(h_img - h_crop + h_stride - 1, 0) // h_stride + 1
    w_grids = max(w_img - w_crop + w_stride - 1, 0) // w_stride + 1
    preds = imgs.new_zeros((batch_size, out_channels, h_img, w_img))
    count_mat = imgs.new_zeros((batch_size, 1, h_img, w_img))
    for h_idx in range(h_grids):
        for w_idx in range(w_grids):
            y1 = h_idx * h_stride
            x1 = w_idx * w_stride
            y2 = min(y1 + h_crop, h_img)
            x2 = min(x1 + w_crop, w_img)
            y1 = max(y2 - h_crop, 0)
            x1 = max(x2 - w_crop, 0)
            crop_img = imgs[:, :, y1:y2, x1:x2]
            crop_modal_xs = modal_xs[:, :, y1:y2, x1:x2]
            # the output of encode_decode is seg logits tensor map
            # with shape [N, C, H, W]
            crop_seg_logit = model(crop_img, crop_modal_xs)
            preds += F.pad(
                crop_seg_logit,
                (int(x1), int(preds.shape[3] - x2), int(y1), int(preds.shape[2] - y2)),
            )

            count_mat[:, :, y1:y2, x1:x2] += 1
    assert (count_mat == 0).sum() == 0
    seg_logits = preds / count_mat

    return seg_logits


# 为每个层创建一个特定的钩子函数
def get_feature_hook(name):
    def hook_fn(module, input, output):
        if 'features' in globals():
            globals()['features'][name] = output.detach()
    return hook_fn


# 在模型加载后、推理前添加钩子
def register_hooks(model, target_layers):
    # 对于DDP模型，需要访问.module属性
    if isinstance(model, torch.nn.parallel.DistributedDataParallel):
        base_model = model.module
    else:
        base_model = model
    
    # 初始化全局特征字典
    global features
    features = {}
    
    # 存储钩子句柄以便后续移除
    hooks = []
    
    # 为目标层注册钩子
    found_layers = set()
    for name, layer in base_model.named_modules():
        print(name)
        if name in target_layers:
            found_layers.add(name)
            print(f"注册钩子到层: {name}")
            hook = layer.register_forward_hook(get_feature_hook(name))
            hooks.append(hook)
    
    # 提示未找到的层
    not_found = set(target_layers) - found_layers
    if not_found:
        print(f"警告: 以下层未找到: {not_found}")
    
    return hooks

def reshape_transform(tensor, height=30, width=40):
    print(tensor.shape)
    result = tensor[:, 5:  , :].reshape(tensor.size(0),
        height, width, tensor.size(2))

    # Bring the channels to the first dimension,
    # like in CNNs.
    result = result.transpose(2, 3).transpose(1, 2)
    return result

    
def generate_gradcam_visualization(model, images, labels, scaled_logits, config, target_layers, save_dir, minibatch):
    """使用 Grad-CAM 生成特征图可视化"""
    model.train()
    # 创建特征图保存目录
    feature_dir = os.path.join(save_dir, "features")
    os.makedirs(feature_dir, exist_ok=True)
    
    # 获取原始图像
    orig_img = images[0][0].cpu()
    
    # 处理原图 - 转换为numpy并反归一化
    img_np = orig_img.permute(1, 2, 0).numpy()  # CHW -> HWH
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img_np = img_np * std + mean
    img_np = np.clip(img_np, 0, 1)
    
    # 为每个目标层生成 Grad-CAM
    gradcam_results = {}
    
    # 对于DDP模型，需要访问.module属性
    if isinstance(model, torch.nn.parallel.DistributedDataParallel):
        base_model = model.module
    else:
        base_model = model
    
    # 为每个目标层生成 Grad-CAM
    for layer_name in target_layers:
        # 找到对应的层
        target_layer = None
        for name, module in base_model.named_modules():
            if name == layer_name:
                target_layer = module
                break
        
        if target_layer is None:
            print(f"Layer {layer_name} not found, skipping...")
            continue
        
        # 创建 Grad-CAM 实例
        # 对于Transformer层，使用reshape_transform
        if 'blocks' in layer_name or 'norm' in layer_name or 'attn' in layer_name:
            cam = GradCAM(model=base_model, target_layers=[target_layer], reshape_transform=reshape_transform)
        else:
            cam = GradCAM(model=base_model, target_layers=[target_layer])
        
        # # 定义目标（这里我们使用预测的主要类别和掩码）
        # pred_mask = scaled_logits.argmax(dim=1)[0].detach().cpu().numpy()  # [H, W]
        
        # # 找出掩码中最常见的类别（忽略背景类0）
        # unique_classes, counts = np.unique(pred_mask, return_counts=True)
        # if len(unique_classes) > 1 and unique_classes[0] == 0:  # 如果有背景类
        #     # 移除背景类
        #     non_bg_indices = unique_classes != 0
        #     unique_classes = unique_classes[non_bg_indices]
        #     counts = counts[non_bg_indices]
        
        # if len(unique_classes) == 0:  # 如果只有背景类
        #     class_idx = 0
        # else:
        #     # 选择最常见的非背景类
        #     class_idx = unique_classes[counts.argmax()]
        
        # # 创建二值掩码，标记预测为该类别的区域
        # mask_float = np.float32(pred_mask == class_idx)
        
        # targets = [SemanticSegmentationTarget(class_idx, mask_float)]
        targets = None

        # 生成 CAM
        grayscale_cam = cam(input_tensor=images[0], targets=targets)
        
        # grayscale_cam 的形状是 [batch_size, height, width]
        grayscale_cam = grayscale_cam[0, :]  # 取第一个样本
        
        # 调整 CAM 大小以匹配原图
        if grayscale_cam.shape != img_np.shape[:2]:
            grayscale_cam = np.resize(grayscale_cam, img_np.shape[:2])
        
        # 存储结果
        gradcam_results[layer_name] = grayscale_cam
        
        # 清理 CAM 对象以释放内存
        del cam
    
    # 如果没有成功生成任何 Grad-CAM，直接返回
    if not gradcam_results:
        print("No Grad-CAM results generated, skipping visualization...")
        return
    
    # 动态计算布局：原图 + 分割结果 + 标签 + Grad-CAM 结果
    n_gradcams = len(gradcam_results)
    total_plots = 3 + n_gradcams  # 原图 + 分割结果 + 标签 + Grad-CAM数量
    
    # 计算最优的行列数
    cols = min(4, total_plots)  # 最多4列
    rows = math.ceil(total_plots / cols)
    
    plt.figure(figsize=(5*cols, 4*rows))
    
    # 显示原图
    plt.subplot(rows, cols, 1)
    plt.imshow(img_np)
    plt.title("Original Image", fontsize=10)
    plt.axis('off')
    
    # 显示分割结果
    preds = scaled_logits.argmax(dim=1).cpu().squeeze().numpy().astype(np.uint8)
    if config.dataset_name in ["NYUDepthv2", "SUNRGBD"]:
        palette = np.load("./utils/nyucmap.npy")
        preds_colored = palette[preds]
        plt.subplot(rows, cols, 2)
        plt.imshow(preds_colored)
    else:
        plt.subplot(rows, cols, 2)
        plt.imshow(preds, cmap='tab20')
    plt.title("Prediction", fontsize=10)
    plt.axis('off')
    
    # 显示标签（Ground Truth）
    plt.subplot(rows, cols, 3)
    label_img = labels[0].cpu().numpy().astype(np.uint8)
    # 使用相同的调色板显示标签
    if config.dataset_name in ["NYUDepthv2", "SUNRGBD"]:
        palette = np.load("./utils/nyucmap.npy")
        label_colored = palette[label_img]
        plt.imshow(label_colored)
    else:
        plt.imshow(label_img, cmap='tab20')
    plt.title("Ground Truth", fontsize=10)
    plt.axis('off')
    
    # 显示所有 Grad-CAM 结果
    subplot_idx = 4
    for layer_name, cam_result in gradcam_results.items():
        plt.subplot(rows, cols, subplot_idx)
        
        # 将 CAM 叠加在原图上
        visualization = show_cam_on_image(img_np, cam_result, use_rgb=True)
        plt.imshow(visualization)
        
        # 使用简化的层名作为标题
        short_name = layer_name.split('.')[-1] if '.' in layer_name else layer_name
        plt.title(f"CAM: {short_name}", fontsize=10)
        plt.axis('off')
        
        subplot_idx += 1
    
    # 保存图像
    plt.tight_layout()
    index = minibatch["fn"][0].replace(".jpg", "").replace(".png", "").replace("datasets/", "").replace("NYUDepthv2/RGB/", "")
    plt.savefig(os.path.join(feature_dir, f"{index}_gradcam.png"), dpi=200, bbox_inches='tight')
    plt.close()
        
    # except Exception as e:
    #     print(f"Error in Grad-CAM visualization: {e}")


# @torch.no_grad()
def evaluate_msf(
    model,
    dataloader,
    config,
    device,
    scales,
    flip,
    engine,
    save_dir=None,
    sliding=False,
):
    model.eval()

    n_classes = config.num_classes
    metrics = Metrics(n_classes, config.background, device)

    if save_dir is not None:
        # 定义要提取特征的目标层
        target_layers = [
            # 可以添加任意多层，例如：
            "backbone.blocks.2.norm1",

        ]
        # 注册钩子
        # hooks = register_hooks(model, target_layers)

    for idx, minibatch in enumerate(dataloader):
        # 每张图片处理前清空特征字典
        if 'features' in globals():
            globals()['features'].clear()

        if ((idx + 1) % int(len(dataloader) * 0.5) == 0 or idx == 0) and (
            (engine.distributed and (engine.local_rank == 0)) or (not engine.distributed)
        ):
            print(f"Validation Iter: {idx + 1} / {len(dataloader)}")
        images = minibatch["data"]
        labels = minibatch["label"]
        modal_xs = minibatch["modal_x"]
        # print(images.shape,labels.shape)
        images = [images.to(device), modal_xs.to(device)]
        labels = labels.to(device)
        B, H, W = labels.shape
        scaled_logits = torch.zeros(B, n_classes, H, W).to(device)

        for scale in scales:
            new_H, new_W = int(scale * H), int(scale * W)
            new_H, new_W = (
                int(math.ceil(new_H / 32)) * 32,
                int(math.ceil(new_W / 32)) * 32,
            )
            scaled_images = [
                F.interpolate(img, size=(new_H, new_W), mode="bilinear", align_corners=True) for img in images
            ]
            scaled_images = [scaled_img.to(device) for scaled_img in scaled_images]
            if sliding:
                logits = slide_inference(model, scaled_images[0], scaled_images[1], config)
            else:
                logits = model(scaled_images[0], scaled_images[1])
            logits = F.interpolate(logits, size=(H, W), mode="bilinear", align_corners=True)
            scaled_logits += logits.softmax(dim=1)

            if flip:
                scaled_images = [torch.flip(scaled_img, dims=(3,)) for scaled_img in scaled_images]
                if sliding:
                    logits = slide_inference(model, scaled_images[0], scaled_images[1], config)
                else:
                    logits = model(scaled_images[0], scaled_images[1])
                logits = torch.flip(logits, dims=(3,))
                logits = F.interpolate(logits, size=(H, W), mode="bilinear", align_corners=True)
                scaled_logits += logits.softmax(dim=1)

        if save_dir is not None:
            palette = [
                [128, 64, 128],
                [244, 35, 232],
                [70, 70, 70],
                [102, 102, 156],
                [190, 153, 153],
                [153, 153, 153],
                [250, 170, 30],
                [220, 220, 0],
                [107, 142, 35],
                [152, 251, 152],
                [70, 130, 180],
                [220, 20, 60],
                [255, 0, 0],
                [0, 0, 142],
                [0, 0, 70],
                [0, 60, 100],
                [0, 80, 100],
                [0, 0, 230],
                [119, 11, 32],
            ]
            palette = np.array(palette, dtype=np.uint8)
            cmap = ListedColormap(palette)
            names = minibatch["fn"][0].replace(".jpg", "").replace(".png", "").replace("datasets/", "")
            
            save_name = save_dir + "/" + names + "_pred.png"
            pathlib.Path(save_name).parent.mkdir(parents=True, exist_ok=True)
            preds = scaled_logits.argmax(dim=1).cpu().squeeze().numpy().astype(np.uint8)
            if config.dataset_name in ["KITTI-360", "EventScape"]:
                preds = palette[preds]
                plt.imsave(save_name, preds)
            elif config.dataset_name in ["NYUDepthv2", "SUNRGBD"]:
                palette = np.load("./utils/nyucmap.npy")
                preds = palette[preds]
                plt.imsave(save_name, preds)
            elif config.dataset_name in ["MFNet"]:
                palette = np.array(
                    [
                        [0, 0, 0],
                        [64, 0, 128],
                        [64, 64, 0],
                        [0, 128, 192],
                        [0, 0, 192],
                        [128, 128, 0],
                        [64, 64, 128],
                        [192, 128, 128],
                        [192, 64, 0],
                    ],
                    dtype=np.uint8,
                )
                preds = palette[preds]
                plt.imsave(save_name, preds)
            else:
                assert 1 == 2
                
            # 使用 Grad-CAM 生成特征图可视化
            if save_dir is not None and len(target_layers) > 0:
                generate_gradcam_visualization(model, images, labels, scaled_logits, config, target_layers, save_dir, minibatch)

        metrics.update(scaled_logits, labels)

    # ious, miou = metrics.compute_iou()
    # acc, macc = metrics.compute_pixel_acc()
    # f1, mf1 = metrics.compute_f1()
    if engine.distributed:
        all_metrics = [None for _ in range(engine.world_size)]
        # all_predictions = Metrics(n_classes, config.background, device)
        torch.distributed.all_gather_object(all_metrics, metrics)  # list of lists
    else:
        all_metrics = metrics
    return all_metrics


def main(cfg):
    device = torch.device(cfg["DEVICE"])

    eval_cfg = cfg["EVAL"]
    transform = get_val_augmentation(eval_cfg["IMAGE_SIZE"])
    # cases = ['cloud', 'fog', 'night', 'rain', 'sun']
    # cases = ['motionblur', 'overexposure', 'underexposure', 'lidarjitter', 'eventlowres']
    cases = [None]  # all

    model_path = Path(eval_cfg["MODEL_PATH"])
    if not model_path.exists():
        raise FileNotFoundError
    # print(f"Evaluating {model_path}...")

    exp_time = time.strftime("%Y%m%d_%H%M%S", time.localtime())
    eval_path = os.path.join(os.path.dirname(eval_cfg["MODEL_PATH"]), "eval_{}.txt".format(exp_time))

    for case in cases:
        dataset = eval(cfg["DATASET"]["NAME"])(
            cfg["DATASET"]["ROOT"], "val", transform, cfg["DATASET"]["MODALS"], case
        )
        # --- test set
        # dataset = eval(cfg['DATASET']['NAME'])(cfg['DATASET']['ROOT'], 'test', transform, cfg['DATASET']['MODALS'], case)

        model = eval(cfg["MODEL"]["NAME"])(cfg["MODEL"]["BACKBONE"], dataset.n_classes, cfg["DATASET"]["MODALS"])
        msg = model.load_state_dict(torch.load(str(model_path), map_location="cpu"))
        # print(msg)
        model = model.to(device)
        sampler_val = None
        dataloader = DataLoader(
            dataset,
            batch_size=eval_cfg["BATCH_SIZE"],
            num_workers=eval_cfg["BATCH_SIZE"],
            pin_memory=False,
            sampler=sampler_val,
        )
        if True:
            if eval_cfg["MSF"]["ENABLE"]:
                acc, macc, f1, mf1, ious, miou = evaluate_msf(
                    model,
                    dataloader,
                    device,
                    eval_cfg["MSF"]["SCALES"],
                    eval_cfg["MSF"]["FLIP"],
                )
            else:
                acc, macc, f1, mf1, ious, miou = evaluate(model, dataloader, device)

            table = {
                "Class": list(dataset.CLASSES) + ["Mean"],
                "IoU": ious + [miou],
                "F1": f1 + [mf1],
                "Acc": acc + [macc],
            }
            print("mIoU : {}".format(miou))
            print("Results saved in {}".format(eval_cfg["MODEL_PATH"]))

        with open(eval_path, "a+") as f:
            f.writelines(eval_cfg["MODEL_PATH"])
            f.write("\n============== Eval on {} {} images =================\n".format(case, len(dataset)))
            f.write("\n")
            print(tabulate(table, headers="keys"), file=f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", type=str, default="configs/DELIVER.yaml")
    args = parser.parse_args()

    with open(args.cfg) as f:
        cfg = yaml.load(f, Loader=yaml.SafeLoader)

    setup_cudnn()
    # gpu = setup_ddp()
    # main(cfg, gpu)
    main(cfg)
