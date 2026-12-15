import numpy as np
import matplotlib.pyplot as plt
import pathlib
import os
from matplotlib.colors import ListedColormap
import torch
import math

def visualize_all_pred_masks(all_pred_masks, minibatch, config, save_dir):
    """
    将all_pred_masks里的所有预测图画在同一个图里展示并保存
    
    参数:
    all_pred_masks: 模型输出的所有预测掩码列表
    minibatch: 数据批次，包含文件名等信息
    config: 配置信息，包含数据集名称等
    save_dir: 保存目录
    """
    if save_dir is None:
        return
    
    # 确保保存目录存在
    pathlib.Path(save_dir).mkdir(parents=True, exist_ok=True)
    
    # 获取调色板
    if config.dataset_name in ["NYUDepthv2", "SUNRGBD"]:
        palette = np.load("./utils/nyucmap.npy")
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
    else:  # KITTI-360, EventScape 等
        palette = np.array([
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
        ], dtype=np.uint8)
    
    # 获取文件名
    names = minibatch["fn"][0].replace(".jpg", "").replace(".png", "").replace("datasets/", "")
    save_name = os.path.join(save_dir, f"{names}_all_preds.png")
    
    # 计算最佳的行列数
    n_masks = len(all_pred_masks)
    cols = min(4, n_masks)  # 最多4列
    rows = math.ceil(n_masks / cols)
    
    # 创建图像
    plt.figure(figsize=(5*cols, 4*rows))
    
    # 绘制每个预测掩码
    for i, mask in enumerate(all_pred_masks):
        plt.subplot(rows, cols, i+1)
        
        # 处理掩码
        if isinstance(mask, torch.Tensor):
            # 如果是softmax输出，取argmax
            if mask.dim() > 3:
                mask = mask.argmax(dim=1)
            
            mask = mask.cpu().squeeze().numpy().astype(np.uint8)
        
        # 应用调色板
        if config.dataset_name in ["KITTI-360", "EventScape", "NYUDepthv2", "SUNRGBD", "MFNet"]:
            colored_mask = palette[mask]
            plt.imshow(colored_mask)
        else:
            plt.imshow(mask, cmap='tab20')
        
        # 添加标题
        if i == len(all_pred_masks) - 1:
            plt.title(f"Final Prediction", fontsize=12)
        else:
            plt.title(f"Pred Layer {i}", fontsize=12)
        
        plt.axis('off')
    
    # 保存图像
    plt.tight_layout()
    plt.savefig(save_name, dpi=200, bbox_inches='tight')
    plt.close()
    
    return save_name
