import torch
import torch.nn as nn
import torch.nn.functional as F


class UNetDecoder(nn.Module):
    """
    UNet 风格解码器：
    4层特征，自底向上逐级恢复分辨率，每次上采样后卷积细化
    
    Args:
        in_channels (list): 输入特征通道数列表，例如 [384, 384, 384, 384]
        num_classes (int): 输出类别数
        channels (int): 解码过程中统一的通道数
        norm_layer: 归一化层
    """
    def __init__(
        self,
        in_channels=[384, 384, 384, 384],
        num_classes=40,
        channels=256,
        norm_layer=nn.BatchNorm2d,
        dropout_ratio=0.0,
        align_corners=False,
    ):
        super(UNetDecoder, self).__init__()
        self.in_channels = in_channels
        self.channels = channels
        self.align_corners = align_corners

        # 先把 4 层的每层通道统一为 channels
        self.lateral_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_ch, channels, kernel_size=1),
                norm_layer(channels),
                nn.ReLU(inplace=True)
            )
            for in_ch in in_channels
        ])

        # decoder 每一层的特征融合：Up → Cat → Conv
        self.up_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(channels * 2, channels, kernel_size=3, padding=1),
                norm_layer(channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(channels, channels, kernel_size=3, padding=1),
                norm_layer(channels),
                nn.ReLU(inplace=True),
            )
            for _ in range(len(in_channels) - 1)
        ])

        # 最后输出
        self.dropout = nn.Dropout2d(dropout_ratio) if dropout_ratio > 0 else nn.Identity()
        # self.conv_seg = nn.Conv2d(channels, num_classes, kernel_size=1)
        self.conv_seg = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            norm_layer(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            norm_layer(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, num_classes, kernel_size=1),
        )

    def forward(self, inputs):
        """
        inputs: list 或 dict，4个特征由浅到深 or 深到浅均可，只要你保持一致
        outputs: [B, num_classes, H, W]
        """
        # 统一成 list
        if isinstance(inputs, dict):
            feats = [inputs[str(i)] for i in range(1, len(self.in_channels) + 1)]
        else:
            feats = inputs

        # lateral conv 统一通道
        feats = [l_conv(f) for f, l_conv in zip(feats, self.lateral_convs)]

        # 从最深层开始逐级上采样
        x = feats[-1]
        for i in range(len(feats) - 2, -1, -1):
            # 上采样到当前特征大小
            x = F.interpolate(
                x,
                size=feats[i].shape[2:],
                mode='bilinear',
                align_corners=self.align_corners,
            )
            # 拼接 skip connection
            x = torch.cat([feats[i], x], dim=1)
            # 细化（UNet 的 double conv）
            x = self.up_convs[len(feats) - 2 - i](x)

        # 最终 segmentation head
        x = self.dropout(x)
        x = self.conv_seg(x)
        return x