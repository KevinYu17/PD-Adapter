import torch
import torch.nn as nn
import torch.nn.functional as F

class FPNDecoder(nn.Module):
    """
    特征金字塔网络解码器，逐层恢复分辨率
    
    Args:
        in_channels (list): 输入特征的通道数列表
        num_classes (int): 类别数量
        channels (int): FPN中间特征的通道数
        norm_layer: 归一化层类型
    """
    def __init__(
        self,
        in_channels=[384, 384, 384, 384],  # DINOv3特征通道数
        num_classes=40,
        channels=256,
        norm_layer=nn.BatchNorm2d,
        dropout_ratio=0.1,
        align_corners=False,
    ):
        super(FPNDecoder, self).__init__()
        self.in_channels = in_channels
        self.channels = channels
        self.align_corners = align_corners
        
        # 横向连接，将各层特征转换为相同的通道数
        self.lateral_convs = nn.ModuleList()
        for i, in_channel in enumerate(in_channels):
            lateral_conv = nn.Sequential(
                nn.Conv2d(in_channel, channels, kernel_size=1),
                norm_layer(channels),
                nn.ReLU(inplace=True)
            )
            self.lateral_convs.append(lateral_conv)
        
        # 特征融合后的卷积层，用于细化特征
        # self.fpn_convs = nn.ModuleList()
        # for i in range(len(in_channels)):
        #     fpn_conv = nn.Sequential(
        #         nn.Conv2d(channels, channels, kernel_size=3, padding=1),
        #         norm_layer(channels),
        #         nn.ReLU(inplace=True)
        #     )
        #     self.fpn_convs.append(fpn_conv)
        self.fpn_convs = nn.Sequential(
                nn.Conv2d(channels, channels, kernel_size=3, padding=1),
                norm_layer(channels),
                nn.ReLU(inplace=True)
            )
        # 最终的分类头
        self.dropout = nn.Dropout2d(dropout_ratio) if dropout_ratio > 0 else nn.Identity()
        self.conv_seg = nn.Conv2d(channels, num_classes, kernel_size=1)


    def forward(self, inputs):
        """
        前向传播
        
        Args:
            inputs: 字典或列表形式的特征图
                - 如果是字典，键为"1", "2", "3", "4"
                - 如果是列表，索引为[0, 1, 2, 3]
        
        Returns:
            output: 分割预测结果
        """
        # 处理输入特征
        feats = []
        if isinstance(inputs, dict):
            # 字典形式输入，适用于mask2former格式
            for i in range(1, len(self.in_channels) + 1):
                feats.append(inputs[str(i)])
        else:
            # 列表形式输入
            feats = inputs
        
        # 应用横向连接，转换通道数
        laterals = [lateral_conv(feat) for feat, lateral_conv in zip(feats, self.lateral_convs)]
        
        # 自顶向下路径：从深层到浅层，逐层上采样并融合
        for i in range(len(laterals) - 1, 0, -1):
            # 上采样高层特征到低层特征的尺寸
            laterals[i-1] = laterals[i-1] + F.interpolate(
                laterals[i], 
                size=laterals[i-1].shape[2:], 
                mode='bilinear', 
                align_corners=self.align_corners
            )
        
        # 应用FPN卷积细化特征
        outs = self.fpn_convs(laterals[0])
        
        # 将所有特征上采样到最大分辨率
        # for i in range(1, len(outs)):
        #     outs[i] = F.interpolate(
        #         outs[i],
        #         size=outs[0].shape[2:],
        #         mode='bilinear',
        #         align_corners=self.align_corners
        #     )
        outs = F.interpolate(
                outs,
                size=outs.shape[2:],
                mode='bilinear',
                align_corners=self.align_corners
            )
        # 取最浅层特征作为输出
        output = outs
        
        # 应用dropout和分类头
        output = self.dropout(output)
        output = self.conv_seg(output)
        
        return output



