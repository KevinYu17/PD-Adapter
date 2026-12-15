import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import sys
import numpy as np
from scipy.optimize import linear_sum_assignment
from utils.init_func import init_weight
from utils.load_utils import load_pretrain
from functools import partial

from utils.engine.logger import get_logger
import warnings
import time
# from mmcv.cnn import MODELS as MMCV_MODELS
# from mmcv.cnn.bricks.registry import ATTENTION as MMCV_ATTENTION
# from mmcv.utils import Registry

# MODELS = Registry('models', parent=MMCV_MODELS)
# ATTENTION = Registry('attention', parent=MMCV_ATTENTION)

# BACKBONES = MODELS
# NECKS = MODELS
# HEADS = MODELS
# LOSSES = MODELS
# SEGMENTORS = MODELS


def build_backbone(cfg):
    """Build backbone."""
    return BACKBONES.build(cfg)


def build_neck(cfg):
    """Build neck."""
    return NECKS.build(cfg)


def build_head(cfg):
    """Build head."""
    return HEADS.build(cfg)


def build_loss(cfg):
    """Build loss."""
    return LOSSES.build(cfg)


def build_segmentor(cfg, train_cfg=None, test_cfg=None):
    """Build segmentor."""
    if train_cfg is not None or test_cfg is not None:
        warnings.warn("train_cfg and test_cfg is deprecated, please specify them in model", UserWarning)
    assert cfg.get("train_cfg") is None or train_cfg is None, (
        "train_cfg specified in both outer field and model field "
    )
    assert cfg.get("test_cfg") is None or test_cfg is None, "test_cfg specified in both outer field and model field "
    return SEGMENTORS.build(cfg, default_args=dict(train_cfg=train_cfg, test_cfg=test_cfg))


logger = get_logger()


class EncoderDecoder(nn.Module):
    def __init__(
        self,
        cfg=None,
        criterion=nn.CrossEntropyLoss(reduction="none", ignore_index=255),
        norm_layer=nn.BatchNorm2d,
        syncbn=False,
    ):
        super(EncoderDecoder, self).__init__()
        self.norm_layer = norm_layer
        self.cfg = cfg

        if cfg.backbone == "DFormer-Large":
            from .encoders.DFormer import DFormer_Large as backbone

            self.channels = [96, 192, 288, 576]
        elif cfg.backbone == "DFormer-Base":
            from .encoders.DFormer import DFormer_Base as backbone

            self.channels = [64, 128, 256, 512]
        elif cfg.backbone == "DFormer-Small":
            from .encoders.DFormer import DFormer_Small as backbone

            self.channels = [64, 128, 256, 512]
        elif cfg.backbone == "DFormer-Tiny":
            from .encoders.DFormer import DFormer_Tiny as backbone

            self.channels = [32, 64, 128, 256]

        elif cfg.backbone == "DFormerv2_L":
            from .encoders.DFormerv2 import DFormerv2_L as backbone

            self.channels = [112, 224, 448, 640]
        elif cfg.backbone == "DFormerv2_B":
            from .encoders.DFormerv2 import DFormerv2_B as backbone

            self.channels = [80, 160, 320, 512]
        elif cfg.backbone == "DFormerv2_S":
            from .encoders.DFormerv2 import DFormerv2_S as backbone

            self.channels = [64, 128, 256, 512]
        else:
            raise NotImplementedError

        if syncbn:
            norm_cfg = dict(type="SyncBN", requires_grad=True)
        else:
            norm_cfg = dict(type="BN", requires_grad=True)

        if cfg.drop_path_rate is not None:
            self.backbone = backbone(drop_path_rate=cfg.drop_path_rate, norm_cfg=norm_cfg)
        else:
            self.backbone = backbone(drop_path_rate=0.1, norm_cfg=norm_cfg)

        self.aux_head = None

        if cfg.decoder == "MLPDecoder":
            logger.info("Using MLP Decoder")
            from .decoders.MLPDecoder import DecoderHead

            self.decode_head = DecoderHead(
                in_channels=self.channels,
                num_classes=cfg.num_classes,
                norm_layer=norm_layer,
                embed_dim=cfg.decoder_embed_dim,
            )

        elif cfg.decoder == "ham":
            logger.info("Using Ham Decoder")
            print(cfg.num_classes)
            from .decoders.ham_head import LightHamHead as DecoderHead

            # from mmseg.models.decode_heads.ham_head import LightHamHead as DecoderHead
            self.decode_head = DecoderHead(
                in_channels=self.channels[1:],
                num_classes=cfg.num_classes,
                in_index=[1, 2, 3],
                norm_cfg=norm_cfg,
                channels=cfg.decoder_embed_dim,
            )
            from .decoders.fcnhead import FCNHead

            if cfg.aux_rate != 0:
                self.aux_index = 2
                self.aux_rate = cfg.aux_rate
                print("aux rate is set to", str(self.aux_rate))
                self.aux_head = FCNHead(self.channels[2], cfg.num_classes, norm_layer=norm_layer)

        elif cfg.decoder == "UPernet":
            logger.info("Using Upernet Decoder")
            from .decoders.UPernet import UPerHead

            self.decode_head = UPerHead(
                in_channels=self.channels, num_classes=cfg.num_classes, norm_layer=norm_layer, channels=512
            )
            from .decoders.fcnhead import FCNHead

            self.aux_index = 2
            self.aux_rate = 0.4
            self.aux_head = FCNHead(self.channels[2], cfg.num_classes, norm_layer=norm_layer)

        elif cfg.decoder == "deeplabv3+":
            logger.info("Using Decoder: DeepLabV3+")
            from .decoders.deeplabv3plus import DeepLabV3Plus as Head

            self.decode_head = Head(in_channels=self.channels, num_classes=cfg.num_classes, norm_layer=norm_layer)
            from .decoders.fcnhead import FCNHead

            self.aux_index = 2
            self.aux_rate = 0.4
            self.aux_head = FCNHead(self.channels[2], cfg.num_classes, norm_layer=norm_layer)
        elif cfg.decoder == "nl":
            logger.info("Using Decoder: nl+")
            from .decoders.nl_head import NLHead as Head

            self.decode_head = Head(
                in_channels=self.channels[1:],
                in_index=[1, 2, 3],
                num_classes=cfg.num_classes,
                norm_cfg=norm_cfg,
                channels=512,
            )
            from .decoders.fcnhead import FCNHead

            self.aux_index = 2
            self.aux_rate = 0.4
            self.aux_head = FCNHead(self.channels[2], cfg.num_classes, norm_layer=norm_layer)

        else:
            logger.info("No decoder(FCN-32s)")
            from .decoders.fcnhead import FCNHead

            self.decode_head = FCNHead(
                in_channels=self.channels[-1], kernel_size=3, num_classes=cfg.num_classes, norm_layer=norm_layer
            )

        self.criterion = criterion
        
        # 如果使用mask2former解码器，初始化匈牙利匹配器和损失计算器
        if cfg.decoder == "mask2former":
            # 初始化匈牙利匹配器
            self.matcher = HungarianMatcher(
                cost_class=1.0,
                cost_mask=5.0,
                cost_dice=5.0
            )
            
            # 初始化损失权重
            weight_dict = {
                "loss_ce": 1.0,
                "loss_mask": 5.0,
                "loss_dice": 5.0
            }
            
            # 初始化损失计算器
            self.mask2former_criterion = SetCriterion(
                num_classes=cfg.num_classes,
                matcher=self.matcher,
                weight_dict=weight_dict,
                eos_coef=0.1,
                losses=["labels", "masks"]
            )
            
            # 设置mask2former模式标志
            if hasattr(cfg, 'mask2former_mode'):
                self.mask2former_mode = cfg.mask2former_mode
            else:
                self.mask2former_mode = "class"  # 默认使用类别模式
        
        if self.criterion:
            self.init_weights(cfg, pretrained=cfg.pretrained_model)

    def init_weights(self, cfg, pretrained=None):
        if pretrained:
            logger.info("Loading pretrained model: {}".format(pretrained))
            self.backbone.init_weights(pretrained=pretrained)
        logger.info("Initing weights ...")
        init_weight(
            self.decode_head,
            nn.init.kaiming_normal_,
            self.norm_layer,
            cfg.bn_eps,
            cfg.bn_momentum,
            mode="fan_in",
            nonlinearity="relu",
        )
        if self.aux_head:
            init_weight(
                self.aux_head,
                nn.init.kaiming_normal_,
                self.norm_layer,
                cfg.bn_eps,
                cfg.bn_momentum,
                mode="fan_in",
                nonlinearity="relu",
            )

    def encode_decode(self, rgb, modal_x):
        """Encode images with backbone and decode into a semantic segmentation
        map of the same size as input."""
        orisize = rgb.shape
        # print('builder',rgb.shape,modal_x.shape)
        x = self.backbone(rgb, modal_x)
        if len(x) == 2:  # if output is (rgb,depth) only use rgb
            x = x[0]
        out = self.decode_head.forward(x)
        out = F.interpolate(out, size=orisize[-2:], mode="bilinear", align_corners=False)
        if self.aux_head:
            aux_fm = self.aux_head(x[0][self.aux_index])
            aux_fm = F.interpolate(aux_fm, size=orisize[2:], mode="bilinear", align_corners=False)
            return out, aux_fm
        return out

    def forward(self, rgb, modal_x=None, label=None):
        # print('builder',rgb.shape,modal_x.shape)
        if self.aux_head:
            out, aux_fm = self.encode_decode(rgb, modal_x)
        else:
            out = self.encode_decode(rgb, modal_x)
        if label is not None:
            loss = self.criterion(out, label.long())[label.long() != self.cfg.background].mean()
            if self.aux_head:
                loss += (
                    self.aux_rate * self.criterion(aux_fm, label.long())[label.long() != self.cfg.background].mean()
                )
            return loss
        return out


class EncoderDecoder_dinov3(nn.Module):
    def __init__(
        self,
        cfg=None,
        criterion=nn.CrossEntropyLoss(reduction="none", ignore_index=255),
        norm_layer=nn.BatchNorm2d,
        syncbn=False,
    ):
        super(EncoderDecoder_dinov3, self).__init__()
        self.norm_layer = norm_layer
        self.cfg = cfg

        if cfg.backbone == "DFormer-Large":
            from .encoders.DFormer import DFormer_Large as backbone

            self.channels = [96, 192, 288, 576]
        elif cfg.backbone == "dinov3_vits16plus":
            logger.info("Using Backbone: dinov3_vits16plus")

            current_dir = os.path.dirname(os.path.abspath(__file__))

            REPO_DIR = os.path.join(current_dir, "encoders/dinov3-main")
            weights_path = os.path.join(current_dir, "encoders/dinov3_vits16plus_pretrain_lvd1689m.pth")

            self.backbone = torch.hub.load(
                REPO_DIR,
                'dinov3_vits16plus', 
                source='local',
                weights=weights_path
            )
            
            # for param in self.backbone.parameters():
            #     param.requires_grad = False
            #     logger.info("DINOv3 backbone has been frozen for feature extraction only.")

            # 设置channels，使用vit_small的embed_dim
            embed_dim = 384  # dinov3_vits16plus的嵌入维度
            # 创建与解码器期望匹配的通道数
            # 设置为[dummy, c1, c2, c3]格式，其中c1,c2,c3对应三个特征层
            # 第一个值是占位符，因为解码器使用self.channels[1:]
            self.channels = [embed_dim, embed_dim, embed_dim, embed_dim] # 最后是depth，扩大了通道数
        else:
            raise NotImplementedError


        # 加载depth_anything_v2模型
        # self.depth_estimator = load_depth_anything_model(cfg.depth_estimator, cfg.depth_estimator_checkpoint_dir)
        self.depth_estimator = load_depth_anything_model('vitb', "encoders")
        for param in self.depth_estimator.parameters():
            param.requires_grad = False
            logger.info("Depth Anything V2 has been frozen for prediction only.")

        if syncbn:
            norm_cfg = dict(type="SyncBN", requires_grad=True)
        else:
            norm_cfg = dict(type="BN", requires_grad=True)

        # if cfg.drop_path_rate is not None:
        #     self.backbone = backbone(drop_path_rate=cfg.drop_path_rate, norm_cfg=norm_cfg)
        # else:
        #     self.backbone = backbone(drop_path_rate=0.1, norm_cfg=norm_cfg)

        self.aux_head = None

        if cfg.decoder == "MLPDecoder":
            logger.info("Using MLP Decoder")
            from .decoders.MLPDecoder import DecoderHead

            self.decode_head = DecoderHead(
                in_channels=self.channels,
                num_classes=cfg.num_classes,
                norm_layer=norm_layer,
                embed_dim=cfg.decoder_embed_dim,
            )

        elif cfg.decoder == "ham":
            logger.info("Using Ham Decoder")
            print(cfg.num_classes)
            from .decoders.ham_head import LightHamHead as DecoderHead

            # from mmseg.models.decode_heads.ham_head import LightHamHead as DecoderHead
            self.decode_head = DecoderHead(
                in_channels=self.channels,
                num_classes=cfg.num_classes,
                in_index=[0, 1, 2, 3],
                norm_cfg=norm_cfg,
                channels=cfg.decoder_embed_dim,
            )
            from .decoders.fcnhead import FCNHead

            if cfg.aux_rate != 0:
                self.aux_index = 2
                self.aux_rate = cfg.aux_rate
                print("aux rate is set to", str(self.aux_rate))
                self.aux_head = FCNHead(self.channels[2], cfg.num_classes, norm_layer=norm_layer)

        elif cfg.decoder == "UPernet":
            logger.info("Using Upernet Decoder")
            from .decoders.UPernet import UPerHead

            self.decode_head = UPerHead(
                in_channels=self.channels, num_classes=cfg.num_classes, norm_layer=norm_layer, channels=512
            )
            from .decoders.fcnhead import FCNHead

            self.aux_index = 2
            self.aux_rate = 0.4
            self.aux_head = FCNHead(self.channels[2], cfg.num_classes, norm_layer=norm_layer)

        elif cfg.decoder == "deeplabv3+":
            logger.info("Using Decoder: DeepLabV3+")
            from .decoders.deeplabv3plus import DeepLabV3Plus as Head

            self.decode_head = Head(in_channels=self.channels, num_classes=cfg.num_classes, norm_layer=norm_layer)
            from .decoders.fcnhead import FCNHead

            self.aux_index = 2
            self.aux_rate = 0.4
            self.aux_head = FCNHead(self.channels[2], cfg.num_classes, norm_layer=norm_layer)
        elif cfg.decoder == "nl":
            logger.info("Using Decoder: nl+")
            from .decoders.nl_head import NLHead as Head

            self.decode_head = Head(
                in_channels=self.channels[1:],
                in_index=[1, 2, 3],
                num_classes=cfg.num_classes,
                norm_cfg=norm_cfg,
                channels=512,
            )
            from .decoders.fcnhead import FCNHead

            self.aux_index = 2
            self.aux_rate = 0.4
            self.aux_head = FCNHead(self.channels[2], cfg.num_classes, norm_layer=norm_layer)
            
        elif cfg.decoder == "mask2former":
            logger.info("Using Decoder: Mask2Former")
            # 动态导入Mask2Former头
            current_dir = os.path.dirname(os.path.abspath(__file__))
            mask2former_path = os.path.join(current_dir, "encoders/dinov3-main")
            if mask2former_path not in sys.path:
                sys.path.append(mask2former_path)
            from dinov3.eval.segmentation.models.heads.mask2former_head import Mask2FormerHead
            
            # 构建输入形状字典
            embed_dim = self.channels[1]  # 使用第一个有效通道作为embed_dim
            patch_size = 16  # DINOv3的patch_size
            
            self.decode_head = Mask2FormerHead(
                input_shape={
                    "1": [embed_dim, patch_size, patch_size, 16],  # 第一层特征 (1/16)
                    "2": [embed_dim, patch_size, patch_size, 16],  # 第二层特征 (1/16)
                    "3": [embed_dim, patch_size, patch_size, 16],  # 第三层特征 (1/16)
                    "4": [256, patch_size, patch_size, 16],  # 第四层特征 (1/16)
                    
                },
                hidden_dim=cfg.decoder_embed_dim if hasattr(cfg, 'decoder_embed_dim') else 256,
                num_classes=cfg.num_classes,
                ignore_value=cfg.background
            )

        else:
            logger.info("No decoder(FCN-32s)")
            from .decoders.fcnhead import FCNHead

            self.decode_head = FCNHead(
                in_channels=self.channels[-1], kernel_size=3, num_classes=cfg.num_classes, norm_layer=norm_layer
            )

        self.criterion = criterion
        
        # 如果使用mask2former解码器，初始化匈牙利匹配器和损失计算器
        if cfg.decoder == "mask2former":
            # 初始化匈牙利匹配器
            self.matcher = HungarianMatcher(
                cost_class=1.0,
                cost_mask=5.0,
                cost_dice=5.0
            )
            
            # 初始化损失权重
            weight_dict = {
                "loss_ce": 1.0,
                "loss_mask": 5.0,
                "loss_dice": 5.0
            }
            
            # 初始化损失计算器
            self.mask2former_criterion = SetCriterion(
                num_classes=cfg.num_classes,
                matcher=self.matcher,
                weight_dict=weight_dict,
                eos_coef=0.1,
                losses=["labels", "masks"]
            )
            
            # 设置mask2former模式标志
            if hasattr(cfg, 'mask2former_mode'):
                self.mask2former_mode = cfg.mask2former_mode
            else:
                self.mask2former_mode = "class"  # 默认使用类别模式
        
        if self.criterion:
            self.init_weights(cfg, pretrained=cfg.pretrained_model)

    def init_weights(self, cfg, pretrained=None):
        # move to backbone to load pretrained model
        # if pretrained:
        #     logger.info("Loading pretrained model: {}".format(pretrained))
        #     self.backbone.init_weights(pretrained=pretrained)
        logger.info("Initing weights ...")
        init_weight(
            self.decode_head,
            nn.init.kaiming_normal_,
            self.norm_layer,
            cfg.bn_eps,
            cfg.bn_momentum,
            mode="fan_in",
            nonlinearity="relu",
        )
        if self.aux_head:
            init_weight(
                self.aux_head,
                nn.init.kaiming_normal_,
                self.norm_layer,
                cfg.bn_eps,
                cfg.bn_momentum,
                mode="fan_in",
                nonlinearity="relu",
            )

    def encode_decode(self, rgb, modal_x):
        """Encode images with backbone and decode into a semantic segmentation
        map of the same size as input."""
        orisize = rgb.shape
        
        with torch.no_grad():
            depth = predict_depth(self.depth_estimator, rgb)
 
        
        if self.cfg.backbone == "dinov3_vits16plus":
            # DINOv3 特殊处理
            # 获取DINOv3的中间层特征
            features = self.backbone.get_intermediate_layers(
                rgb,
                n=[2, 7, 11],  # 获取4层特征，对应mask2former的输入需要
                reshape=True,   # 重塑为特征图形式
                return_class_token=False
            )
            

            # # 打印每个特征图的形状
            # for i, feat in enumerate(features):
            #     print(f"特征图 {i+1} 的形状: {feat.shape}")

            # 将features转换为列表形式，以便与现有代码兼容  ham decoder
            if self.cfg.decoder == "ham":
                x = []
                for feat in features:
                    x.append(feat)  # 取出特征图，不包括class token
                x.append(depth)
                
            
            elif self.cfg.decoder == "mask2former":
                x = {
                    "1": features[0],  # 第一层特征
                    "2": features[1],  # 第二层特征
                    "3": features[2],  # 第三层特征
                    "4": depth,   # 第四层特征  颠倒了 原本1是depth
                }
            
        else:
            # 原始backbone处理
            x = self.backbone(rgb, modal_x)
            if len(x) == 2:  # if output is (rgb,depth) only use rgb
                x = x[0]
                
        all_out = self.decode_head.forward(x)
        # for key, value in out.items():
        #     print(f"{key}: {value.shape}")


        # 以下只用masks
        if self.cfg.decoder == "mask2former":
            out = all_out["pred_masks"]

        # 以下用到了logits和masks相乘，但是效果不好
        # # 处理mask2former的特殊输出格式
        # if self.cfg.decoder == "mask2former":
        #     if isinstance(out, dict) and "pred_logits" in out and "pred_masks" in out:
        #         # mask2former输出是字典格式，需要转换为分割图
        #         # 获取类别预测和掩码预测
        #         pred_logits = out["pred_logits"]  # (B, num_queries, num_classes+1)
        #         pred_masks = out["pred_masks"]    # (B, num_queries, H, W)
            
        #         # 计算每个像素的类别
        #         mask_cls = F.softmax(pred_logits, dim=-1)
        #         mask_pred = pred_masks
            
        #         # 将查询维度和类别维度转置，以便进行像素级分类
        #         B, Q, C = mask_cls.shape
        #         _, _, H, W = mask_pred.shape
            
        #         # 重塑为可处理的格式
        #         mask_cls = mask_cls.view(B, Q, C, 1, 1).expand(-1, -1, -1, H, W)
        #         mask_pred = mask_pred.unsqueeze(2).expand(-1, -1, C, -1, -1)
            
        #         # 计算每个类别的分数 (B, C, H, W)
        #         out = (mask_cls * mask_pred).sum(1)

        # print(out.shape, "out.shape2")
        out = F.interpolate(out, size=orisize[-2:], mode="bilinear", align_corners=False)
        if self.aux_head:
            aux_fm = self.aux_head(x[self.aux_index])
            aux_fm = F.interpolate(aux_fm, size=orisize[2:], mode="bilinear", align_corners=False)
            return out, aux_fm
        return out, all_out["all_predictions_masks"]

    def forward(self, rgb, modal_x=None, label=None):
        # print('builder',rgb.shape,modal_x.shape)
        if self.aux_head:
            out, aux_fm = self.encode_decode(rgb, modal_x)
        else:
            out, all_predictions_masks = self.encode_decode(rgb, modal_x)
        if label is not None:
            loss = self.criterion(out, label.long())[label.long() != self.cfg.background].mean()
            if self.aux_head:
                loss += (
                    self.aux_rate * self.criterion(aux_fm, label.long())[label.long() != self.cfg.background].mean()
                )
            return loss
        return out, all_predictions_masks


class EncoderDecoder_dinov3_adapter(nn.Module):
    def __init__(
        self,
        cfg=None,
        criterion=nn.CrossEntropyLoss(reduction="none", ignore_index=255),
        norm_layer=nn.BatchNorm2d,
        syncbn=False,
    ):
        super(EncoderDecoder_dinov3_adapter, self).__init__()
        self.norm_layer = norm_layer
        self.cfg = cfg

        if cfg.backbone == "DFormer-Large":
            from .encoders.DFormer import DFormer_Large as backbone

            self.channels = [96, 192, 288, 576]
        elif cfg.backbone == "dinov3_vits16plus":
            logger.info("Using Backbone: dinov3_vits16plus")

            current_dir = os.path.dirname(os.path.abspath(__file__))

            REPO_DIR = os.path.join(current_dir, "encoders/dinov3-main")
            weights_path = os.path.join(current_dir, "encoders/dinov3_vits16plus_pretrain_lvd1689m.pth")

            self.backbone = torch.hub.load(
                REPO_DIR,
                'dinov3_vits16plus', 
                source='local',
                weights=weights_path
            )
            
            # for param in self.backbone.parameters():
            #     param.requires_grad = False
            #     logger.info("DINOv3 backbone has been frozen for feature extraction only.")

            # 设置channels，使用vit_small的embed_dim
            embed_dim = 384  # dinov3_vits16plus的嵌入维度
            # 创建与解码器期望匹配的通道数
            # 设置为[dummy, c1, c2, c3]格式，其中c1,c2,c3对应三个特征层
            # 第一个值是占位符，因为解码器使用self.channels[1:]
            self.channels = [embed_dim, embed_dim, embed_dim, embed_dim] # 最后是depth，扩大了通道数

        elif cfg.backbone == "dinov3_vits16plus_adapter":
            logger.info("Using Backbone: dinov3_vits16plus_adapter")

            current_dir = os.path.dirname(os.path.abspath(__file__))

            REPO_DIR = os.path.join(current_dir, "encoders/dinov3-main")
            weights_path = os.path.join(current_dir, "encoders/dinov3_vits16plus_pretrain_lvd1689m.pth")

            self.backbone = torch.hub.load(
                REPO_DIR,
                'dinov3_vits16plus_ms', 
                source='local',
                backbone_weights=weights_path
            )

        elif cfg.backbone == "dinov3_vitb16_adapter":
            logger.info("Using Backbone: dinov3_vitb16_adapter")

            current_dir = os.path.dirname(os.path.abspath(__file__))

            REPO_DIR = os.path.join(current_dir, "encoders/dinov3-main")
            weights_path = os.path.join(current_dir, "encoders/dinov3_vitb16_pretrain_lvd1689m.pth")

            self.backbone = torch.hub.load(
                REPO_DIR,
                'dinov3_vitb16_ms', 
                source='local',
                backbone_weights=weights_path
            )
        elif cfg.backbone == "dinov3_vitl16_adapter":
            logger.info("Using Backbone: dinov3_vitl16_adapter")

            current_dir = os.path.dirname(os.path.abspath(__file__))

            REPO_DIR = os.path.join(current_dir, "encoders/dinov3-main")
            weights_path = os.path.join(current_dir, "encoders/dinov3_vitl16_pretrain_lvd1689m.pth")

            self.backbone = torch.hub.load(
                REPO_DIR,
                'dinov3_vitl16_ms', 
                source='local',
                backbone_weights=weights_path
            )
        else:
            raise NotImplementedError


        # 加载depth_anything_v2模型
        # self.depth_estimator = load_depth_anything_model(cfg.depth_estimator, cfg.depth_estimator_checkpoint_dir)
        self.depth_estimator = load_depth_anything_model('vitb', "encoders")
        for param in self.depth_estimator.parameters():
            param.requires_grad = False
            # logger.info("Depth Anything V2 has been frozen for prediction only.")

        if syncbn:
            norm_cfg = dict(type="SyncBN", requires_grad=True)
        else:
            norm_cfg = dict(type="BN", requires_grad=True)

        # if cfg.drop_path_rate is not None:
        #     self.backbone = backbone(drop_path_rate=cfg.drop_path_rate, norm_cfg=norm_cfg)
        # else:
        #     self.backbone = backbone(drop_path_rate=0.1, norm_cfg=norm_cfg)

        self.aux_head = None

        if cfg.decoder == "MLPDecoder":
            logger.info("Using MLP Decoder")
            from .decoders.MLPDecoder import DecoderHead

            self.decode_head = DecoderHead(
                in_channels=self.channels,
                num_classes=cfg.num_classes,
                norm_layer=norm_layer,
                embed_dim=cfg.decoder_embed_dim,
            )

        elif cfg.decoder == "ham":
            logger.info("Using Ham Decoder")
            print(cfg.num_classes)
            from .decoders.ham_head import LightHamHead as DecoderHead

            # from mmseg.models.decode_heads.ham_head import LightHamHead as DecoderHead
            self.decode_head = DecoderHead(
                in_channels=self.channels,
                num_classes=cfg.num_classes,
                in_index=[0, 1, 2, 3],
                norm_cfg=norm_cfg,
                channels=cfg.decoder_embed_dim,
            )
            from .decoders.fcnhead import FCNHead

            if cfg.aux_rate != 0:
                self.aux_index = 2
                self.aux_rate = cfg.aux_rate
                print("aux rate is set to", str(self.aux_rate))
                self.aux_head = FCNHead(self.channels[2], cfg.num_classes, norm_layer=norm_layer)

        elif cfg.decoder == "UPernet":
            logger.info("Using Upernet Decoder")
            from .decoders.UPernet import UPerHead

            self.decode_head = UPerHead(
                in_channels=self.channels, num_classes=cfg.num_classes, norm_layer=norm_layer, channels=512
            )
            from .decoders.fcnhead import FCNHead

            self.aux_index = 2
            self.aux_rate = 0.4
            self.aux_head = FCNHead(self.channels[2], cfg.num_classes, norm_layer=norm_layer)

        elif cfg.decoder == "deeplabv3+":
            logger.info("Using Decoder: DeepLabV3+")
            from .decoders.deeplabv3plus import DeepLabV3Plus as Head

            self.decode_head = Head(in_channels=self.channels, num_classes=cfg.num_classes, norm_layer=norm_layer)
            from .decoders.fcnhead import FCNHead

            self.aux_index = 2
            self.aux_rate = 0.4
            self.aux_head = FCNHead(self.channels[2], cfg.num_classes, norm_layer=norm_layer)
        elif cfg.decoder == "nl":
            logger.info("Using Decoder: nl+")
            from .decoders.nl_head import NLHead as Head

            self.decode_head = Head(
                in_channels=self.channels[1:],
                in_index=[1, 2, 3],
                num_classes=cfg.num_classes,
                norm_cfg=norm_cfg,
                channels=512,
            )
            from .decoders.fcnhead import FCNHead

            self.aux_index = 2
            self.aux_rate = 0.4
            self.aux_head = FCNHead(self.channels[2], cfg.num_classes, norm_layer=norm_layer)
            
        elif cfg.decoder == "mask2former":
            logger.info("Using Decoder: Mask2Former")
            # 动态导入Mask2Former头
            current_dir = os.path.dirname(os.path.abspath(__file__))
            mask2former_path = os.path.join(current_dir, "encoders/dinov3-main")
            if mask2former_path not in sys.path:
                sys.path.append(mask2former_path)
            from dinov3.eval.segmentation.models.heads.mask2former_head import Mask2FormerHead
            
            # 构建输入形状字典
            embed_dim = self.backbone.backbone.embed_dim  # 使用第一个有效通道作为embed_dim
            patch_size = 16  # DINOv3的patch_size
            
            self.decode_head = Mask2FormerHead(
                input_shape={
                "1": [embed_dim, patch_size * 4, patch_size * 4, 4],
                "2": [embed_dim, patch_size * 2, patch_size * 2, 8],
                "3": [embed_dim, patch_size, patch_size, 16],
                "4": [embed_dim, int(patch_size / 2), int(patch_size / 2), 32],
            },
                hidden_dim=cfg.decoder_embed_dim if hasattr(cfg, 'decoder_embed_dim') else 256,
                num_classes=cfg.num_classes,
                ignore_value=cfg.background
            )
            
        elif cfg.decoder == "fpn":
            logger.info("Using Decoder: FPN")
            from .decoders.fpn_decoder import FPNDecoder
            
            # 获取embed_dim
            embed_dim = self.backbone.backbone.embed_dim
            
            self.decode_head = FPNDecoder(
                in_channels=[embed_dim, embed_dim, embed_dim, embed_dim],
                num_classes=cfg.num_classes,
                channels=cfg.decoder_embed_dim if hasattr(cfg, 'decoder_embed_dim') else 256,
                norm_layer=norm_layer,
                align_corners=False
            )

        elif cfg.decoder == "unet_decoder":
            logger.info("Using Decoder: UNet")
            from .decoders.unet_decoder import UNetDecoder
            
            # 获取embed_dim
            embed_dim = self.backbone.backbone.embed_dim
            
            self.decode_head = UNetDecoder(
                in_channels=[embed_dim, embed_dim, embed_dim, embed_dim],
                num_classes=cfg.num_classes,
                channels=cfg.decoder_embed_dim if hasattr(cfg, 'decoder_embed_dim') else 256,
                norm_layer=norm_layer,
                align_corners=False
            )

        else:
            logger.info("No decoder(FCN-32s)")
            from .decoders.fcnhead import FCNHead

            self.decode_head = FCNHead(
                in_channels=self.channels[-1], kernel_size=3, num_classes=cfg.num_classes, norm_layer=norm_layer
            )

        self.criterion = criterion
        
        # 如果使用mask2former解码器，初始化匈牙利匹配器和损失计算器
        if cfg.decoder == "mask2former":
            # 初始化匈牙利匹配器
            self.matcher = HungarianMatcher(
                cost_class=1.0,
                cost_mask=5.0,
                cost_dice=5.0
            )
            
            # 初始化损失权重
            weight_dict = {
                "loss_ce": 1.0,
                "loss_mask": 5.0,
                "loss_dice": 5.0
            }
            
            # 初始化损失计算器
            self.mask2former_criterion = SetCriterion(
                num_classes=cfg.num_classes,
                matcher=self.matcher,
                weight_dict=weight_dict,
                eos_coef=0.1,
                losses=["labels", "masks"]
            )
            
            # 设置mask2former模式标志
            if hasattr(cfg, 'mask2former_mode'):
                self.mask2former_mode = cfg.mask2former_mode
            else:
                self.mask2former_mode = "class"  # 默认使用类别模式
        
        if self.criterion:
            self.init_weights(cfg, pretrained=cfg.pretrained_model)

    def init_weights(self, cfg, pretrained=None):
        # move to backbone to load pretrained model
        # if pretrained:
        #     logger.info("Loading pretrained model: {}".format(pretrained))
        #     self.backbone.init_weights(pretrained=pretrained)
        logger.info("Initing weights ...")
        init_weight(
            self.decode_head,
            nn.init.kaiming_normal_,
            self.norm_layer,
            cfg.bn_eps,
            cfg.bn_momentum,
            mode="fan_in",
            nonlinearity="relu",
        )
        if self.aux_head:
            init_weight(
                self.aux_head,
                nn.init.kaiming_normal_,
                self.norm_layer,
                cfg.bn_eps,
                cfg.bn_momentum,
                mode="fan_in",
                nonlinearity="relu",
            )

    def encode_decode(self, rgb, modal_x):
        """Encode images with backbone and decode into a semantic segmentation
        map of the same size as input."""
        orisize = rgb.shape
        
        # start_time = time.time()
        with torch.no_grad():
             depth = predict_depth(self.depth_estimator, rgb)
        # end_time = time.time()
        # print(f"depth time cost: {end_time - start_time} seconds")
        # depth = torch.ones(1,7,480,640).to("cuda")
        if self.cfg.backbone == "dinov3_vits16plus":
            # DINOv3 特殊处理
            # 获取DINOv3的中间层特征
            features = self.backbone.get_intermediate_layers(
                rgb,
                n=[2, 7, 11],  # 获取4层特征，对应mask2former的输入需要
                reshape=True,   # 重塑为特征图形式
                return_class_token=False
            )
            

            # # 打印每个特征图的形状
            # for i, feat in enumerate(features):
            #     print(f"特征图 {i+1} 的形状: {feat.shape}")

            # 将features转换为列表形式，以便与现有代码兼容  ham decoder
            if self.cfg.decoder == "ham":
                x = []
                for feat in features:
                    x.append(feat)  # 取出特征图，不包括class token
                x.append(depth)
                
            
            elif self.cfg.decoder in ["mask2former", "fpn"]:
                x = {
                    "1": features[0],  # 第一层特征
                    "2": features[1],  # 第二层特征
                    "3": features[2],  # 第三层特征
                    "4": depth,   # 第四层特征  颠倒了 原本1是depth
                }
            
        elif self.cfg.backbone == "dinov3_vits16plus_adapter" or self.cfg.backbone == "dinov3_vitb16_adapter" or self.cfg.backbone == "dinov3_vitl16_adapter":
            x = self.backbone(rgb, depth)  # 已经返回字典
            # x = {
            #         "1": features[0],  # 第一层特征
            #         "2": features[1],  # 第二层特征
            #         "3": features[2],  # 第三层特征
            #         "4": depth,   # 第四层特征  颠倒了 原本1是depth
            #     }
        else:
            # 原始backbone处理
            x = self.backbone(rgb, modal_x)
            if len(x) == 2:  # if output is (rgb,depth) only use rgb
                x = x[0]
                
        all_out = self.decode_head.forward(x)
        
        # 处理不同解码器的输出
        if self.cfg.decoder == "mask2former":
            # 如果是查询模式，保留所有输出
            if hasattr(self, 'mask2former_mode') and self.mask2former_mode == "query":
                out = all_out["pred_masks"]
                secondary_output = all_out  # 保留所有输出，包括pred_logits
            else:
                # 类别模式，只返回掩码
                out = all_out["pred_masks"]
                secondary_output = all_out["all_predictions_masks"]
        elif self.cfg.decoder == "fpn":
            # FPN解码器直接返回分割结果
            out = all_out
            secondary_output = None  # FPN没有额外的预测掩码输出
        else:
            # 其他解码器，假设直接返回分割结果
            out = all_out
            secondary_output = None

        # 将输出调整到原始图像大小
        out = F.interpolate(out, size=orisize[-2:], mode="bilinear", align_corners=False)
        
        if self.aux_head:
            aux_fm = self.aux_head(x[self.aux_index])
            aux_fm = F.interpolate(aux_fm, size=orisize[2:], mode="bilinear", align_corners=False)
            return out, aux_fm
        
        return out, depth

    def forward(self, rgb, modal_x=None, label=None):
        # print('builder',rgb.shape,modal_x.shape)
        if self.aux_head:
            out, aux_fm = self.encode_decode(rgb, modal_x)
        else:
            out, all_predictions_masks = self.encode_decode(rgb, modal_x)
            
        # 处理mask2former解码器的查询模式
        if hasattr(self, 'mask2former_mode') and self.mask2former_mode == "query" and self.cfg.decoder == "mask2former":
            if label is not None:
                # 准备输出和目标
                outputs = {
                    "pred_logits": all_predictions_masks["pred_logits"],  # [B, Q, C]
                    "pred_masks": all_predictions_masks["pred_masks"],    # [B, Q, H, W]
                }
                
                # 准备目标
                targets = []
                for i in range(label.shape[0]):
                    # 获取当前批次的标签
                    cur_label = label[i]  # [H, W]
                    
                    # 获取唯一类别（排除背景）
                    unique_classes = torch.unique(cur_label)
                    unique_classes = unique_classes[unique_classes != self.cfg.background]
                    
                    # 为每个类别创建掩码
                    masks = []
                    labels = []
                    for cls_id in unique_classes:
                        mask = (cur_label == cls_id).float()
                        masks.append(mask)
                        labels.append(cls_id)
                    
                    # 如果没有前景类别，添加一个背景掩码
                    if len(masks) == 0:
                        mask = torch.zeros_like(cur_label, dtype=torch.float)
                        masks.append(mask)
                        labels.append(torch.tensor(self.cfg.background, device=cur_label.device))
                    
                    # 将掩码和标签添加到目标中
                    targets.append({
                        "masks": torch.stack(masks, dim=0),  # [num_instances, H, W]
                        "labels": torch.stack(labels, dim=0) if len(labels) > 0 else torch.tensor([], device=cur_label.device)  # [num_instances]
                    })
                
                # 使用匈牙利匹配器和损失计算器计算损失
                losses = self.mask2former_criterion(outputs, targets)
                
                # 计算总损失
                total_loss = sum(losses.values())
                
                # 添加辅助损失
                if self.aux_head:
                    total_loss += (
                        self.aux_rate * self.criterion(aux_fm, label.long())[label.long() != self.cfg.background].mean()
                    )
                
                return total_loss
            
            # 测试阶段，返回预测结果
            return out, all_predictions_masks
        else:
            # 原始类别模式
            if label is not None:
                loss = self.criterion(out, label.long())[label.long() != self.cfg.background].mean()
                if self.aux_head:
                    loss += (
                        self.aux_rate * self.criterion(aux_fm, label.long())[label.long() != self.cfg.background].mean()
                    )
                return loss
            return out #, all_predictions_masks



# 匈牙利匹配器
class HungarianMatcher(nn.Module):
    """
    匈牙利匹配器，用于计算预测和目标之间的匹配
    """
    def __init__(self, cost_class=1.0, cost_mask=1.0, cost_dice=1.0):
        """
        初始化匹配器
        Args:
            cost_class (float): 类别损失的权重
            cost_mask (float): 掩码损失的权重
            cost_dice (float): Dice 损失的权重
        """
        super().__init__()
        self.cost_class = cost_class
        self.cost_mask = cost_mask
        self.cost_dice = cost_dice
        
        assert cost_class != 0 or cost_mask != 0 or cost_dice != 0, "所有损失权重不能全为 0"
    
    @torch.no_grad()
    def forward(self, outputs, targets):
        """
        计算匹配
        Args:
            outputs (dict): 包含预测结果的字典，必须包含 "pred_logits" 和 "pred_masks" 键
            targets (list): 目标列表，每个目标是一个字典，包含 "labels" 和 "masks" 键
        Returns:
            list: 每个批次的匹配结果，每个匹配结果是一个元组 (pred_indices, target_indices)
        """
        bs, num_queries = outputs["pred_logits"].shape[:2]
        
        # 计算每个批次的匹配
        indices = []
        for b in range(bs):
            # 分类成本
            out_prob = outputs["pred_logits"][b].softmax(-1)  # [num_queries, num_classes]
            tgt_ids = targets[b]["labels"]
            cost_class = -out_prob[:, tgt_ids]  # [num_queries, num_targets]
            
            # 掩码成本
            out_mask = outputs["pred_masks"][b]  # [num_queries, H, W]
            tgt_mask = targets[b]["masks"].to(out_mask)  # [num_targets, H, W]
            
            # 计算二元交叉熵损失
            out_mask = out_mask.flatten(1)  # [num_queries, H*W]
            tgt_mask = tgt_mask.flatten(1)  # [num_targets, H*W]
            
            # 计算掩码损失 (BCE)
            cost_mask = torch.zeros((num_queries, len(tgt_ids)), device=out_mask.device)
            for i in range(len(tgt_ids)):
                cost_mask[:, i] = F.binary_cross_entropy_with_logits(
                    out_mask, tgt_mask[i:i+1].repeat(num_queries, 1), reduction='none'
                ).mean(1)
            
            # 计算 Dice 损失
            cost_dice = torch.zeros((num_queries, len(tgt_ids)), device=out_mask.device)
            for i in range(len(tgt_ids)):
                pred_mask = F.sigmoid(out_mask)
                target_mask = tgt_mask[i:i+1].repeat(num_queries, 1)
                
                # Dice 系数: 2 * |X∩Y| / (|X| + |Y|)
                numerator = 2 * (pred_mask * target_mask).sum(1)
                denominator = pred_mask.sum(1) + target_mask.sum(1)
                # Dice 损失: 1 - Dice 系数
                cost_dice[:, i] = 1 - (numerator + 1) / (denominator + 1)
            
            # 最终成本矩阵
            C = self.cost_class * cost_class + self.cost_mask * cost_mask + self.cost_dice * cost_dice
            C = C.cpu().numpy()
            
            # 使用匈牙利算法计算最优匹配
            indices_b = linear_sum_assignment(C)
            indices.append((
                torch.as_tensor(indices_b[0], dtype=torch.int64),
                torch.as_tensor(indices_b[1], dtype=torch.int64)
            ))
        
        return indices


# 损失计算器
class SetCriterion(nn.Module):
    """
    损失计算器，用于计算 Mask2Former 的损失
    """
    def __init__(
        self,
        num_classes,
        matcher,
        weight_dict,
        eos_coef=0.1,
        losses=["labels", "masks"]
    ):
        """
        初始化损失计算器
        Args:
            num_classes (int): 类别数量
            matcher (nn.Module): 匹配器
            weight_dict (dict): 损失权重字典
            eos_coef (float): 背景类别的权重
            losses (list): 损失列表
        """
        super().__init__()
        self.num_classes = num_classes
        self.matcher = matcher
        self.weight_dict = weight_dict
        self.eos_coef = eos_coef
        self.losses = losses
        
        # 类别权重
        empty_weight = torch.ones(self.num_classes + 1)
        empty_weight[-1] = self.eos_coef
        self.register_buffer("empty_weight", empty_weight)
    
    def _get_src_permutation_idx(self, indices):
        """
        获取源排列索引
        Args:
            indices (list): 匹配结果列表
        Returns:
            tuple: 批次索引和源索引
        """
        batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
        src_idx = torch.cat([src for (src, _) in indices])
        return batch_idx, src_idx
    
    def _get_tgt_permutation_idx(self, indices):
        """
        获取目标排列索引
        Args:
            indices (list): 匹配结果列表
        Returns:
            tuple: 批次索引和目标索引
        """
        batch_idx = torch.cat([torch.full_like(tgt, i) for i, (_, tgt) in enumerate(indices)])
        tgt_idx = torch.cat([tgt for (_, tgt) in indices])
        return batch_idx, tgt_idx
    
    def loss_labels(self, outputs, targets, indices, num_masks):
        """
        计算类别损失
        Args:
            outputs (dict): 预测结果
            targets (list): 目标列表
            indices (list): 匹配结果列表
            num_masks (int): mask 数量
        Returns:
            dict: 损失字典
        """
        assert "pred_logits" in outputs
        src_logits = outputs["pred_logits"].float()  # [bs, num_queries, num_classes+1]
        
        # 获取源排列索引
        idx = self._get_src_permutation_idx(indices)
        
        # 获取目标类别
        target_classes_o = torch.cat([t["labels"][J] for t, (_, J) in zip(targets, indices)])
        
        # 创建目标类别张量
        target_classes = torch.full(
            src_logits.shape[:2],
            self.num_classes,
            dtype=torch.int64,
            device=src_logits.device
        )
        target_classes[idx] = target_classes_o
        
        # 计算交叉熵损失
        loss_ce = F.cross_entropy(src_logits.transpose(1, 2), target_classes, self.empty_weight)
        
        losses = {"loss_ce": loss_ce}
        return losses
    
    def loss_masks(self, outputs, targets, indices, num_masks):
        """
        计算掩码损失
        Args:
            outputs (dict): 预测结果
            targets (list): 目标列表
            indices (list): 匹配结果列表
            num_masks (int): mask 数量
        Returns:
            dict: 损失字典
        """
        assert "pred_masks" in outputs
        
        # 获取源和目标排列索引
        src_idx = self._get_src_permutation_idx(indices)
        tgt_idx = self._get_tgt_permutation_idx(indices)
        
        # 获取预测掩码和目标掩码
        src_masks = outputs["pred_masks"]  # [bs, num_queries, H, W]
        src_masks = src_masks[src_idx]  # [num_matched, H, W]
        
        masks = [t["masks"] for t in targets]
        target_masks = torch.cat(masks, dim=0)  # [total_num_targets, H, W]
        target_masks = target_masks.to(src_masks)
        target_masks = target_masks[tgt_idx]  # [num_matched, H, W]
        
        # 展平掩码
        src_masks = src_masks.flatten(1)  # [num_matched, H*W]
        target_masks = target_masks.flatten(1)  # [num_matched, H*W]
        
        # 计算二元交叉熵损失
        loss_mask = F.binary_cross_entropy_with_logits(src_masks, target_masks, reduction='mean')
        
        # 计算 Dice 损失
        pred_masks = F.sigmoid(src_masks)
        numerator = 2 * (pred_masks * target_masks).sum(1)
        denominator = pred_masks.sum(1) + target_masks.sum(1)
        loss_dice = (1 - (numerator + 1) / (denominator + 1)).mean()
        
        losses = {
            "loss_mask": loss_mask,
            "loss_dice": loss_dice,
        }
        
        return losses
    
    def get_loss(self, loss, outputs, targets, indices, num_masks):
        """
        获取指定损失
        Args:
            loss (str): 损失名称
            outputs (dict): 预测结果
            targets (list): 目标列表
            indices (list): 匹配结果列表
            num_masks (int): mask 数量
        Returns:
            dict: 损失字典
        """
        loss_map = {
            "labels": self.loss_labels,
            "masks": self.loss_masks,
        }
        assert loss in loss_map, f"未知损失: {loss}"
        return loss_map[loss](outputs, targets, indices, num_masks)
    
    def forward(self, outputs, targets):
        """
        计算损失
        Args:
            outputs (dict): 预测结果
            targets (list): 目标列表
        Returns:
            dict: 损失字典
        """
        # 移除辅助输出
        outputs_without_aux = {k: v for k, v in outputs.items() if k != "aux_outputs"}
        
        # 计算匹配
        indices = self.matcher(outputs_without_aux, targets)
        
        # 计算目标 mask 数量
        num_masks = sum(len(t["labels"]) for t in targets)
        num_masks = torch.as_tensor([num_masks], dtype=torch.float, device=outputs["pred_masks"].device)
        num_masks = torch.clamp(num_masks, min=1).item()
        
        # 计算损失
        losses = {}
        for loss in self.losses:
            losses.update(self.get_loss(loss, outputs, targets, indices, num_masks))
        
        # 计算辅助损失
        if "aux_outputs" in outputs:
            for i, aux_outputs in enumerate(outputs["aux_outputs"]):
                indices = self.matcher(aux_outputs, targets)
                for loss in self.losses:
                    l_dict = self.get_loss(loss, aux_outputs, targets, indices, num_masks)
                    l_dict = {k + f"_{i}": v for k, v in l_dict.items()}
                    losses.update(l_dict)
        
        return losses


# 准备目标函数
def prepare_targets(targets, images):
    """
    准备目标
    Args:
        targets (list): 目标列表
        images (tensor): 图像张量
    Returns:
        list: 处理后的目标列表
    """
    h_pad, w_pad = images.shape[-2:]
    new_targets = []
    
    for target in targets:
        # 填充掩码
        gt_masks = target["masks"]  # [num_instances, H, W]
        padded_masks = torch.zeros((gt_masks.shape[0], h_pad, w_pad), dtype=gt_masks.dtype, device=gt_masks.device)
        padded_masks[:, :gt_masks.shape[1], :gt_masks.shape[2]] = gt_masks
        
        new_targets.append({
            "labels": target["labels"],
            "masks": padded_masks,
        })
    
    return new_targets


def load_depth_anything_model(encoder, checkpoint_dir):
    """加载Depth Anything模型"""
    
    # Depth Anything V2的模型配置
    model_configs = {
        'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
        'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
        'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]}
    }
    
    try:
        # 尝试导入Depth Anything V2
        current_dir = os.path.dirname(os.path.abspath(__file__))
        depth_anything_path = os.path.join(current_dir, "encoders/Depth-Anything-V2")
        if depth_anything_path not in sys.path:
            sys.path.append(depth_anything_path)
        from depth_anything_v2.dpt import DepthAnythingV2
        
        # 初始化模型
        depth_estimator = DepthAnythingV2(**model_configs[encoder])
        
        # 加载预训练权重
        checkpoint_path = os.path.join(os.path.join(current_dir, checkpoint_dir), f'depth_anything_v2_{encoder}.pth')
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"检查点文件不存在: {checkpoint_path}")
            
        depth_estimator.load_state_dict(
            torch.load(checkpoint_path, map_location='cpu')
        )
        
        print(f"成功加载Depth Anything V2 ({encoder})模型")
        return depth_estimator
        
    except ImportError:
        print("错误: 无法导入Depth Anything V2")
        sys.exit(1)



def predict_depth(depth_estimator, image_batch):
    """预测深度"""
    with torch.no_grad():
        image_batch = F.interpolate(image_batch, size=(518, 518), mode='bilinear', align_corners=False)
        
        # 模型前向传播
        depth_batch = depth_estimator.forward(image_batch)
        
        return depth_batch
        # return depth_batch.tanh_()
        # # 将深度图调整回原始尺寸
        # processed_depths = []
        # for depth, (orig_h, orig_w) in zip(depth_batch, original_sizes):
        #     # 调整回原始尺寸
        #     depth_resized = F.interpolate(
        #         depth.unsqueeze(0).unsqueeze(0),
        #         (orig_h, orig_w),
        #         mode='bilinear',
        #         align_corners=True
        #     ).squeeze()
            
        #     # 使用百分位裁剪和0-1归一化
        #     # 计算2%和98%百分位数（使用numpy，兼容所有版本）
        #     depth_np_temp = depth_resized.cpu().numpy()
        #     p2 = np.percentile(depth_np_temp, 2)
        #     p98 = np.percentile(depth_np_temp, 98)
            
        #     # 转回tensor进行裁剪
        #     p2_tensor = torch.tensor(p2, device=depth_resized.device)
        #     p98_tensor = torch.tensor(p98, device=depth_resized.device)
            
        #     # 裁剪到百分位范围
        #     depth_clipped = torch.clamp(depth_resized, p2_tensor, p98_tensor)
            
        #     # 0-1归一化
        #     if p98 > p2:
        #         depth_norm = (depth_clipped - p2_tensor) / (p98_tensor - p2_tensor)
        #     else:
        #         print(f"p98 <= p2: {p98} <= {p2}")
        #         depth_norm = torch.zeros_like(depth_clipped)
            
        #     # 转换为numpy并保存为float32格式
        #     depth_np = depth_norm.cpu().numpy().astype(np.float32)
            
        #     processed_depths.append(depth_np)
    
    # return processed_depths
