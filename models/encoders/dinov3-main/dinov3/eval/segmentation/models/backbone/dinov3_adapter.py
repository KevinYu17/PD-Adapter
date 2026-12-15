# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as cp

from functools import partial

from dinov3.eval.segmentation.models.utils.ms_deform_attn import MSDeformAttn
from dinov3.layers import RopePositionEmbedding

# RoPE-related functions (from dinov3.layers.attention)
def rope_rotate_half(x):
    """Rotate half the hidden dims of the input."""
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def rope_apply(x, sin, cos):
    """Apply rotary position embedding to input tensor x."""
    return (x * cos) + (rope_rotate_half(x) * sin)


def apply_rope_to_depth_feat(depth_feat_, rope_sincos, num_heads):
    """
    Apply RoPE to depth features.
    Args:
        depth_feat: (B, N, D) tensor
        rope_sincos: tuple of (sin, cos), each is (HW, D_head) 
        num_heads: number of attention heads
    Returns:
        depth_feat with RoPE applied
    """
    if rope_sincos is None:
        print("rope_sincos is None")
        return depth_feat_
    
    sin, cos = rope_sincos
    B, N, D = depth_feat_.shape
    D_head = D // num_heads
    
    # Reshape to (B, N, num_heads, D_head)
    x = depth_feat_.reshape(B, N, num_heads, D_head)
    # Transpose to (B, num_heads, N, D_head)
    x = x.transpose(1, 2)
    
    # Apply RoPE - convert sin/cos to the right dtype and expand for batch and heads
    rope_dtype = sin.dtype
    x_dtype = x.dtype
    x = x.to(dtype=rope_dtype)
    
    # sin, cos are (HW, D_head), need to expand to (B, num_heads, HW, D_head)
    # Note: N might be different from HW if depth has different spatial resolution
    # In that case, we need to handle it properly
    if N == sin.shape[0]:
        # Expand sin/cos: (HW, D_head) -> (1, 1, HW, D_head) -> (B, num_heads, HW, D_head)
        sin_expanded = sin.unsqueeze(0).unsqueeze(0).expand(B, num_heads, -1, -1)
        cos_expanded = cos.unsqueeze(0).unsqueeze(0).expand(B, num_heads, -1, -1)
        x = rope_apply(x, sin_expanded, cos_expanded)
    else:
        # If shapes don't match, interpolate or skip RoPE
        # For now, we skip and return original
        print("N", N)
        print("sin.shape[0]", sin.shape[0])
        print("N != sin.shape[0], skip RoPE")
        pass
    
    # Convert back to original dtype
    x = x.to(dtype=x_dtype)
    # Transpose back to (B, N, num_heads, D_head) and reshape to (B, N, D)
    x = x.transpose(1, 2).reshape(B, N, D)
    
    return x


def drop_path(x, drop_prob: float = 0.0, training: bool = False):
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)  # work with diff dim tensors, not just 2D ConvNets
    random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
    if keep_prob > 0.0:
        random_tensor.div_(keep_prob)
    return x * random_tensor


class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample  (when applied in main path of residual blocks)."""

    def __init__(self, drop_prob: float = 0.0):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)


def get_reference_points(spatial_shapes, device):
    reference_points_list = []
    for lvl, (H_, W_) in enumerate(spatial_shapes):
        ref_y, ref_x = torch.meshgrid(
            torch.linspace(0.5, H_ - 0.5, H_, dtype=torch.float32, device=device),
            torch.linspace(0.5, W_ - 0.5, W_, dtype=torch.float32, device=device),
        )
        ref_y = ref_y.reshape(-1)[None] / H_
        ref_x = ref_x.reshape(-1)[None] / W_
        ref = torch.stack((ref_x, ref_y), -1)
        reference_points_list.append(ref)
    reference_points = torch.cat(reference_points_list, 1)
    reference_points = reference_points[:, :, None]
    return reference_points


def deform_inputs(x, patch_size):
    bs, c, h, w = x.shape
    spatial_shapes = torch.as_tensor(
        [(h // 8, w // 8), (h // 16, w // 16), (h // 32, w // 32)], dtype=torch.long, device=x.device
    )
    level_start_index = torch.cat((spatial_shapes.new_zeros((1,)), spatial_shapes.prod(1).cumsum(0)[:-1]))
    reference_points = get_reference_points([(h // patch_size, w // patch_size)], x.device)
    deform_inputs1 = [reference_points, spatial_shapes, level_start_index]

    spatial_shapes = torch.as_tensor([(h // patch_size, w // patch_size)], dtype=torch.long, device=x.device)
    level_start_index = torch.cat((spatial_shapes.new_zeros((1,)), spatial_shapes.prod(1).cumsum(0)[:-1]))
    reference_points = get_reference_points([(h // 8, w // 8), (h // 16, w // 16), (h // 32, w // 32)], x.device)
    deform_inputs2 = [reference_points, spatial_shapes, level_start_index]

    return deform_inputs1, deform_inputs2


class ConvFFN(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.0):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.dwconv = DWConv(hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x, H, W):
        x = self.fc1(x)
        x = self.dwconv(x, H, W)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class DWConv(nn.Module):
    def __init__(self, dim=768):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, 3, 1, 1, bias=True, groups=dim)

    def forward(self, x, H, W):
        B, N, C = x.shape
        n = N // 21
        x1 = x[:, 0 : 16 * n, :].transpose(1, 2).view(B, C, H * 2, W * 2).contiguous()
        x2 = x[:, 16 * n : 20 * n, :].transpose(1, 2).view(B, C, H, W).contiguous()
        x3 = x[:, 20 * n :, :].transpose(1, 2).view(B, C, H // 2, W // 2).contiguous()
        x1 = self.dwconv(x1).flatten(2).transpose(1, 2)
        x2 = self.dwconv(x2).flatten(2).transpose(1, 2)
        x3 = self.dwconv(x3).flatten(2).transpose(1, 2)
        x = torch.cat([x1, x2, x3], dim=1)
        return x


class Extractor(nn.Module):
    def __init__(
        self,
        dim,
        num_heads=6,
        n_points=4,
        n_levels=1,
        deform_ratio=1.0,
        with_cffn=True,
        cffn_ratio=0.25,
        drop=0.0,
        drop_path=0.0,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        with_cp=False,
    ):
        super().__init__()
        self.query_norm = norm_layer(dim)
        self.feat_norm = norm_layer(dim)
        self.attn = MSDeformAttn(
            d_model=dim, n_levels=n_levels, n_heads=num_heads, n_points=n_points, ratio=deform_ratio
        )
        self.with_cffn = with_cffn
        self.with_cp = with_cp
        if with_cffn:
            self.ffn = ConvFFN(in_features=dim, hidden_features=int(dim * cffn_ratio), drop=drop)
            self.ffn_norm = norm_layer(dim)
            self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, query, reference_points, feat, spatial_shapes, level_start_index, H, W):
        def _inner_forward(query, feat):
            attn = self.attn(
                self.query_norm(query), reference_points, self.feat_norm(feat), spatial_shapes, level_start_index, None
            )
            query = query + attn
            
            if self.with_cffn:
                query = query + self.drop_path(self.ffn(self.ffn_norm(query), H, W))
            return query

        if self.with_cp and query.requires_grad:
            query = cp.checkpoint(_inner_forward, query, feat)
        else:
            query = _inner_forward(query, feat)

        return query


class InteractionBlockWithCls(nn.Module):
    def __init__(
        self,
        dim,
        num_heads=6,
        n_points=4,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        drop=0.0,
        drop_path=0.0,
        with_cffn=True,
        cffn_ratio=0.25,
        init_values=0.0,
        deform_ratio=1.0,
        extra_extractor=False,
        with_cp=False,
        use_cross_attn=True,   # NEW: whether to use cross-attention fusion with depth_feat
    ):
        super().__init__()
        self.extractor = Extractor(
            dim=dim,
            n_levels=1,
            num_heads=num_heads,
            n_points=n_points,
            norm_layer=norm_layer,
            deform_ratio=deform_ratio,
            with_cffn=with_cffn,
            cffn_ratio=cffn_ratio,
            drop=drop,
            drop_path=drop_path,
            with_cp=with_cp,
        )
        if extra_extractor:
            self.extra_extractors = nn.Sequential(
                *[
                    Extractor(
                        dim=dim,
                        num_heads=num_heads,
                        n_points=n_points,
                        norm_layer=norm_layer,
                        with_cffn=with_cffn,
                        cffn_ratio=cffn_ratio,
                        deform_ratio=deform_ratio,
                        drop=drop,
                        drop_path=drop_path,
                        with_cp=with_cp,
                    )
                    for _ in range(2)
                ]
            )
        else:
            self.extra_extractors = None

        # ---- NEW: cross-attention modules for fusing depth tokens into x (or vice versa)
        self.use_cross_attn = use_cross_attn
        if self.use_cross_attn:
            # MSDeformAttn: queries from x, keys/values from depth tokens
            self.cross_attn_norm_q = norm_layer(dim)
            self.cross_attn_norm_k = norm_layer(dim)  # apply to depth tokens
            self.cross_attn = MSDeformAttn(d_model=dim, n_levels=1, n_heads=num_heads, n_points=n_points*4, ratio=1)
            # self.channel_gate = nn.Parameter(torch.ones(dim))   # (dim,)
            self.se = nn.Sequential(
                nn.Linear(dim, dim // 4),
                nn.ReLU(),
                nn.Linear(dim // 4, dim),
                nn.Sigmoid()
                )
            # small FFN after cross-attn (optional residual)
            self.cross_ffn = nn.Sequential(
                nn.Linear(dim, int(dim * cffn_ratio)),
                nn.GELU(),
                nn.Dropout(drop),
                nn.Linear(int(dim * cffn_ratio), dim),
                nn.Dropout(drop))
            self.cross_ffn_norm = norm_layer(dim)
            self.cross_drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()


    def forward(self, x, c, deform_inputs1, deform_inputs2, H_c, W_c, H_toks, W_toks, depth_tokens=None):
        """
        depth_tokens: tensor (bs, seq_d, dim) or None. If provided and use_cross_attn True, we fuse.
        x: (bs, seq_x, dim)  -- tokens from backbone (no cls in your code)
        c: (bs, seq_c, dim)  -- spatial prior tokens (concatenated levels)
        """
        # ---- optional cross-attention fusion: fuse depth into x (queries=x)
        if self.use_cross_attn and depth_tokens is not None:
            # Prepare spatial shapes and reference points for MSDeformAttn
            spatial_shapes_depth = torch.as_tensor([(H_c*4, W_c*4)], dtype=torch.long, device=x.device)
            # spatial_shapes_depth = torch.as_tensor([(H_c, W_c)], dtype=torch.long, device=x.device)
            level_start_index_depth = torch.zeros((1,), dtype=torch.long, device=x.device)
            reference_points_x = get_reference_points([(H_toks, W_toks)], x.device)
            
            # normalize
            q = self.cross_attn_norm_q(x)
            k = self.cross_attn_norm_k(depth_tokens)
            # cross-attn: q from x, k/v from depth using MSDeformAttn

            attn_out = self.cross_attn(q, reference_points_x, k, spatial_shapes_depth, level_start_index_depth, None)
            gate = self.se(torch.mean(attn_out, dim=1))      # (B, dim)
            attn_out = attn_out * gate.unsqueeze(1)          # 广播到 token
            

            
            x = x + attn_out  # residual
            # optional FFN on x
            x = x + self.cross_drop_path(self.cross_ffn(self.cross_ffn_norm(x)))


        c = self.extractor(
            query=c,
            reference_points=deform_inputs2[0],
            feat=x,
            spatial_shapes=deform_inputs2[1],
            level_start_index=deform_inputs2[2],
            H=H_c,
            W=W_c,
        )
        if self.extra_extractors is not None:
            for extractor in self.extra_extractors:
                c = extractor(
                    query=c,
                    reference_points=deform_inputs2[0],
                    feat=x,
                    spatial_shapes=deform_inputs2[1],
                    level_start_index=deform_inputs2[2],
                    H=H_c,
                    W=W_c,
                )
        return x, c


class SpatialPriorModule(nn.Module):
    def __init__(self, inplanes=64, embed_dim=384, with_cp=False):
        super().__init__()
        self.with_cp = with_cp

        self.stem = nn.Sequential(
                nn.Conv2d(3, inplanes, kernel_size=3, stride=2, padding=1, bias=False), #when use depth, the input is 10, when not use depth, the input is 3
                nn.SyncBatchNorm(inplanes),
                nn.ReLU(inplace=True),
                nn.Conv2d(inplanes, inplanes, kernel_size=3, stride=1, padding=1, bias=False),
                nn.SyncBatchNorm(inplanes),
                nn.ReLU(inplace=True),
                nn.Conv2d(inplanes, inplanes, kernel_size=3, stride=1, padding=1, bias=False),
                nn.SyncBatchNorm(inplanes),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )
        self.conv2 = nn.Sequential(
                nn.Conv2d(inplanes, 2 * inplanes, kernel_size=3, stride=2, padding=1, bias=False),
                nn.SyncBatchNorm(2 * inplanes),
                nn.ReLU(inplace=True),
        )
        self.conv3 = nn.Sequential(
                nn.Conv2d(2 * inplanes, 4 * inplanes, kernel_size=3, stride=2, padding=1, bias=False),
                nn.SyncBatchNorm(4 * inplanes),
                nn.ReLU(inplace=True),
        )
        self.conv4 = nn.Sequential(
                nn.Conv2d(4 * inplanes, 4 * inplanes, kernel_size=3, stride=2, padding=1, bias=False),
                nn.SyncBatchNorm(4 * inplanes),
                nn.ReLU(inplace=True),
        )
        self.fc1 = nn.Conv2d(inplanes, embed_dim, kernel_size=1, stride=1, padding=0, bias=True)
        self.fc2 = nn.Conv2d(2 * inplanes, embed_dim, kernel_size=1, stride=1, padding=0, bias=True)
        self.fc3 = nn.Conv2d(4 * inplanes, embed_dim, kernel_size=1, stride=1, padding=0, bias=True)
        self.fc4 = nn.Conv2d(4 * inplanes, embed_dim, kernel_size=1, stride=1, padding=0, bias=True)

    def forward(self, x, depth):
        def _inner_forward(x, depth):

            
            # c1 = self.stem(torch.cat([x, depth], dim=1)) # when use depth, use this line
            c1 = self.stem(x) # when not use depth, use this line
            c2 = self.conv2(c1)
            c3 = self.conv3(c2)
            c4 = self.conv4(c3)
            c1 = self.fc1(c1)
            c2 = self.fc2(c2)
            c3 = self.fc3(c3)
            c4 = self.fc4(c4)

            bs, dim, _, _ = c1.shape
            # c1 = c1.view(bs, dim, -1).transpose(1, 2)  # 4s
            c2 = c2.view(bs, dim, -1).transpose(1, 2)  # 8s
            c3 = c3.view(bs, dim, -1).transpose(1, 2)  # 16s
            c4 = c4.view(bs, dim, -1).transpose(1, 2)  # 32s

            return c1, c2, c3, c4

        if self.with_cp and x.requires_grad:
            outs = cp.checkpoint(_inner_forward, x, depth)
        else:
            outs = _inner_forward(x, depth)
        return outs


class DINOv3_Adapter(nn.Module):
    def __init__(
        self,
        backbone,
        interaction_indexes=[9, 19, 29, 39],
        pretrain_size=512,
        conv_inplane=64,
        n_points=4,
        deform_num_heads=16,
        drop_path_rate=0.3,
        init_values=0.0,
        with_cffn=True,
        cffn_ratio=0.25,
        deform_ratio=0.5,
        add_vit_feature=True,
        use_extra_extractor=False,
        with_cp=True,
    ):
        super(DINOv3_Adapter, self).__init__()
        self.backbone = backbone
        # Important: we freeze the backbone
        # self.backbone.requires_grad_(False)

        self.pretrain_size = (pretrain_size, pretrain_size)
        self.interaction_indexes = interaction_indexes
        self.add_vit_feature = add_vit_feature
        embed_dim = self.backbone.embed_dim
        self.patch_size = self.backbone.patch_size
        print("embed dim", embed_dim)
        print("interaction_indexes", self.interaction_indexes)
        print("patch_size", self.patch_size)

        block_fn = InteractionBlockWithCls
        # 1/16
        # self.pseudo_depth_extractor = nn.Sequential(
        #     *[
        #         nn.Conv2d(7, conv_inplane, kernel_size=3, stride=2, padding=1, bias=False),
        #         nn.SyncBatchNorm(conv_inplane),
        #         nn.ReLU(inplace=True),
        #         nn.Conv2d(conv_inplane, conv_inplane, kernel_size=3, stride=1, padding=1, bias=False),
        #         nn.SyncBatchNorm(conv_inplane),
        #         nn.ReLU(inplace=True),
        #         nn.Conv2d(conv_inplane, conv_inplane, kernel_size=3, stride=1, padding=1, bias=False),
        #         nn.SyncBatchNorm(conv_inplane),
        #         nn.ReLU(inplace=True),
        #         nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        #         nn.Conv2d(conv_inplane, 2 * conv_inplane, kernel_size=3, stride=2, padding=1, bias=False),
        #         nn.SyncBatchNorm(2 * conv_inplane),
        #         nn.ReLU(inplace=True),
        #         nn.Conv2d(2 * conv_inplane, 4 * conv_inplane, kernel_size=3, stride=2, padding=1, bias=False),
        #         nn.SyncBatchNorm(4 * conv_inplane),
        #         nn.ReLU(inplace=True),
        #         nn.Conv2d(4 * conv_inplane, embed_dim, kernel_size=1, stride=1, padding=0, bias=True)
        #     ]
        # )
        # 1/4 downsample
        self.pseudo_depth_extractor = nn.Sequential(
             nn.Conv2d(7, conv_inplane, kernel_size=3, stride=2, padding=1, bias=False),  # /2
             nn.SyncBatchNorm(conv_inplane),
             nn.ReLU(inplace=True),
             nn.Conv2d(conv_inplane, 2 * conv_inplane, kernel_size=3, stride=2, padding=1, bias=False),  # /4
             nn.SyncBatchNorm(2 * conv_inplane),
             nn.ReLU(inplace=True),
             nn.Conv2d(2 * conv_inplane, conv_inplane, kernel_size=1, stride=1, padding=0, bias=False),
             nn.SyncBatchNorm(conv_inplane),
             nn.ReLU(inplace=True),
             nn.Conv2d(conv_inplane, embed_dim, kernel_size=1, stride=1, padding=0, bias=True)
             )
        # self.pseudo_depth_extractor = nn.Sequential(
        #     nn.Conv2d(7, conv_inplane, kernel_size=3, stride=2, padding=1, bias=False),  # /2
        #     nn.SyncBatchNorm(conv_inplane),
        #     nn.GELU(),
        #     nn.Conv2d(conv_inplane, 2 * conv_inplane, kernel_size=3, stride=2, padding=1, bias=False),  # /4
        #     nn.SyncBatchNorm(2 * conv_inplane),
        #     nn.GELU(),
        #     nn.Conv2d(2 * conv_inplane, embed_dim, kernel_size=1, stride=1, padding=0, bias=True)
        #     )
        # self.pdca_dropout = nn.Dropout(p=0.3)
        self.rope_embed = RopePositionEmbedding(
             embed_dim=embed_dim,
             num_heads=self.backbone.num_heads,
             base=100.0,
             normalize_coords="separate",
             dtype=torch.float32,
             device="cuda",
         )
        # self.backbone_dropout = nn.Dropout(p=0.3)
        self.level_embed = nn.Parameter(torch.zeros(3, embed_dim))
        self.spm = SpatialPriorModule(inplanes=conv_inplane, embed_dim=embed_dim, with_cp=False)
        self.interactions = nn.Sequential(
            *[
                block_fn(
                    dim=embed_dim,
                    num_heads=deform_num_heads,
                    n_points=n_points,
                    init_values=init_values,
                    drop_path=drop_path_rate,
                    norm_layer=partial(nn.LayerNorm, eps=1e-6),
                    with_cffn=with_cffn,
                    cffn_ratio=cffn_ratio,
                    deform_ratio=deform_ratio,
                    extra_extractor=(
                        (True if i == len(self.interaction_indexes) - 1 else False) and use_extra_extractor
                    ),
                    with_cp=False,
                    use_cross_attn=True, #NEW: whether to use cross-attention fusion with depth_feat
                )
                for i in range(len(self.interaction_indexes))
            ]
        )
        self.up = nn.ConvTranspose2d(embed_dim, embed_dim, 2, 2)
        # self.refine = nn.Conv2d(embed_dim, embed_dim, kernel_size=3, stride=1, padding=1, bias=False)
        self.norm1 = nn.SyncBatchNorm(embed_dim)
        self.norm2 = nn.SyncBatchNorm(embed_dim)
        self.norm3 = nn.SyncBatchNorm(embed_dim)
        self.norm4 = nn.SyncBatchNorm(embed_dim)

        self.up.apply(self._init_weights)
        # self.refine.apply(self._init_weights)
        self.spm.apply(self._init_weights)
        self.pseudo_depth_extractor.apply(self._init_weights)
        self.interactions.apply(self._init_weights)
        self.apply(self._init_deform_weights)
        torch.nn.init.normal_(self.level_embed)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.trunc_normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm) or isinstance(m, nn.BatchNorm2d):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    # used for add pos emb to backbone, dino do not need this
    # def _get_pos_embed(self, pos_embed, H, W):
    #     pos_embed = pos_embed.reshape(
    #         1, self.pretrain_size[0] // self.patch_size, self.pretrain_size[1] // self.patch_size, -1
    #     ).permute(0, 3, 1, 2)
    #     pos_embed = (
    #         F.interpolate(pos_embed, size=(H, W), mode="bicubic", align_corners=False)
    #         .reshape(1, -1, H * W)
    #         .permute(0, 2, 1)
    #     )
    #     return pos_embed

    def _init_deform_weights(self, m):
        if isinstance(m, MSDeformAttn):
            m._reset_parameters()

    def _add_level_embed(self, c2, c3, c4):
        c2 = c2 + self.level_embed[0]
        c3 = c3 + self.level_embed[1]
        c4 = c4 + self.level_embed[2]
        return c2, c3, c4

    def forward(self, x, depth):
        _, _, h, w = x.shape
        _, _, h_d, w_d = depth.shape
        if h_d != h or w_d != w:
            depth = F.interpolate(depth, size=(h, w), mode="bilinear", align_corners=True)
        # depth_subs = torch.rand_like(depth).to(device="cuda")
        # x_subs = torch.rand_like(x).to(device="cuda")
        deform_inputs1, deform_inputs2 = deform_inputs(x, self.patch_size)
        
        
        # SPM forward
        c1, c2, c3, c4 = self.spm(x, depth)
        c2, c3, c4 = self._add_level_embed(c2, c3, c4)

        c = torch.cat([c2, c3, c4], dim=1)

        # Code for matching with oss
        H_c, W_c = x.shape[2] // 16, x.shape[3] // 16
        H_toks, W_toks = x.shape[2] // self.patch_size, x.shape[3] // self.patch_size
        bs, C, h, w = x.shape

        # with torch.autocast("cuda", torch.bfloat16):
        #     with torch.no_grad():
        #         all_layers = self.backbone.get_intermediate_layers(
        #             x, n=self.interaction_indexes, return_class_token=False)
        
        all_layers = self.backbone.get_intermediate_layers(
                    x, n=self.interaction_indexes, return_class_token=False)

        x_for_shape = all_layers[0] #x_for_shape, _ = all_layers[0]
        bs, _, dim = x_for_shape.shape
        del x_for_shape

        

        # cls, x = (
        #     x[
        #         :,
        #         :1,
        #     ],
        #     x[
        #         :,
        #         5:,
        #     ],
        # )


        rope_sincos = self.rope_embed(H=H_c * 4, W=W_c * 4)
        # rope_sincos = self.rope_embed(H=H_c, W=W_c)
        # pseudo depth forward
        depth_feat = self.pseudo_depth_extractor(depth)
        depth_feat = depth_feat.view(bs, dim, -1).transpose(1, 2)
        # Apply RoPE to depth_feat using the same rope_sincos from backbone
        depth_feat = apply_rope_to_depth_feat(depth_feat, rope_sincos, num_heads=self.backbone.num_heads)
        
        outs = list()
        for i, layer in enumerate(self.interactions):
            # cls 没用到
            x = all_layers[i] # x, cls = all_layers[i]             
            
            outs.append(x.transpose(1, 2).view(bs, dim, H_toks, W_toks).contiguous())
            # x = self.backbone_dropout(x)
            # test: add depth 
            # print("|| mean abs x:", x.abs().mean().item(),
            #         "mean abs depth_feat:", depth_feat.abs().mean().item(),
            #         "ratio x/depth_feat:", (x.abs().mean()/ (depth_feat.abs().mean()+1e-12)).item())
            # x = x + depth_feat
            # depth_feat = self.pdca_dropout(depth_feat)
            _, c = layer(
                x,
                c,
                # cls
                deform_inputs1,
                deform_inputs2,
                H_c,
                W_c,
                H_toks,
                W_toks,
                depth_feat,
            )
            

        # Split & Reshape
        c2 = c[:, 0 : c2.size(1), :]
        c3 = c[:, c2.size(1) : c2.size(1) + c3.size(1), :]
        c4 = c[:, c2.size(1) + c3.size(1) :, :]

        c2 = c2.transpose(1, 2).view(bs, dim, H_c * 2, W_c * 2).contiguous()
        c3 = c3.transpose(1, 2).view(bs, dim, H_c, W_c).contiguous()
        c4 = c4.transpose(1, 2).view(bs, dim, H_c // 2, W_c // 2).contiguous()
        c1 = self.up(c2) + c1
        # c1 = self.refine(F.interpolate(c2, size=(H_c * 4, W_c * 4), mode="bilinear", align_corners=False)) + c1

        if self.add_vit_feature:
            x1, x2, x3, x4 = outs
            # x1_subs = torch.rand_like(x1).to(device="cuda")
            # x2_subs = torch.rand_like(x2).to(device="cuda")
            # x3_subs = torch.rand_like(x3).to(device="cuda")
            # x4_subs = torch.rand_like(x4).to(device="cuda")

            # c1_subs = torch.rand_like(c1).to(device="cuda")
            # c2_subs = torch.rand_like(c2).to(device="cuda")
            # c3_subs = torch.rand_like(c3).to(device="cuda")
            # c4_subs = torch.rand_like(c4).to(device="cuda")

            x1 = F.interpolate(x1, size=(4 * H_c, 4 * W_c), mode="bilinear", align_corners=False)
            x2 = F.interpolate(x2, size=(2 * H_c, 2 * W_c), mode="bilinear", align_corners=False)
            x3 = F.interpolate(x3, size=(1 * H_c, 1 * W_c), mode="bilinear", align_corners=False)
            x4 = F.interpolate(x4, size=(H_c // 2, W_c // 2), mode="bilinear", align_corners=False)
            # test debug
            # print("|| mean abs c1:", c1.abs().mean().item(),
            #         "mean abs x1:", x1.abs().mean().item(),
            #         "ratio c1/x1:", (c1.abs().mean()/ (x1.abs().mean()+1e-12)).item())


            c1, c2, c3, c4 = c1 + x1, c2 + x2, c3 + x3, c4 + x4

        # Final Norm
        f1 = self.norm1(c1)
        f2 = self.norm2(c2)
        f3 = self.norm3(c3)
        f4 = self.norm4(c4)
        # print("f1", f1.shape)
        # print("f2", f2.shape)
        # print("f3", f3.shape)
        # print("f4", f4.shape)
        # print("H_c", H_c)
        # print("W_c", W_c)
        # print("H_toks", H_toks)
        # print("W_toks", W_toks)

        return {"1": f1, "2": f2, "3": f3, "4": f4}
