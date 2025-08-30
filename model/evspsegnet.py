import torch
import torch.nn as nn
import spconv.pytorch as spconv
import functools
from spconv.pytorch import functional as Fsp
from model.basemodel import GDBlock, Downsample_block
from lib.hais_ops import HAIS_OP
from configs.configs import cfg
import math
import os
from mamba_ssm import Mamba


# os.environ['CUDA_LAUNCH_BLOCKING'] = '1'

# class patch_attention(spconv.SparseModule,):
#     def __init__(self, channel,in_sptial_size,att_sptial_size=(11,9,8),indice_key='pa1'):
#         super(patch_attention, self).__init__()
#         maxpool_num = math.log2(int(in_sptial_size[0]/att_sptial_size[0]))
#         self.layers = nn.ModuleList()
#         for i in range(int(maxpool_num)):
#             self.layers.append(spconv.SparseMaxPool3d((2,2,4),stride=(2,2,4),indice_key=indice_key+str(i)))

#         self.multihead_attn=nn.MultiheadAttention(embed_dim=channel,num_heads=1)
#         self.inver_layer=nn.ModuleList()
#         for i in range(int(maxpool_num)):
#             self.inver_layer.append(spconv.SparseInverseConv3d(channel, channel, (2,2,4), indice_key=indice_key+str(int(maxpool_num-1)-i), bias=False,))
#         self.conv = spconv.SubMConv3d(channel, channel, 1, stride=1, padding=1, bias=False,)

#     def forward(self, x):
#         identity = x.features
#         for m in self.layers:
#             x=m(x)
#         x_features = x.features.unsqueeze(0)
#         attn_output, attn_weight = self.multihead_attn(query=x_features, key=x_features, value=x_features)# attn_output的形状是(序列长度, 批大小, 特征数量)
#         attn_output = attn_output.squeeze(0)
#         x = x.replace_feature(attn_output)
#         for m in self.inver_layer:
#             x=m(x)
#         x = x.replace_feature(x.features + identity)
#         x = self.conv(x)

#         return x


# mamba


# class TemporalMamba1D(nn.Module):
#     """
#     稳定版 Mamba：PreNorm + FP32 计算 + 残差缩放 + Dropout
#     输入: [N_seq, L, C]  输出: [N_seq, L, C]
#     """
#
#     def __init__(self, d_model, d_state=16, expand=2, dropout=0.1, res_scale=0.5):
#     super().__init__()
#     self.norm = nn.LayerNorm(d_model)
#     self.mamba = Mamba(d_model=d_model, d_state=d_state, expand=expand)
#     self.drop = nn.Dropout(dropout)
#     self.res_scale = res_scale
#
#     # 确保 Mamba 的参数常驻 float32（混合精度更稳）
#     self.mamba.to(dtype=torch.float32)
#
#     def forward(self, x):  # x: [N, L, C]
#     x_in = x
#     x = self.norm(x)  # Pre-Norm
#
#     # 强制 FP32 计算，避免 AMP 下的 NaN
#     with torch.cuda.amp.autocast(enabled=False):
#         x32 = x.to(torch.float32)
#         y32 = self.mamba(x32)  # [N, L, C] float32
#     y = y32.to(x_in.dtype)
#     y = self.drop(y)
#     return x_in + self.res_scale * y  # 残差缩放 0.5


class BiDirTemporalMamba(nn.Module):
    """
    双向时序 Mamba：沿序列双向建模，再拼接回投；支持 mask 门控残差更新
    输入:  x  [N, L, C]
          mask 可选 [N, L] 或 [N, L, 1]，1 表示该步有体素；0 表示空步（更新置零）
    输出:  [N, L, C]
    """
    def __init__(self, d_model, d_state=16, expand=2, dropout=0.1, res_scale=0.5):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.fwd = Mamba(d_model=d_model, d_state=d_state, expand=expand)
        self.bwd = Mamba(d_model=d_model, d_state=d_state, expand=expand)
        self.proj = nn.Linear(d_model * 2, d_model)
        self.drop = nn.Dropout(dropout)
        self.res_scale = res_scale
        self.gate = nn.Sequential(nn.Linear(d_model, d_model), nn.Sigmoid())
        for m in [self.fwd, self.bwd]:
            m.to(dtype=torch.float32)

    def forward(self, x, mask: torch.Tensor = None):  # x: [N, L, C]
        x_in = x
        x = self.norm(x)
        with torch.cuda.amp.autocast(enabled=False):
            y_f = self.fwd(x.to(torch.float32))                   # [N, L, C]
            y_b = self.bwd(torch.flip(x, dims=[1]).to(torch.float32))
            y_b = torch.flip(y_b, dims=[1])
            y = torch.cat([y_f, y_b], dim=-1)                    # [N, L, 2C]
            y = self.proj(y).to(x_in.dtype)                      # [N, L, C]
        gate = self.gate(x)
        upd = self.drop(y) * self.res_scale * gate               # 残差更新 + 门控
        if mask is not None:
            if mask.dim() == 2:  # [N, L]
                mask = mask.unsqueeze(-1)
            upd = upd * mask.to(upd.dtype)                       # 仅在占用步更新
        return x_in + upd



class AxialMamba3D(spconv.SparseModule):
    """
    轴向 Mamba：Z→Y→X 三轴依次建模；在稠密化后对空体素步做门控，避免空步参与更新
    """
    def __init__(self, channel, in_sptial_size, att_sptial_size=(11, 9, 8), indice_key='ax'):
        super().__init__()
        maxpool_num = int(math.log2(int(in_sptial_size[0] / att_sptial_size[0])))

        self.layers = nn.ModuleList([
            spconv.SparseMaxPool3d(kernel_size=(2, 2, 4), stride=(2, 2, 4),
                                   indice_key=indice_key + str(i))
            for i in range(maxpool_num)
        ])

        self.norm = nn.LayerNorm(channel)
        self.mz = Mamba(d_model=channel, d_state=16, expand=2)
        self.my = Mamba(d_model=channel, d_state=16, expand=2)
        self.mx = Mamba(d_model=channel, d_state=16, expand=2)
        for m in [self.mz, self.my, self.mx]:
            m.to(dtype=torch.float32)

        self.gate_z = nn.Sequential(nn.Linear(channel, channel), nn.Sigmoid())
        self.gate_y = nn.Sequential(nn.Linear(channel, channel), nn.Sigmoid())
        self.gate_x = nn.Sequential(nn.Linear(channel, channel), nn.Sigmoid())

        self.inver_layer = nn.ModuleList([
            spconv.SparseInverseConv3d(channel, channel, kernel_size=(2, 2, 4),
                                       indice_key=indice_key + str(int(maxpool_num - 1) - i),
                                       bias=False)
            for i in range(maxpool_num)
        ])
        self.conv = spconv.SubMConv3d(channel, channel, 1, stride=1, padding=1, bias=False)

        self.drop = nn.Dropout(0.1)
        self.res_scale = 0.5

    def _axis_pass(self, dense, axis, mask_seq=None):
        """
        dense:   [B, C, Z, Y, X]
        axis:    'Z' | 'Y' | 'X'
        mask_seq: 可选 [N_seq, L, 1]（与该轴的序列布局一致）
        """
        B, C, Z, Y, X = dense.shape
        if axis == 'Z':
            seq = dense.permute(0, 3, 4, 2, 1).contiguous().view(-1, Z, C)   # [B*Y*X, Z, C]
            seq_in = seq
            x = self.norm(seq)
            with torch.cuda.amp.autocast(enabled=False):
                y = self.mz(x.to(torch.float32))
            gate = self.gate_z(x)
            upd = self.drop(y).to(seq.dtype) * self.res_scale * gate
            if mask_seq is not None:
                upd = upd * mask_seq.to(upd.dtype)
            seq = seq_in + upd
            return seq.view(B, Y, X, Z, C).permute(0, 4, 3, 1, 2).contiguous()

        if axis == 'Y':
            seq = dense.permute(0, 2, 4, 3, 1).contiguous().view(-1, Y, C)   # [B*Z*X, Y, C]
            seq_in = seq
            x = self.norm(seq)
            with torch.cuda.amp.autocast(enabled=False):
                y = self.my(x.to(torch.float32))
            gate = self.gate_y(x)
            upd = self.drop(y).to(seq.dtype) * self.res_scale * gate
            if mask_seq is not None:
                upd = upd * mask_seq.to(upd.dtype)
            seq = seq_in + upd
            return seq.view(B, Z, X, Y, C).permute(0, 4, 1, 3, 2).contiguous()

        if axis == 'X':
            seq = dense.permute(0, 2, 3, 4, 1).contiguous().view(-1, X, C)   # [B*Z*Y, X, C]
            seq_in = seq
            x = self.norm(seq)
            with torch.cuda.amp.autocast(enabled=False):
                y = self.mx(x.to(torch.float32))
            gate = self.gate_x(x)
            upd = self.drop(y).to(seq.dtype) * self.res_scale * gate
            if mask_seq is not None:
                upd = upd * mask_seq.to(upd.dtype)
            seq = seq_in + upd
            return seq.view(B, Z, Y, X, C).permute(0, 4, 1, 2, 3).contiguous()

    def forward(self, x: spconv.SparseConvTensor):
        identity = x.features

        # 1) 下采样
        y = x
        for pool in self.layers:
            y = pool(y)

        # 2) 稠密化 + 占用掩码（非空体素为 1）
        dense = y.dense()                                   # [B, C, Z, Y, X]
        B, C, Z, Y, X = dense.shape
        occ_mask = (dense.abs().sum(1, keepdim=True) > 0).float()  # [B,1,Z,Y,X]

        # 3) 轴向序列专属 mask
        z_mask_seq = occ_mask.permute(0, 3, 4, 2, 1).contiguous().view(-1, Z, 1)  # [B*Y*X,Z,1]
        y_mask_seq = occ_mask.permute(0, 2, 4, 3, 1).contiguous().view(-1, Y, 1)  # [B*Z*X,Y,1]
        x_mask_seq = occ_mask.permute(0, 2, 3, 4, 1).contiguous().view(-1, X, 1)  # [B*Z*Y,X,1]

        # 4) 轴向 Mamba：Z -> Y -> X（带门控）
        dense = self._axis_pass(dense, 'Z', z_mask_seq)
        dense = self._axis_pass(dense, 'Y', y_mask_seq)
        dense = self._axis_pass(dense, 'X', x_mask_seq)

        # 5) 写回低分辨率稀疏体素
        inds = y.indices.long()  # [N_low, 4] (b, z, y, x)
        b, z, yy, xx = inds[:, 0], inds[:, 1], inds[:, 2], inds[:, 3]
        new_feat_low = dense[b, :, z, yy, xx]
        y = y.replace_feature(new_feat_low)

        # 6) 逆卷积逐级还原
        for inv in self.inver_layer:
            y = inv(y)

        # 7) 残差 + 1x1x1
        y = y.replace_feature(y.features + identity)
        y = self.conv(y)
        return y


class patch_attention(spconv.SparseModule):
    def __init__(self, channel, in_sptial_size, att_sptial_size=(11, 9, 8), indice_key='pa1'):
        super(patch_attention, self).__init__()
        maxpool_num = int(math.log2(int(in_sptial_size[0] / att_sptial_size[0])))

        self.layers = nn.ModuleList([
            spconv.SparseMaxPool3d(kernel_size=(2, 2, 4), stride=(2, 2, 4),
                                   indice_key=indice_key + str(i))
            for i in range(maxpool_num)
        ])

        # 双向时间 Mamba（保持你原先超参）
        self.temporal = BiDirTemporalMamba(
            d_model=channel, d_state=16, expand=2, dropout=0.1, res_scale=0.5
        )

        self.inver_layer = nn.ModuleList([
            spconv.SparseInverseConv3d(channel, channel, kernel_size=(2, 2, 4),
                                       indice_key=indice_key + str(int(maxpool_num - 1) - i),
                                       bias=False)
            for i in range(maxpool_num)
        ])
        self.conv = spconv.SubMConv3d(channel, channel, 1, stride=1, padding=1, bias=False)

    def forward(self, x: spconv.SparseConvTensor):
        identity = x.features

        # 1) 下采样到小体素格
        y = x
        for pool in self.layers:
            y = pool(y)

        # 2) 稠密化 + 占用掩码
        dense = y.dense()                                         # [B, C, Z, Y, X]
        B, C, Z, Y, X = dense.shape
        occ_mask = (dense.abs().sum(1, keepdim=True) > 0).float() # [B,1,Z,Y,X]

        # 3) Z 轴序列建模（带门控）
        seq = dense.permute(0, 3, 4, 2, 1).contiguous().view(-1, Z, C)          # [B*Y*X,Z,C]
        z_mask_seq = occ_mask.permute(0, 3, 4, 2, 1).contiguous().view(-1, Z, 1) # [B*Y*X,Z,1]
        seq_out = self.temporal(seq, mask=z_mask_seq)

        # 4) 还原 [B, C, Z, Y, X]
        dense_out = seq_out.view(B, Y, X, Z, C).permute(0, 4, 3, 1, 2).contiguous()

        # 5) 写回低分辨率稀疏体素
        inds = y.indices.long()  # [N_low, 4] (b, z, y, x)
        b, z, yy, xx = inds[:, 0], inds[:, 1], inds[:, 2], inds[:, 3]
        new_feat_low = dense_out[b, :, z, yy, xx]
        y = y.replace_feature(new_feat_low)

        # 6) 逆卷积逐级还原
        for inv in self.inver_layer:
            y = inv(y)

        # 7) 残余 + 1x1x1
        y = y.replace_feature(y.features + identity)
        y = self.conv(y)
        return y



def post_act_block(in_channels, out_channels, kernel_size, indice_key=None, stride=1, padding=0,
                   conv_type='subm', norm_fn=None, algo=None, dilations=[1, 2, 3, 4], ad_channels=16):
    if conv_type == 'subm':
        conv = spconv.SubMConv3d(in_channels, out_channels, kernel_size, bias=False, indice_key=indice_key, algo=algo)
    elif conv_type == 'spconv':
        conv = spconv.SparseConv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding,
                                   bias=False, indice_key=indice_key, algo=algo)
    elif conv_type == 'inverseconv':
        conv = spconv.SparseInverseConv3d(in_channels, out_channels, kernel_size, indice_key=indice_key, bias=False,
                                          algo=algo)
    elif conv_type == 'gd':
        conv = GDBlock(in_channels, out_channels, kernel_size, stride, norm_fn, dilations=dilations,
                       indice_key=indice_key, bias=False, ad_channels=ad_channels)

    else:
        raise NotImplementedError

    m = spconv.SparseSequential(
        conv,
        norm_fn(out_channels),
        nn.ReLU(),
    )

    return m


class SparseBasicBlock(spconv.SparseModule):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None, indice_key=None, norm_fn=None):
        super(SparseBasicBlock, self).__init__()
        self.conv1 = spconv.SubMConv3d(
            inplanes, planes, kernel_size=3, stride=stride, padding=1, bias=False, indice_key=indice_key
        )
        self.bn1 = norm_fn(planes)
        self.relu = nn.ReLU()
        self.conv2 = spconv.SubMConv3d(
            planes, planes, kernel_size=3, stride=1, padding=1, bias=False, indice_key=indice_key
        )
        self.bn2 = norm_fn(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x.features

        assert x.features.dim() == 2, 'x.features.dim()=%d' % x.features.dim()

        out = self.conv1(x)
        out = out.replace_feature(self.bn1(out.features))
        out = out.replace_feature(self.relu(out.features))

        out = self.conv2(out)
        out = out.replace_feature(self.bn2(out.features))

        if self.downsample is not None:
            identity = self.downsample(x)

        out = out.replace_feature(out.features + identity)
        out = out.replace_feature(self.relu(out.features))

        return out


class evspsegnet(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        input_channels = cfg.input_channel
        width = cfg.width

        norm_fn = functools.partial(nn.BatchNorm1d, eps=1e-3, momentum=0.01)

        self.conv_input = spconv.SparseSequential(
            spconv.SubMConv3d(input_channels, width, 3, padding=1, bias=False, indice_key='subm1'),
            norm_fn(width),
            nn.ReLU(),
        )
        block = post_act_block

        self.conv1 = spconv.SparseSequential(
            block(width, width, 3, norm_fn=norm_fn, padding=1, indice_key='subm1', conv_type='gd'),
        )

        self.conv2 = spconv.SparseSequential(
            block(width, 2 * width, 3, norm_fn=norm_fn, stride=[2, 2, 4], padding=1, indice_key='spconv2',
                  conv_type='spconv'),
            block(2 * width, 2 * width, 3, norm_fn=norm_fn, padding=1, indice_key='subm2', conv_type='gd',
                  ad_channels=16),
        )
        self.pa2 = patch_attention(2 * width, (176, 144, 2048), indice_key='pa2')
        self.axm2 = AxialMamba3D(2 * width, (176, 144, 2048), indice_key='ax2')
        self.fuse_gate2 = nn.Parameter(torch.zeros(2 * width))

        self.conv3 = spconv.SparseSequential(

            block(2 * width, 4 * width, 3, norm_fn=norm_fn, stride=[2, 2, 4], padding=1, indice_key='spconv3',
                  conv_type='spconv'),
            block(4 * width, 4 * width, 3, norm_fn=norm_fn, padding=1, indice_key='subm3', conv_type='gd',
                  ad_channels=8),
        )
        self.pa3 = patch_attention(4 * width, (88, 72, 512), indice_key='pa3')
        self.axm3 = AxialMamba3D(4 * width, (88, 72, 512), indice_key='ax3')
        self.fuse_gate3 = nn.Parameter(torch.zeros(4 * width))

        self.conv4 = spconv.SparseSequential(

            block(4 * width, 4 * width, 3, norm_fn=norm_fn, stride=[2, 2, 4], padding=1, indice_key='spconv4',
                  conv_type='spconv'),
            block(4 * width, 4 * width, 3, norm_fn=norm_fn, padding=1, indice_key='subm4', conv_type='gd',
                  ad_channels=0),
        )
        self.pa4 = patch_attention(4 * width, (44, 36, 256), indice_key='pa4')
        self.axm4 = AxialMamba3D(4 * width, (44, 36, 256), indice_key='ax4')
        self.fuse_gate4 = nn.Parameter(torch.zeros(4 * width))

        # decoder
        self.conv_up_t4 = SparseBasicBlock(4 * width, 4 * width, indice_key='subm4', norm_fn=norm_fn)
        self.conv_up_m4 = block(8 * width, 4 * width, 3, norm_fn=norm_fn, padding=1, indice_key='subm4', conv_type='gd')
        self.inv_conv4 = block(4 * width, 4 * width, 3, norm_fn=norm_fn, indice_key='spconv4', conv_type='inverseconv')

        self.conv_up_t3 = SparseBasicBlock(4 * width, 4 * width, indice_key='subm3', norm_fn=norm_fn)
        self.conv_up_m3 = block(8 * width, 4 * width, 3, norm_fn=norm_fn, padding=1, indice_key='subm3', conv_type='gd')
        self.inv_conv3 = block(4 * width, 2 * width, 3, norm_fn=norm_fn, indice_key='spconv3', conv_type='inverseconv')

        self.conv_up_t2 = SparseBasicBlock(2 * width, 2 * width, indice_key='subm2', norm_fn=norm_fn)
        self.conv_up_m2 = block(4 * width, 2 * width, 3, norm_fn=norm_fn, indice_key='subm2', conv_type='gd')
        self.inv_conv2 = block(2 * width, width, 3, norm_fn=norm_fn, indice_key='spconv2', conv_type='inverseconv')

        self.conv_up_t1 = SparseBasicBlock(width, width, indice_key='subm1', norm_fn=norm_fn)
        self.conv_up_m1 = block(2 * width, width, 3, norm_fn=norm_fn, indice_key='subm1', conv_type='gd')

        self.conv5 = spconv.SparseSequential(
            block(width, width, 3, norm_fn=norm_fn, padding=1, indice_key='subm1', conv_type='gd')
        )

        self.semantic_linear = nn.Sequential(
            nn.Linear(width, 1),
            nn.Sigmoid()
        )

    def UR_block_forward(self, x_lateral, x_bottom, conv_t, conv_m, conv_inv):
        x_trans = conv_t(x_lateral)
        x = x_trans
        x = x.replace_feature(torch.cat((x_bottom.features, x_trans.features), dim=1))
        x_m = conv_m(x)
        x = self.channel_reduction(x, x_m.features.shape[1])
        x = x.replace_feature(x_m.features + x.features)
        x = conv_inv(x)
        return x

    @staticmethod
    def channel_reduction(x, out_channels):
        """
        Args:
            x: x.features (N, C1)
            out_channels: C2

        Returns:

        """
        features = x.features
        n, in_channels = features.shape
        assert (in_channels % out_channels == 0) and (in_channels >= out_channels)

        x = x.replace_feature(features.view(n, out_channels, -1).sum(dim=2))
        return x

    def forward(self, input):
        x = self.conv_input(input)
        x_conv1 = self.conv1(x)
        x_conv2 = self.conv2(x_conv1)
        y2_pa = self.pa2(x_conv2)
        y2_ax = self.axm2(x_conv2)
        gate2 = torch.sigmoid(self.fuse_gate2)
        fused2 = y2_pa.features * gate2 + y2_ax.features * (1 - gate2)
        x_conv2 = y2_pa.replace_feature(fused2)

        x_conv3 = self.conv3(x_conv2)
        y3_pa = self.pa3(x_conv3)
        y3_ax = self.axm3(x_conv3)
        gate3 = torch.sigmoid(self.fuse_gate3)
        fused3 = y3_pa.features * gate3 + y3_ax.features * (1 - gate3)
        x_conv3 = y3_pa.replace_feature(fused3)

        x_conv4 = self.conv4(x_conv3)
        y4_pa = self.pa4(x_conv4)
        y4_ax = self.axm4(x_conv4)
        gate4 = torch.sigmoid(self.fuse_gate4)
        fused4 = y4_pa.features * gate4 + y4_ax.features * (1 - gate4)
        x_conv4 = y4_pa.replace_feature(fused4)

        x_up4 = self.UR_block_forward(x_conv4, x_conv4, self.conv_up_t4, self.conv_up_m4, self.inv_conv4)
        x_up3 = self.UR_block_forward(x_conv3, x_up4, self.conv_up_t3, self.conv_up_m3, self.inv_conv3)
        x_up2 = self.UR_block_forward(x_conv2, x_up3, self.conv_up_t2, self.conv_up_m2, self.inv_conv2)
        x_up1 = self.UR_block_forward(x_conv1, x_up2, self.conv_up_t1, self.conv_up_m1, self.conv5)

        output = self.semantic_linear(x_up1.features)
        voxel = x_up1.replace_feature(output)
        return output, voxel



