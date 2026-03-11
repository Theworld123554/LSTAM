import math
import torch
import torch.nn as nn
import spconv.pytorch as spconv
from mamba_ssm import Mamba


class AxialMamba3D(spconv.SparseModule):
    """
    Axial Mamba over Z, Y, and X with occupancy-aware masked updates.
    """

    def __init__(
        self,
        channel,
        in_sptial_size,
        att_sptial_size=(11, 9, 8),
        indice_key='ax',
        use_dwconv: bool = True,
        post_res_act: bool = True,
    ):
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

        self.use_dwconv = bool(use_dwconv)
        if self.use_dwconv:
            self.dwconv_z = nn.Conv1d(channel, channel, kernel_size=3, padding=1, groups=channel, bias=False)
            self.dwconv_y = nn.Conv1d(channel, channel, kernel_size=3, padding=1, groups=channel, bias=False)
            self.dwconv_x = nn.Conv1d(channel, channel, kernel_size=3, padding=1, groups=channel, bias=False)
            self.dw_scale_z = nn.Parameter(torch.zeros(1))
            self.dw_scale_y = nn.Parameter(torch.zeros(1))
            self.dw_scale_x = nn.Parameter(torch.zeros(1))

        self.inver_layer = nn.ModuleList([
            spconv.SparseInverseConv3d(channel, channel, kernel_size=(2, 2, 4),
                                       indice_key=indice_key + str(int(maxpool_num - 1) - i),
                                       bias=False)
            for i in range(maxpool_num)
        ])
        self.conv = spconv.SubMConv3d(channel, channel, 1, stride=1, padding=1, bias=False)
        self.post_norm = nn.LayerNorm(channel)

        self.res_scale = 0.5
        self.res_up_act = nn.SiLU()
        self.res_act = nn.SiLU() if post_res_act else nn.Identity()
        self.axis_res_gate = None
        self.final_res_gate = nn.Parameter(torch.zeros(1)) if post_res_act else None

    def _axis_pass(self, dense, axis, mask_seq=None):
        """
        dense: [B, C, Z, Y, X]
        axis: 'Z' | 'Y' | 'X'
        mask_seq: optional [N_seq, L, 1] aligned to the sequence layout
        """
        B, C, Z, Y, X = dense.shape
        if axis == 'Z':
            seq = dense.permute(0, 3, 4, 2, 1).contiguous().view(-1, Z, C)
            seq_in = seq
            x = self.norm(seq)
            with torch.cuda.amp.autocast(enabled=False):
                y = self.mz(x.to(torch.float32))
                if self.use_dwconv:
                    conv_in = seq_in.permute(0, 2, 1).to(torch.float32)
                    scale = torch.tanh(self.dw_scale_z)
                    y = y + scale * self.dwconv_z(conv_in).permute(0, 2, 1)
            upd = self.res_up_act(y).to(seq.dtype) * self.res_scale
            if mask_seq is not None:
                upd = upd * mask_seq.to(upd.dtype)
            seq = seq_in + upd
            return seq.view(B, Y, X, Z, C).permute(0, 4, 3, 1, 2).contiguous()

        if axis == 'Y':
            seq = dense.permute(0, 2, 4, 3, 1).contiguous().view(-1, Y, C)
            seq_in = seq
            x = self.norm(seq)
            with torch.cuda.amp.autocast(enabled=False):
                y = self.my(x.to(torch.float32))
                if self.use_dwconv:
                    conv_in = seq_in.permute(0, 2, 1).to(torch.float32)
                    scale = torch.tanh(self.dw_scale_y)
                    y = y + scale * self.dwconv_y(conv_in).permute(0, 2, 1)
            upd = self.res_up_act(y).to(seq.dtype) * self.res_scale
            if mask_seq is not None:
                upd = upd * mask_seq.to(upd.dtype)
            seq = seq_in + upd
            return seq.view(B, Z, X, Y, C).permute(0, 4, 1, 3, 2).contiguous()

        if axis == 'X':
            seq = dense.permute(0, 2, 3, 4, 1).contiguous().view(-1, X, C)
            seq_in = seq
            x = self.norm(seq)
            with torch.cuda.amp.autocast(enabled=False):
                y = self.mx(x.to(torch.float32))
                if self.use_dwconv:
                    conv_in = seq_in.permute(0, 2, 1).to(torch.float32)
                    scale = torch.tanh(self.dw_scale_x)
                    y = y + scale * self.dwconv_x(conv_in).permute(0, 2, 1)
            upd = self.res_up_act(y).to(seq.dtype) * self.res_scale
            if mask_seq is not None:
                upd = upd * mask_seq.to(upd.dtype)
            seq = seq_in + upd
            return seq.view(B, Z, Y, X, C).permute(0, 4, 1, 2, 3).contiguous()

    def forward(self, x: spconv.SparseConvTensor):
        identity = x.features

        # 1) Downsample.
        y = x
        for pool in self.layers:
            y = pool(y)

        # 2) Densify and build the occupancy mask.
        dense = y.dense()
        B, C, Z, Y, X = dense.shape
        occ_mask = (dense.abs().sum(1, keepdim=True) > 0).float()

        # 3) Build axis-specific masks.
        z_mask_seq = occ_mask.permute(0, 3, 4, 2, 1).contiguous().view(-1, Z, 1)
        y_mask_seq = occ_mask.permute(0, 2, 4, 3, 1).contiguous().view(-1, Y, 1)
        x_mask_seq = occ_mask.permute(0, 2, 3, 4, 1).contiguous().view(-1, X, 1)

        # 4) Run axial Mamba from Z to Y to X.
        dense = self._axis_pass(dense, 'Z', z_mask_seq)
        dense = self._axis_pass(dense, 'Y', y_mask_seq)
        dense = self._axis_pass(dense, 'X', x_mask_seq)

        # 5) Write features back to sparse voxels.
        inds = y.indices.long()
        b, z, yy, xx = inds[:, 0], inds[:, 1], inds[:, 2], inds[:, 3]
        new_feat_low = dense[b, :, z, yy, xx]
        y = y.replace_feature(new_feat_low)

        # 6) Restore the original sparse resolution.
        for inv in self.inver_layer:
            y = inv(y)

        # 7) Apply the final residual update and projection.
        if self.final_res_gate is not None:
            res = y.features + identity
            gate = torch.tanh(self.final_res_gate)
            res = res + gate * (self.res_act(res) - res)
            y = y.replace_feature(res)
        else:
            y = y.replace_feature(self.res_act(y.features + identity))
        y = self.conv(y)
        y = y.replace_feature(self.post_norm(y.features))
        return y
