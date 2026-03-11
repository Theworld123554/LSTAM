import math
import torch
import torch.nn as nn
import spconv.pytorch as spconv
from mamba_ssm import Mamba


class BiDirTemporalMamba(nn.Module):
    """
    Bidirectional temporal Mamba with masked residual updates.

    Input:
      x: [N, L, C]
      mask: optional [N, L] or [N, L, 1], where 1 marks valid steps
    Output:
      [N, L, C]
    """

    def __init__(self, d_model, d_state=16, expand=2, dropout=0.1, res_scale=0.5):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.fwd = Mamba(d_model=d_model, d_state=d_state, expand=expand)
        self.bwd = Mamba(d_model=d_model, d_state=d_state, expand=expand)
        self.proj = nn.Linear(d_model * 2, d_model)
        self.drop = nn.Dropout(dropout)
        self.res_scale = res_scale
        self.out_norm = nn.LayerNorm(d_model)
        for m in [self.fwd, self.bwd]:
            m.to(dtype=torch.float32)

    def forward(self, x, mask: torch.Tensor = None):
        x_in = x
        x = self.norm(x)
        with torch.cuda.amp.autocast(enabled=False):
            y_f = self.fwd(x.to(torch.float32))
            y_b = self.bwd(torch.flip(x, dims=[1]).to(torch.float32))
            y_b = torch.flip(y_b, dims=[1])
            y = torch.cat([y_f, y_b], dim=-1)
            y = self.proj(y).to(x_in.dtype)
        upd = self.drop(y) * self.res_scale
        if mask is not None:
            if mask.dim() == 2:
                mask = mask.unsqueeze(-1)
            upd = upd * mask.to(upd.dtype)
        upd = self.out_norm(upd)
        return x_in + upd


class TemporalMambaPyramid(spconv.SparseModule):
    def __init__(
        self,
        channel,
        in_sptial_size,
        att_sptial_size=(11, 9, 8),
        indice_key='pa1',
        use_dwconv: bool = False,
        post_res_act: bool = True,
    ):
        super(TemporalMambaPyramid, self).__init__()
        maxpool_num = int(math.log2(int(in_sptial_size[0] / att_sptial_size[0])))

        self.layers = nn.ModuleList([
            spconv.SparseMaxPool3d(kernel_size=(2, 2, 4), stride=(2, 2, 4),
                                   indice_key=indice_key + str(i))
            for i in range(maxpool_num)
        ])

        self.temporal = BiDirTemporalMamba(
            d_model=channel, d_state=16, expand=2, dropout=0.0, res_scale=0.5
        )

        self.use_dwconv = bool(use_dwconv)
        if self.use_dwconv:
            self.dwconv = nn.Conv3d(channel, channel, kernel_size=3, padding=1, groups=channel, bias=False)
            self.dw_scale = nn.Parameter(torch.zeros(1))

        self.inver_layer = nn.ModuleList([
            spconv.SparseInverseConv3d(channel, channel, kernel_size=(2, 2, 4),
                                       indice_key=indice_key + str(int(maxpool_num - 1) - i),
                                       bias=False)
            for i in range(maxpool_num)
        ])
        self.conv = spconv.SubMConv3d(channel, channel, 1, stride=1, padding=1, bias=False)
        self.res_act = nn.SiLU() if post_res_act else nn.Identity()
        self.dw_gate_act = torch.tanh
        self.res_gate = nn.Parameter(torch.zeros(1)) if post_res_act else None

    def forward(self, x: spconv.SparseConvTensor):
        identity = x.features

        # 1) Downsample to the low-resolution sparse grid.
        y = x
        for pool in self.layers:
            y = pool(y)

        # 2) Densify and build the occupancy mask.
        dense = y.dense()
        B, C, Z, Y, X = dense.shape
        occ_mask = (dense.abs().sum(1, keepdim=True) > 0).float()

        # 3) Model temporal sequences along the X axis.
        seq = dense.permute(0, 2, 3, 4, 1).contiguous().view(-1, X, C)
        x_mask_seq = occ_mask.permute(0, 2, 3, 4, 1).contiguous().view(-1, X, 1)
        seq_out = self.temporal(seq, mask=x_mask_seq)

        # 4) Restore dense layout.
        dense_out = seq_out.view(B, Z, Y, X, C).permute(0, 4, 1, 2, 3).contiguous()
        if self.use_dwconv:
            scale = self.dw_gate_act(self.dw_scale)
            dense_out = dense_out + scale * self.dwconv(dense_out)

        # 5) Write features back to sparse voxels.
        inds = y.indices.long()
        b, z, yy, xx = inds[:, 0], inds[:, 1], inds[:, 2], inds[:, 3]
        new_feat_low = dense_out[b, :, z, yy, xx]
        y = y.replace_feature(new_feat_low)

        # 6) Restore the original sparse resolution.
        for inv in self.inver_layer:
            y = inv(y)

        # 7) Residual update followed by the output projection.
        if self.res_gate is not None:
            upd = self.res_act(y.features)
            gate = self.dw_gate_act(self.res_gate)
            y = y.replace_feature(identity + gate * upd)
        else:
            y = y.replace_feature(identity + self.res_act(y.features))
        y = self.conv(y)
        return y


__all__ = ["BiDirTemporalMamba", "TemporalMambaPyramid"]
