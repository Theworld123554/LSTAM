import torch
import torch.nn as nn

from .mamba_blocks import LongWindowMamba


class SpatialSS2D(nn.Module):
    """Bidirectional selective-scan over the 2D spatial Z-Y plane."""

    def __init__(self, channels: int, dropout: float = 0.1, use_checkpoint: bool = False):
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        self.scan_z = LongWindowMamba(
            channels,
            dropout=dropout,
            mask_mode="spatial",
            use_checkpoint=use_checkpoint,
        )
        self.scan_y = LongWindowMamba(
            channels,
            dropout=dropout,
            mask_mode="spatial",
            use_checkpoint=use_checkpoint,
        )
        self.fuse = nn.Linear(channels * 2, channels, bias=False)
        self.act = nn.SiLU()
        self.drop = nn.Dropout(dropout)
        self.res_scale = 0.7
        self.out_norm = nn.LayerNorm(channels)

    def forward(self, planes: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        if planes.numel() == 0:
            return planes.new_zeros(planes.shape)

        if mask is None:
            mask = torch.ones(planes.shape[:3], dtype=torch.bool, device=planes.device)

        mask = mask.to(device=planes.device, dtype=torch.bool)
        planes = self.norm(planes)
        residual = planes

        n, z, y, c = planes.shape

        col_seq = planes.permute(0, 2, 1, 3).reshape(-1, z, c)
        col_mask = mask.permute(0, 2, 1).reshape(-1, z)
        col_out = self.scan_z(col_seq, col_mask)
        col_out = col_out.reshape(n, y, z, c).permute(0, 2, 1, 3)

        row_seq = planes.reshape(-1, y, c)
        row_mask = mask.reshape(-1, y)
        row_out = self.scan_y(row_seq, row_mask)
        row_out = row_out.reshape(n, z, y, c)

        fused = torch.cat([col_out, row_out], dim=-1)
        fused = self.act(self.fuse(fused))
        fused = self.drop(fused)
        mask_exp = mask.unsqueeze(-1).to(fused.dtype)
        update = fused * mask_exp
        out = residual + self.res_scale * update
        out = self.out_norm(out)
        return out * mask_exp
