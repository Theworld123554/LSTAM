import torch
import torch.nn as nn

class SparseFuseGate(nn.Module):
    """Per-voxel fusion gate between two sparse feature tensors."""
    def __init__(self, channels: int, bias_init: float = -2.0, use_ln: bool = True):
        super().__init__()
        self.ln_base = nn.LayerNorm(channels) if use_ln else nn.Identity()
        self.ln_hssm = nn.LayerNorm(channels) if use_ln else nn.Identity()
        self.proj = nn.Linear(channels * 2, channels)
        nn.init.constant_(self.proj.bias, bias_init)
        self.last_gate = None

    def forward(self, f_base: torch.Tensor, f_hssm: torch.Tensor) -> torch.Tensor:
        fb = self.ln_base(f_base)
        fh = self.ln_hssm(f_hssm)
        gate = torch.sigmoid(self.proj(torch.cat([fb, fh], dim=-1)))
        self.last_gate = gate
        return f_base * (1 - gate) + f_hssm * gate

