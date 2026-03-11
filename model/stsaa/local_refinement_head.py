import torch
import torch.nn as nn


class DropPath(nn.Module):
    """Stochastic depth per sample (when applied in main path of residual blocks)."""

    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x

        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.dim() - 1)
        random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
        return x.div(keep_prob) * random_tensor


class LocalRefinement1DHead(nn.Module):
    def __init__(self, channels: int, k: int = 5):
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        self.in_proj = nn.Linear(channels, 2 * channels, bias=False)
        self.dw_multi = nn.Conv1d(channels, channels, kernel_size=k,
                                  padding=k // 2, groups=channels, bias=True)
        self.dw_single = nn.Conv1d(channels, channels, kernel_size=k,
                                   padding=k // 2, groups=channels, bias=True)
        self.act = nn.SiLU()
        self.sig = nn.Sigmoid()
        self.out_proj = nn.Linear(channels, channels, bias=False)

    def _pack_preserve_order(self, x, mask):
        # Valid steps keep their time index; invalid steps are pushed to the end.
        N, L, C = x.shape
        pos = torch.arange(L, device=x.device).unsqueeze(0).expand(N, -1)
        sort_key = torch.where(mask, pos, L + pos)
        idx = sort_key.argsort(dim=1)  # Valid steps come first while preserving temporal order.
        lengths = mask.sum(1)          # Effective length per sequence.
        Lmax = int(lengths.max().item()) if lengths.numel() > 0 else 0
        if Lmax == 0:
            # Safe return for fully empty sequences.
            return x.new_zeros(N, 0, C), idx[:, :0], lengths, Lmax
        pick = idx[:, :Lmax]
        pack = x.gather(1, pick[..., None].expand(-1, -1, C))
        return pack, pick, lengths, Lmax

    def forward(self, x, mask):
        N, L, C = x.shape
        if L == 0 or not mask.any():
            return x.new_zeros(x.shape)

        pack, pick, lengths, Lmax = self._pack_preserve_order(x, mask)  # [N,Lmax,C]
        h = self.norm(pack)
        u, v = self.in_proj(h).chunk(2, dim=-1)                         # [N,Lmax,C], [N,Lmax,C]
        u = self.dw_multi(u.transpose(1, 2)).transpose(1, 2)            # [N,Lmax,C]
        v = self.act(self.dw_single(v.transpose(1, 2)).transpose(1, 2)) # [N,Lmax,C]
        y = self.act(self.sig(u) * v + u)                               # Gated fusion.
        y = self.out_proj(y)                                            # [N,Lmax,C]

        # Restore the original order and zero out empty steps.
        out = x.new_zeros(N, L, C)
        # Valid range inside the packed sequence.
        row = torch.arange(Lmax, device=x.device).unsqueeze(0).expand(N, -1)
        pack_mask = (row < lengths.unsqueeze(1)).unsqueeze(-1)          # [N,Lmax,1]
        y = y * pack_mask
        out.scatter_(1, pick[..., None].expand(-1, -1, C), y)
        out = out * mask.unsqueeze(-1).to(out.dtype)
        return out


class LocalRefinement2DHead(nn.Module):
    """2D local refinement with stacked depthwise convolutions and an MLP residual."""

    def __init__(
        self,
        channels: int,
        kernel_sizes: tuple[int, int] | list[int] = (5, 3),
        dilations: tuple[int, int] | list[int] = (1, 2),
        hidden_mult: int = 4,
        drop_path_rate: float = 0.0,
    ):
        super().__init__()
        if len(kernel_sizes) != len(dilations):
            raise ValueError("kernel_sizes and dilations must have the same length")

        self.norm = nn.LayerNorm(channels)
        self.in_proj = nn.Linear(channels, 2 * channels, bias=False)

        self.dw_multi = nn.ModuleList()
        self.dw_single = nn.ModuleList()
        for k, d in zip(kernel_sizes, dilations):
            padding = (k // 2) * d
            self.dw_multi.append(
                nn.Conv2d(
                    channels,
                    channels,
                    kernel_size=k,
                    padding=padding,
                    dilation=d,
                    groups=channels,
                    bias=True,
                )
            )
            self.dw_single.append(
                nn.Conv2d(
                    channels,
                    channels,
                    kernel_size=k,
                    padding=padding,
                    dilation=d,
                    groups=channels,
                    bias=True,
                )
            )

        self.act = nn.SiLU()
        self.sig = nn.Sigmoid()
        self.out_proj = nn.Linear(channels, channels, bias=False)

        hidden_dim = int(channels * hidden_mult)
        self.mlp = nn.Sequential(
            nn.LayerNorm(channels),
            nn.Linear(channels, hidden_dim, bias=False),
            nn.SiLU(),
            nn.Linear(hidden_dim, channels, bias=False),
        )
        self.drop_path = DropPath(drop_path_rate)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        # x: [N, Z, Y, C], mask: [N, Z, Y]
        if x.numel() == 0:
            return x.new_zeros(x.shape)

        if mask is None:
            mask = torch.ones(x.shape[:3], dtype=torch.bool, device=x.device)

        identity = x * mask.unsqueeze(-1).to(x.dtype)
        x = self.norm(x)
        u, v = self.in_proj(x).chunk(2, dim=-1)

        u = u.permute(0, 3, 1, 2)  # [N, C, Z, Y]
        v = v.permute(0, 3, 1, 2)
        mask_f = mask.unsqueeze(1).to(dtype=u.dtype)
        u = u * mask_f
        v = v * mask_f

        for dw_u, dw_v in zip(self.dw_multi, self.dw_single):
            u = self.act(dw_u(u))
            v = self.act(dw_v(v))

        y = self.act(self.sig(u) * v + u)
        y = y.permute(0, 2, 3, 1)
        y = self.out_proj(y)

        y = y * mask.unsqueeze(-1).to(y.dtype)
        y = identity + self.drop_path(self.mlp(y))

        return y * mask.unsqueeze(-1).to(y.dtype)