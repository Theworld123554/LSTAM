import math
import torch
import torch.nn as nn


class SdwimFuseGate(nn.Module):
    """
    Stage-2 sparse-domain fuse gate: combine the long-window baseline with
    short-window detail using Sigmoid gating.

    gate_mode='scalar': one gate per point -> [N, 1]
    gate_mode='group' : G gates per point -> [N, G] broadcast over channels
    """

    def __init__(
        self,
        channels: int,
        in_channels: int = None,
        gate_mode: str = "scalar",
        gate_groups: int = 4,
        gate_prior: float = 0.55,
    ):
        super().__init__()
        self.C = channels
        self.gate_mode = gate_mode
        self.G = max(1, int(gate_groups))
        if self.gate_mode == "group":
            assert channels % self.G == 0, f"channels {channels} must be divisible by gate_groups {self.G}"
            self.Cg = channels // self.G

        self.proj_ms = (
            nn.Linear(in_channels, channels, bias=False) if (in_channels and in_channels != channels) else None
        )
        self.norm_ms = nn.LayerNorm(channels)
        self.norm_long = nn.LayerNorm(channels)

        self.register_buffer("_alpha", torch.tensor(1.0))
        prior = float(gate_prior)
        self.bias = nn.Parameter(torch.tensor(math.log(prior / (1 - prior)), dtype=torch.float))

        if self.gate_mode == "scalar":
            hid = min(32, max(8, channels // 8))
            self.fc1 = nn.Linear(2, hid, bias=True)
            self.fc2 = nn.Linear(hid, 1, bias=True)
            nn.init.zeros_(self.fc2.weight)
            nn.init.zeros_(self.fc2.bias)
        else:
            hid = max(4, min(32, 2 * self.G))
            self.fc1g = nn.Linear(2, hid, bias=True)
            self.fc2g = nn.Linear(hid, 1, bias=True)
            nn.init.zeros_(self.fc2g.weight)
            nn.init.zeros_(self.fc2g.bias)

        self.act = nn.SiLU(inplace=True)
        self.last_gate_mean = None
        self.last_logits_std = None
        self.last_delta_mean = None
        # Runtime statistics force device-to-host synchronization.  They are
        # disabled in no-grad inference by default and can be explicitly
        # re-enabled for diagnostic runs.
        self.collect_inference_stats = False

    def set_alpha(self, value: float):
        """Update the temperature of the fuse gate."""
        self._alpha.fill_(float(value))

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        if self.proj_ms is not None:
            a = self.proj_ms(a)

        a_n = self.norm_ms(a)
        delta = a - b

        if self.gate_mode == "scalar":
            s = a_n.mean(dim=-1, keepdim=True)                      # [N,1]
            d = delta.abs().mean(dim=-1, keepdim=True)              # [N,1]
            inp = torch.cat([s, d], dim=-1)                         # [N,2]
            logits = self.fc2(self.act(self.fc1(inp)))
            logits = torch.tanh(logits)
            g = torch.sigmoid(self._alpha * logits + self.bias)
            logits_stat = logits
        else:
            N, C = a_n.shape
            aG = a_n.view(N, self.G, self.Cg)
            deltaG = delta.view(N, self.G, self.Cg)
            sG = aG.mean(dim=-1)                 # [N,G]
            dG = deltaG.abs().mean(dim=-1)       # [N,G]
            inpG = torch.stack([sG, dG], dim=-1).view(N * self.G, 2)    # [N*G,2]
            logitsG = self.fc2g(self.act(self.fc1g(inpG))).view(N, self.G, 1)  # [N,G,1]
            logitsG = torch.tanh(logitsG)
            gG = torch.sigmoid(self._alpha * logitsG + self.bias)     # [N,G,1]
            g = gG.repeat_interleave(self.Cg, dim=-1).view(N, C)      # [N,C]
            logits_stat = logitsG

        # Keep the original two-subtraction autograd graph during training,
        # but reuse the already computed delta in inference.
        y = b + g * ((a - b) if torch.is_grad_enabled() else delta)

        if torch.is_grad_enabled() or self.collect_inference_stats:
            self.last_gate_mean = float(g.mean().detach().cpu())
            self.last_logits_std = float(logits_stat.std().detach().cpu())
            self.last_delta_mean = float(delta.abs().mean().detach().cpu())
        else:
            self.last_gate_mean = None
            self.last_logits_std = None
            self.last_delta_mean = None
        return y
