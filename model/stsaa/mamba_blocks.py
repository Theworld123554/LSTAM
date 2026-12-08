import os
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.checkpoint import checkpoint

from mamba_ssm.ops.selective_scan_interface import selective_scan_fn as ssd_selective_scan_fn


class LongWindowMamba(nn.Module):
    """Bidirectional selective-scan SSM for long windows."""

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        dropout: float = 0.1,
        use_conv: bool = True,
        mask_mode: str = "temporal",
        use_checkpoint: bool = False,
        bc_from_input: bool = False,
        d_from_input: bool = False,
        init_mode: str = "zero",
        share_bidirectional_params: bool = True,
    ):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.use_conv = use_conv
        self.use_checkpoint = bool(use_checkpoint)
        self.bc_from_input = bool(bc_from_input)
        self.d_from_input = bool(d_from_input)
        self.share_bidirectional_params = bool(share_bidirectional_params)
        if use_conv:
            self.dwconv = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, groups=d_model)
        inner = d_model
        self.dt_proj = nn.Linear(d_model, d_model)
        self.delta_spatial = nn.Parameter(torch.zeros(inner))
        self.B = nn.Parameter(torch.zeros(inner, d_state))
        self.C = nn.Parameter(torch.zeros(inner, d_state))
        self.D = nn.Parameter(torch.zeros(inner))
        self.A_log = nn.Parameter(torch.zeros(inner, d_state))
        if self.bc_from_input:
            self.bc_proj = nn.Linear(d_model, 2 * inner * d_state)
        else:
            self.bc_proj = None
        if self.d_from_input:
            self.d_proj = nn.Linear(d_model, inner)
        else:
            self.d_proj = None

        if self.share_bidirectional_params:
            self.dt_proj_b = self.dt_proj
            self.delta_spatial_b = self.delta_spatial
            self.B_b = self.B
            self.C_b = self.C
            self.D_b = self.D
            self.A_log_b = self.A_log
            self.bc_proj_b = self.bc_proj
            self.d_proj_b = self.d_proj
        else:
            self.dt_proj_b = nn.Linear(d_model, d_model)
            self.delta_spatial_b = nn.Parameter(torch.zeros(inner))
            self.B_b = nn.Parameter(torch.zeros(inner, d_state))
            self.C_b = nn.Parameter(torch.zeros(inner, d_state))
            self.D_b = nn.Parameter(torch.zeros(inner))
            self.A_log_b = nn.Parameter(torch.zeros(inner, d_state))
            if self.bc_from_input:
                self.bc_proj_b = nn.Linear(d_model, 2 * inner * d_state)
            else:
                self.bc_proj_b = None
            if self.d_from_input:
                self.d_proj_b = nn.Linear(d_model, inner)
            else:
                self.d_proj_b = None
        self.out_proj = nn.Linear(inner * 2, d_model)
        self.act = nn.SiLU()
        self.drop = nn.Dropout(dropout)
        self.out_norm = nn.LayerNorm(d_model)
        self.d_state = d_state
        mask_mode = str(mask_mode).lower()
        if mask_mode not in {"temporal", "spatial"}:
            raise ValueError(f"Unsupported mask_mode '{mask_mode}'")
        self.mask_mode = mask_mode
        self._param_sets = {
            "fwd": self._make_param_set(
                dt_proj=self.dt_proj,
                delta_spatial=self.delta_spatial,
                B=self.B,
                C=self.C,
                D=self.D,
                A_log=self.A_log,
                bc_proj=self.bc_proj,
                d_proj=self.d_proj,
            ),
            "bwd": self._make_param_set(
                dt_proj=self.dt_proj_b,
                delta_spatial=self.delta_spatial_b,
                B=self.B_b,
                C=self.C_b,
                D=self.D_b,
                A_log=self.A_log_b,
                bc_proj=self.bc_proj_b,
                d_proj=self.d_proj_b,
            ),
        }
        self._init_parameters(init_mode)

    def _make_param_set(self, dt_proj, delta_spatial, B, C, D, A_log, bc_proj, d_proj):
        return {
            "dt_proj": dt_proj,
            "delta_spatial": delta_spatial,
            "B": B,
            "C": C,
            "D": D,
            "A_log": A_log,
            "bc_proj": bc_proj,
            "d_proj": d_proj,
        }

    def _init_parameters(self, init_mode: str):
        init_mode = str(init_mode).lower()
        if init_mode not in {"zero", "mamba"}:
            raise ValueError(f"Unsupported init_mode '{init_mode}'")
        self._init_param_set(self._param_sets["fwd"], init_mode)
        if not self.share_bidirectional_params:
            self._init_param_set(self._param_sets["bwd"], init_mode)

    def _init_param_set(self, params, init_mode: str):
        with torch.no_grad():
            if init_mode == "zero":
                params["delta_spatial"].zero_()
                params["B"].zero_()
                params["C"].zero_()
                params["D"].zero_()
                params["A_log"].zero_()
                if params["bc_proj"] is not None:
                    params["bc_proj"].weight.zero_()
                    params["bc_proj"].bias.zero_()
                if params["d_proj"] is not None:
                    params["d_proj"].weight.zero_()
                    params["d_proj"].bias.zero_()
                params["dt_proj"].weight.zero_()
                params["dt_proj"].bias.zero_()
                return

            # "mamba"-style: mildly negative A_log for stable decay, small random B/C, D biased to residual path.
            nn.init.trunc_normal_(params["B"], std=0.02)
            nn.init.trunc_normal_(params["C"], std=0.02)
            nn.init.ones_(params["D"])
            params["A_log"].fill_(-1.0)
            params["delta_spatial"].fill_(-1.0)
            nn.init.trunc_normal_(params["dt_proj"].weight, std=0.02)
            nn.init.constant_(params["dt_proj"].bias, -1.0)
            if params["bc_proj"] is not None:
                nn.init.trunc_normal_(params["bc_proj"].weight, std=0.02)
                nn.init.zeros_(params["bc_proj"].bias)
            if params["d_proj"] is not None:
                nn.init.trunc_normal_(params["d_proj"].weight, std=0.02)
                nn.init.zeros_(params["d_proj"].bias)

    def _call_ssd_kernel(self, u, delta, A, B, C_param, D, delta_bias=None):
        u_t = u.permute(0, 2, 1).contiguous()
        delta_t = delta.permute(0, 2, 1).contiguous()
        if delta_bias is not None:
            delta_bias_t = delta_bias.permute(0, 2, 1).contiguous()
        else:
            delta_bias_t = None
        y = ssd_selective_scan_fn(
            u=u_t,
            delta=delta_t,
            A=A,
            B=B,
            C=C_param,
            D=D,
            z=None,
            delta_bias=delta_bias_t,
        )
        return y.permute(0, 2, 1)

    def _selective_scan_python(
        self,
        x,
        mask,
        params,
        reverse: bool = False,
        delta_bias=None,
        initial_dt_carry=None,
    ):
        N, L, C = x.shape
        A = -torch.exp(params["A_log"]).to(x.dtype)               # [C, d_state]
        B_base = params["B"].to(x.dtype)
        C_base = params["C"].to(x.dtype)
        D_base = params["D"].to(x.dtype)
        if self.mask_mode == "spatial":
            delta_const = F.softplus(params["delta_spatial"]).to(x.dtype)
            delta = delta_const.view(1, 1, -1).expand(N, L, -1)
        else:
            dt_in = params["dt_proj"](x)
            if delta_bias is not None:
                dt_in = dt_in + delta_bias.to(dt_in.dtype)
            delta = F.softplus(dt_in)              # [N, L, C]

        if params["bc_proj"] is not None:
            bc = params["bc_proj"](x)  # [N, L, 2 * C * d_state]
            bc = bc.view(N, L, C, 2, self.d_state)
            B = B_base.view(1, 1, C, self.d_state) + bc[..., 0, :]
            C_param = C_base.view(1, 1, C, self.d_state) + bc[..., 1, :]
        else:
            B = B_base.view(1, 1, C, self.d_state).expand(N, L, -1, -1)
            C_param = C_base.view(1, 1, C, self.d_state).expand(N, L, -1, -1)

        if params["d_proj"] is not None:
            D = D_base.view(1, 1, C) + params["d_proj"](x)
        else:
            D = D_base.view(1, 1, C).expand(N, L, -1)

        h = torch.zeros(N, C, self.d_state, device=x.device, dtype=x.dtype)
        dt_acc = None
        use_temporal_mask = mask is not None and self.mask_mode == "temporal"
        if use_temporal_mask:
            dt_acc = torch.zeros(N, C, 1, device=x.device, dtype=x.dtype)
            if reverse and initial_dt_carry is not None:
                init = initial_dt_carry.to(dtype=x.dtype).view(N, C, 1)
                dt_acc = dt_acc + init
        outputs = []
        time_range = range(L - 1, -1, -1) if reverse else range(L)
        for t in time_range:
            xt = x[:, t]
            dt = delta[:, t].unsqueeze(-1)
            Bt = B[:, t]
            Ct = C_param[:, t]
            Dt = D[:, t]
            if mask is None:
                dt_eff = dt
                h = torch.exp(A * dt_eff) * h + Bt * xt.unsqueeze(-1)
                yt = (h * Ct).sum(-1) + Dt * xt
            else:
                mt = mask[:, t].unsqueeze(-1).to(x.dtype)
                mt_exp = mt.unsqueeze(-1)
                if self.mask_mode == "temporal":
                    dt_eff = dt + dt_acc
                else:
                    dt_eff = dt
                h_candidate = torch.exp(A * dt_eff) * h + Bt * xt.unsqueeze(-1)
                yt_candidate = (h_candidate * Ct).sum(-1) + Dt * xt
                yt = yt_candidate * mt
                h = h_candidate * mt_exp + h * (1.0 - mt_exp)
                if use_temporal_mask:
                    dt_acc = (dt_acc + dt) * (1.0 - mt_exp)
            outputs.append(yt)
        if reverse:
            outputs = outputs[::-1]
        return torch.stack(outputs, dim=1)  # [N, L, C]

    def _selective_scan_ssd(
        self,
        x,
        mask,
        params,
        reverse: bool = False,
        delta_bias=None,
        initial_dt_carry=None,
    ):
        if params["bc_proj"] is not None or params["d_proj"] is not None:
            raise RuntimeError("Dynamic B/C/D requires the python selective scan path.")
        mask_float = None
        if mask is not None:
            mask_float = mask.to(dtype=x.dtype)
            # Fall back to the Python implementation for non-binary masks.
            if not torch.all((mask_float == 0) | (mask_float == 1)):
                return self._selective_scan_python(
                    x,
                    mask_float,
                    reverse=reverse,
                    delta_bias=delta_bias,
                    initial_dt_carry=initial_dt_carry,
                )

        if reverse:
            x = torch.flip(x, dims=[1])
            if mask_float is not None:
                mask_float = torch.flip(mask_float, dims=[1])
            if delta_bias is not None:
                delta_bias = torch.flip(delta_bias, dims=[1])
            if initial_dt_carry is not None:
                initial_dt_carry = initial_dt_carry.to(dtype=x.dtype)

        N, L, C = x.shape
        A = -torch.exp(params["A_log"]).to(x.dtype)
        B = params["B"].to(x.dtype)
        C_param = params["C"].to(x.dtype)
        D = params["D"].to(x.dtype)
        if self.mask_mode == "spatial":
            delta_const = F.softplus(params["delta_spatial"]).to(x.dtype)
            delta = delta_const.view(1, 1, -1).expand(N, L, -1)
        else:
            dt_in = params["dt_proj"](x)
            if delta_bias is not None:
                dt_in = dt_in + delta_bias.to(dt_in.dtype)
            delta = F.softplus(dt_in)

        if mask_float is None:
            outputs = self._call_ssd_kernel(x, delta, A, B, C_param, D, delta_bias=None)
        else:
            mask_unsqueezed = mask_float.unsqueeze(-1)
            mask_bool = mask_float > 0

            if self.mask_mode == "temporal":
                # Accumulate Delta t over masked steps and add it back at the next valid step.
                delta_inactive = delta * (1.0 - mask_unsqueezed)
                carry_total = torch.cumsum(delta_inactive, dim=1)
                carry_shifted = torch.cat(
                    [torch.zeros_like(carry_total[:, :1]), carry_total[:, :-1]], dim=1
                )
                if reverse and initial_dt_carry is not None:
                    carry_shifted = carry_shifted + initial_dt_carry.unsqueeze(1)

                idx_range = torch.arange(L, device=x.device, dtype=torch.long).unsqueeze(0).expand(N, -1)
                mask_indices = torch.where(mask_bool, idx_range, torch.full_like(idx_range, -1))
                last_mask_inclusive = torch.cummax(mask_indices, dim=1)[0]
                last_mask_shifted = torch.cat(
                    [torch.full((N, 1), -1, device=x.device, dtype=torch.long), last_mask_inclusive[:, :-1]],
                    dim=1,
                )
                prev_mask_idx = torch.where(mask_bool, last_mask_shifted, last_mask_inclusive)

                carry_shifted_padded = torch.cat(
                    [torch.zeros_like(carry_shifted[:, :1]), carry_shifted], dim=1
                )
                gather_index = (prev_mask_idx + 1).clamp(min=0).unsqueeze(-1).expand(-1, -1, C)
                carry_prev = torch.gather(carry_shifted_padded, dim=1, index=gather_index)

                dt_carry = carry_shifted - carry_prev
                delta_eff = torch.where(mask_unsqueezed > 0, delta + dt_carry, torch.zeros_like(delta))
            else:
                delta_eff = delta * mask_unsqueezed
            x_eff = x * mask_unsqueezed

            outputs = self._call_ssd_kernel(x_eff, delta_eff, A, B, C_param, D, delta_bias=None)
            outputs = outputs * mask_unsqueezed

        if reverse:
            outputs = torch.flip(outputs, dims=[1])
        return outputs

    def _prepare_delta_bias(self, delta_bias, N: int, L: int, C: int, device, dtype):
        if delta_bias is None:
            return None
        if delta_bias.dim() == 1:
            if delta_bias.shape[0] != C:
                raise ValueError(f"delta_bias last dim mismatch: expected {C}, got {delta_bias.shape}")
            delta_bias = delta_bias.view(1, 1, C)
        elif delta_bias.dim() == 2:
            if delta_bias.shape[1] != C:
                raise ValueError(f"delta_bias last dim mismatch: expected {C}, got {delta_bias.shape}")
            delta_bias = delta_bias.unsqueeze(1)
        elif delta_bias.dim() == 3:
            if delta_bias.shape[2] != C:
                raise ValueError(f"delta_bias last dim mismatch: expected {C}, got {delta_bias.shape}")
        else:
            raise ValueError(f"Unsupported delta_bias shape {tuple(delta_bias.shape)}")

        if delta_bias.shape[0] not in {1, N}:
            raise ValueError(f"delta_bias batch dim mismatch: expected 1 or {N}, got {delta_bias.shape[0]}")
        expanded = False
        if delta_bias.shape[0] == 1 and N != 1:
            delta_bias = delta_bias.expand(N, delta_bias.shape[1], C)
            expanded = True
        if delta_bias.shape[1] not in {1, L}:
            raise ValueError(f"delta_bias length dim mismatch: expected 1 or {L}, got {delta_bias.shape[1]}")
        if delta_bias.shape[1] == 1 and L != 1:
            delta_bias = delta_bias.expand(delta_bias.shape[0], L, C)
            expanded = True
        if delta_bias.shape[0] != N or delta_bias.shape[1] != L:
            raise ValueError("delta_bias expansion mismatch after broadcasting")
        delta_bias = delta_bias.to(device=device, dtype=dtype)
        if not expanded and not delta_bias.is_contiguous():
            delta_bias = delta_bias.contiguous()
        return delta_bias

    def _prepare_initial_carry(self, carry, N: int, C: int, device, dtype):
        if carry is None:
            return None
        if carry.dim() == 1:
            if carry.shape[0] != C:
                raise ValueError(f"initial_state_carry last dim mismatch: expected {C}, got {carry.shape}")
            carry = carry.view(1, C)
        elif carry.dim() == 2:
            if carry.shape[1] != C:
                raise ValueError(f"initial_state_carry last dim mismatch: expected {C}, got {carry.shape}")
        else:
            raise ValueError(f"Unsupported initial_state_carry shape {tuple(carry.shape)}")

        if carry.shape[0] not in {1, N}:
            raise ValueError(
                f"initial_state_carry batch dim mismatch: expected 1 or {N}, got {carry.shape[0]}"
            )
        if carry.shape[0] == 1 and N != 1:
            carry = carry.expand(N, C)
        carry = carry.to(device=device, dtype=dtype)
        if not carry.is_contiguous():
            carry = carry.contiguous()
        return carry

    def _forward_impl(
        self,
        x: torch.Tensor,
        mask: torch.Tensor = None,
        delta_bias: torch.Tensor = None,
        initial_state_carry: torch.Tensor = None,
    ) -> torch.Tensor:
        # x: [N, L, C]
        x_in = x
        x = self.norm(x)
        if self.use_conv:
            x = self.dwconv(x.transpose(1, 2)).transpose(1, 2)
        with torch.cuda.amp.autocast(enabled=False):
            x32 = x.to(torch.float32)
            mask32 = mask.to(torch.float32) if mask is not None else None
            db32 = None
            if delta_bias is not None:
                db32 = self._prepare_delta_bias(
                    delta_bias, x32.shape[0], x32.shape[1], x32.shape[2], x32.device, x32.dtype
                )
            carry32 = None
            if initial_state_carry is not None:
                carry32 = self._prepare_initial_carry(initial_state_carry, x32.shape[0], x32.shape[2], x32.device, x32.dtype)
            y_f = self._run_scan(x32, mask32, db32, carry32, reverse=False, params=self._param_sets["fwd"])
            y_b = self._run_scan(x32, mask32, db32, carry32, reverse=True, params=self._param_sets["bwd"])
            y = torch.cat([y_f, y_b], dim=-1)
            y = self.out_proj(y).to(x_in.dtype)
        y = self.act(y)
        y = self.drop(y)
        if mask is not None:
            y = y * mask.unsqueeze(-1)
        y = self.out_norm(y)
        return x_in + y

    def _run_scan(self, x, mask, delta_bias, initial_dt_carry, reverse: bool, params):
        scan_fn = self._selective_scan_python if (params["bc_proj"] is not None or params["d_proj"] is not None) else self._selective_scan_ssd
        return scan_fn(
            x,
            mask,
            params=params,
            reverse=reverse,
            delta_bias=delta_bias,
            initial_dt_carry=initial_dt_carry,
        )

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor = None,
        delta_bias: torch.Tensor = None,
        initial_state_carry: torch.Tensor = None,
    ) -> torch.Tensor:
        if self.use_checkpoint and self.training:
            def custom_forward(x_t, mask_t, delta_t, carry_t):
                mask_in = None if mask_t.numel() == 0 else mask_t
                delta_in = None if delta_t.numel() == 0 else delta_t
                carry_in = None if carry_t.numel() == 0 else carry_t
                return self._forward_impl(x_t, mask_in, delta_in, carry_in)

            mask_arg = (
                mask
                if mask is not None
                else torch.empty(0, dtype=torch.bool, device=x.device)
            )
            delta_arg = (
                delta_bias
                if delta_bias is not None
                else x.new_empty(0)
            )
            carry_arg = (
                initial_state_carry
                if initial_state_carry is not None
                else x.new_empty(0)
            )
            if os.environ.get("LSTAM_NONREENTRANT_CHECKPOINT") == "1":
                return checkpoint(custom_forward, x, mask_arg, delta_arg, carry_arg, use_reentrant=False)
            return checkpoint(custom_forward, x, mask_arg, delta_arg, carry_arg)
        return self._forward_impl(x, mask, delta_bias, initial_state_carry)