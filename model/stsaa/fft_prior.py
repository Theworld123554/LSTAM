import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class TemporalFFTContext(nn.Module):
    """Extract multi-scale FFT statistics as priors and embeddings for gating."""

    def __init__(
        self,
        channels: int,
        keep_bins: int = 4,
        hidden_dim: int = 32,
        window_lengths: tuple[int, ...] | list[int] | int | None = None,
    ):
        super().__init__()
        self.channels = int(channels)
        self.keep_bins = max(1, int(keep_bins))
        hidden_dim = max(4, int(hidden_dim))

        if window_lengths is None:
            window_lengths = (0,)
        elif isinstance(window_lengths, int):
            window_lengths = (window_lengths,)
        elif isinstance(window_lengths, (list, tuple)):
            window_lengths = tuple(int(w) if w is not None else 0 for w in window_lengths)
            if len(window_lengths) == 0:
                window_lengths = (0,)
        else:
            raise TypeError("window_lengths must be int, list or tuple")

        self.window_lengths = tuple(max(0, int(w)) for w in window_lengths)
        if len(self.window_lengths) == 0:
            self.window_lengths = (0,)
        self.num_scales = len(self.window_lengths)

        self._stats_per_scale = 8
        stat_dim = self._stats_per_scale * self.num_scales

        self.proj = nn.Sequential(
            nn.LayerNorm(stat_dim),
            nn.Linear(stat_dim, hidden_dim, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1, bias=True),
        )
        nn.init.zeros_(self.proj[-1].weight)
        nn.init.zeros_(self.proj[-1].bias)

        self.scale_proj = nn.Sequential(
            nn.LayerNorm(stat_dim),
            nn.Linear(stat_dim, hidden_dim, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1, bias=True),
        )
        nn.init.zeros_(self.scale_proj[-1].weight)
        nn.init.zeros_(self.scale_proj[-1].bias)
        # Keep the scale within 1 +/- scale_strength to avoid over-compressing the gate distribution.
        self.scale_strength = 0.65
        self.base_scale_strength = float(self.scale_strength)
        self._curriculum_progress = 0.0

        self._freq_feat_per_scale = 3 * self.keep_bins + 4
        freq_feat_dim = self._freq_feat_per_scale * self.num_scales
        self.freq_feat_dim = freq_feat_dim
        self.freq_encoder = nn.Sequential(
            nn.LayerNorm(freq_feat_dim),
            nn.Linear(freq_feat_dim, hidden_dim, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_dim, channels, bias=True),
        )
        nn.init.zeros_(self.freq_encoder[-1].bias)

        self.last_low_mean = None
        self.last_mid_mean = None
        self.last_high_mean = None
        self.last_contrast_mean = None
        self.last_centroid_mean = None
        self.last_bandwidth_mean = None
        self.last_peak_mean = None
        self.last_total_log_mean = None
        self.last_valid_ratio = 0.0
        self.last_scale_mean = None
        # Collecting these diagnostics calls .item()/.cpu() and synchronizes
        # every STSAA stage.  Keep the training behavior, but make normal
        # no-grad inference asynchronous unless diagnostics are requested.
        self.collect_inference_stats = False

    @staticmethod
    def _prepare_mask_and_valid(
        seq: torch.Tensor,
        mask: torch.Tensor | None,
        device: torch.device,
        n: int,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        if mask is not None:
            if mask.dim() == 2:
                mask_exp = mask.unsqueeze(-1)
            elif mask.dim() == 3:
                mask_exp = mask
            else:
                raise ValueError(f"mask must be [N,L] or [N,L,1], got {tuple(mask.shape)}")
            mask_exp = mask_exp.to(device=device)
            mask_float = mask_exp.to(dtype=seq.dtype)
            seq = seq * mask_float
            valid_mask = mask_exp.view(n, -1).any(dim=-1)
        else:
            mask_exp = None
            valid_mask = torch.ones(n, device=device, dtype=torch.bool)
        return seq, mask_exp, valid_mask

    @staticmethod
    def _center_seq_fp32(
        seq: torch.Tensor,
        mask_exp: torch.Tensor | None,
        n: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.cuda.amp.autocast(enabled=False):
            eps = 1e-6
            seq32 = seq.to(torch.float32)
            if mask_exp is not None:
                mask32 = mask_exp.to(dtype=torch.float32)
                valid_len = mask32.view(n, -1).sum(dim=1)
            else:
                mask32 = torch.ones_like(seq32[..., :1], dtype=torch.float32)
                valid_len = seq32.new_full((n,), float(seq32.size(1)))
            valid_len = torch.clamp(valid_len, min=1.0)

            mean = (seq32 * mask32).sum(dim=1) / (valid_len.unsqueeze(-1) + eps)
            seq32 = seq32 - mean.unsqueeze(1)
            seq32 = seq32 * mask32
        return seq32, mask32

    def _reset_last_stats(self):
        self.last_low_mean = 0.0
        self.last_mid_mean = 0.0
        self.last_high_mean = 0.0
        self.last_contrast_mean = 0.0
        self.last_centroid_mean = 0.0
        self.last_bandwidth_mean = 0.0
        self.last_peak_mean = 0.0
        self.last_total_log_mean = 0.0
        self.last_valid_ratio = 0.0
        self.last_scale_mean = 1.0

    def _inference_fft_constants(self, length: int, device: torch.device, dtype: torch.dtype):
        """Cache immutable FFT grid tensors used repeatedly during inference."""
        cache = getattr(self, "_fft_constant_cache", None)
        if cache is None:
            cache = {}
            self._fft_constant_cache = cache
        key = (int(length), device.type, device.index, dtype)
        value = cache.get(key)
        if value is None:
            window = torch.hann_window(length, device=device, dtype=dtype).view(1, -1, 1)
            freq = torch.fft.rfftfreq(length, d=1.0, device=device).to(dtype=dtype).view(1, -1, 1)
            value = (window, window.square(), freq, torch.clamp(freq.max(), min=1e-6))
            cache[key] = value
        return value

    def _fft_stats_for_scale(
        self,
        seq32: torch.Tensor,
        mask32: torch.Tensor,
        w_len: int,
        n: int,
        c: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if w_len > 0 and seq32.size(1) != w_len:
            seq_res = seq32.permute(0, 2, 1)
            seq_res = F.interpolate(seq_res, size=w_len, mode="linear", align_corners=False)
            seq_res = seq_res.permute(0, 2, 1)
            mask_res = mask32.permute(0, 2, 1)
            mask_res = F.interpolate(mask_res, size=w_len, mode="linear", align_corners=False)
            mask_res = mask_res.permute(0, 2, 1)
            mask_res = mask_res.clamp(0.0, 1.0)
        else:
            seq_res = seq32
            mask_res = mask32

        cached_constants = None
        if not torch.is_grad_enabled():
            cached_constants = self._inference_fft_constants(
                seq_res.size(1), seq_res.device, seq_res.dtype
            )
            window, window_energy, freq, freq_max = cached_constants
        else:
            window = torch.hann_window(
                seq_res.size(1), device=seq_res.device, dtype=seq_res.dtype
            ).view(1, -1, 1)
            window_energy = window.square()
        seq_win = seq_res * window
        seq_win = seq_win * mask_res

        spec = torch.fft.rfft(seq_win, dim=1)
        power = spec.abs().square()
        effective_energy = (window_energy * mask_res).sum(dim=1, keepdim=True)
        effective_energy = effective_energy.clamp_min(1e-6)
        norm_power = power / effective_energy

        bins = norm_power.size(1)
        k = min(self.keep_bins, bins)
        if cached_constants is None:
            freq = torch.fft.rfftfreq(seq_res.size(1), d=1.0, device=seq_res.device)
            freq = freq.to(dtype=norm_power.dtype).view(1, -1, 1)
            freq_max = torch.clamp(freq.max(), min=1e-6)

        low = norm_power[:, :k, :].sum(dim=1)
        high = norm_power[:, -k:, :].sum(dim=1)
        mid_start = max(0, (bins - k) // 2)
        mid_end = min(bins, mid_start + k)
        mid_slice = norm_power[:, mid_start:mid_end, :]
        mid = mid_slice.sum(dim=1)

        total_power = norm_power.sum(dim=1)
        contrast = torch.log1p(high + 1e-6) - torch.log1p(low + 1e-6)
        centroid_num = (norm_power * freq).sum(dim=1)
        centroid = centroid_num / (total_power + 1e-6)
        diff = freq.expand(n, -1, c) - centroid.unsqueeze(1)
        bandwidth_var = (norm_power * diff.square()).sum(dim=1) / (total_power + 1e-6)
        bandwidth = torch.sqrt(bandwidth_var.clamp_min(0.0) + 1e-6)
        peak_idx = norm_power.argmax(dim=1, keepdim=True)
        peak_freq = freq.expand(n, -1, c).gather(1, peak_idx).squeeze(1)
        total_log = torch.log1p(total_power)

        stats = torch.stack([low, mid, high, contrast, centroid, bandwidth, peak_freq, total_log], dim=-1)

        low_vec = norm_power[:, :k, :].mean(dim=2)
        high_vec = norm_power[:, -k:, :].mean(dim=2)
        mid_vec = mid_slice.mean(dim=2)
        if k < self.keep_bins:
            pad = self.keep_bins - k
            low_vec = F.pad(low_vec, (0, pad))
            mid_vec = F.pad(mid_vec, (0, pad))
            high_vec = F.pad(high_vec, (0, pad))
        low_vec = torch.log1p(low_vec)
        mid_vec = torch.log1p(mid_vec)
        high_vec = torch.log1p(high_vec)
        centroid_mean = centroid.mean(dim=1, keepdim=True) / (freq_max + 1e-6)
        bandwidth_mean = bandwidth.mean(dim=1, keepdim=True) / (freq_max + 1e-6)
        peak_mean = peak_freq.mean(dim=1, keepdim=True) / (freq_max + 1e-6)
        total_mean = torch.log1p(total_power.mean(dim=1, keepdim=True))
        freq_vec = torch.cat([low_vec, mid_vec, high_vec, centroid_mean, bandwidth_mean, peak_mean, total_mean], dim=-1)

        return stats, low, mid, high, contrast, centroid, bandwidth, peak_freq, total_log, freq_vec

    def _update_last_stats(
        self,
        n: int,
        valid_mask: torch.Tensor,
        low_records: list[torch.Tensor],
        mid_records: list[torch.Tensor],
        high_records: list[torch.Tensor],
        contrast_records: list[torch.Tensor],
        centroid_records: list[torch.Tensor],
        bandwidth_records: list[torch.Tensor],
        peak_records: list[torch.Tensor],
        total_log_records: list[torch.Tensor],
        scale: torch.Tensor,
    ):
        valid_count = valid_mask.sum().item()
        if valid_count > 0:
            low_stack = torch.stack(low_records, dim=-1)
            mid_stack = torch.stack(mid_records, dim=-1)
            high_stack = torch.stack(high_records, dim=-1)
            contrast_stack = torch.stack(contrast_records, dim=-1)
            centroid_stack = torch.stack(centroid_records, dim=-1)
            bandwidth_stack = torch.stack(bandwidth_records, dim=-1)
            peak_stack = torch.stack(peak_records, dim=-1)
            total_log_stack = torch.stack(total_log_records, dim=-1)
            idx = valid_mask.nonzero(as_tuple=False).squeeze(-1)
            low_mean = low_stack[idx].mean().detach()
            mid_mean = mid_stack[idx].mean().detach()
            high_mean = high_stack[idx].mean().detach()
            contrast_mean = contrast_stack[idx].mean().detach()
            centroid_mean = centroid_stack[idx].mean().detach()
            bandwidth_mean = bandwidth_stack[idx].mean().detach()
            peak_mean = peak_stack[idx].mean().detach()
            total_log_mean = total_log_stack[idx].mean().detach()
            scale_mean = scale[valid_mask].mean().detach()
            self.last_low_mean = float(low_mean.cpu())
            self.last_mid_mean = float(mid_mean.cpu())
            self.last_high_mean = float(high_mean.cpu())
            self.last_contrast_mean = float(contrast_mean.cpu())
            self.last_centroid_mean = float(centroid_mean.cpu())
            self.last_bandwidth_mean = float(bandwidth_mean.cpu())
            self.last_peak_mean = float(peak_mean.cpu())
            self.last_total_log_mean = float(total_log_mean.cpu())
            self.last_valid_ratio = float(valid_count / float(n))
            self.last_scale_mean = float(scale_mean.cpu())
        else:
            self.last_low_mean = 0.0
            self.last_mid_mean = 0.0
            self.last_high_mean = 0.0
            self.last_contrast_mean = 0.0
            self.last_centroid_mean = 0.0
            self.last_bandwidth_mean = 0.0
            self.last_peak_mean = 0.0
            self.last_total_log_mean = 0.0
            self.last_valid_ratio = 0.0
            self.last_scale_mean = 1.0

    def set_curriculum_progress(self, progress: float):
        """Update the curriculum progress (0~1) for scale annealing."""    
        progress = float(max(0.0, min(1.0, progress)))
        self._curriculum_progress = progress
        # Cosine annealing: progress=0 keeps the base scale, progress=1 reduces it to zero.
        anneal = 0.5 * (1.0 + math.cos(math.pi * progress))
        self.scale_strength = self.base_scale_strength * anneal

    def forward(
        self, seq: torch.Tensor, mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if seq.dim() != 3:
            raise ValueError(f"TemporalFFTContext expects [N, L, C], got {tuple(seq.shape)}")

        N, _, C = seq.shape
        if C != self.channels:
            raise ValueError(f"channel mismatch: got {C}, expected {self.channels}")

        if N == 0:
            zero = seq.new_zeros((0, self.channels))
            return zero, zero + 1.0, zero

        bias_out = seq.new_zeros((N, self.channels))
        scale_out = seq.new_ones((N, self.channels))
        freq_out = seq.new_zeros((N, self.channels))
        device = seq.device

        seq, mask_exp, valid_mask = self._prepare_mask_and_valid(seq, mask, device, N)

        collect_stats = torch.is_grad_enabled() or self.collect_inference_stats
        if collect_stats and not valid_mask.any():
            self._reset_last_stats()
            return bias_out, scale_out, freq_out

        seq32, mask32 = self._center_seq_fp32(seq, mask_exp, N)

        stats_list = []
        low_records = []
        high_records = []
        contrast_records = []
        mid_records = []
        centroid_records = []
        bandwidth_records = []
        peak_records = []
        total_log_records = []
        freq_vec_list = []

        for w_len in self.window_lengths:
            (
                stats,
                low,
                mid,
                high,
                contrast,
                centroid,
                bandwidth,
                peak_freq,
                total_log,
                freq_vec,
            ) = self._fft_stats_for_scale(seq32, mask32, int(w_len), N, C)
            stats_list.append(stats)
            low_records.append(low)
            mid_records.append(mid)
            high_records.append(high)
            contrast_records.append(contrast)
            centroid_records.append(centroid)
            bandwidth_records.append(bandwidth)
            peak_records.append(peak_freq)
            total_log_records.append(total_log)
            freq_vec_list.append(freq_vec)

        stats_cat = torch.cat(stats_list, dim=-1)

        stats_mask = valid_mask.unsqueeze(-1).unsqueeze(-1)
        stats_cat = torch.where(stats_mask, stats_cat, torch.zeros_like(stats_cat))

        bias = self.proj(stats_cat).squeeze(-1)
        log_scale = self.scale_proj(stats_cat).squeeze(-1)

        mask_full = valid_mask.unsqueeze(-1)
        bias = torch.where(mask_full, bias, torch.zeros_like(bias))
        log_scale = torch.where(mask_full, log_scale, torch.zeros_like(log_scale))

        scale_delta = torch.tanh(log_scale)
        scale = 1.0 + self.scale_strength * scale_delta
        scale = torch.where(mask_full, scale, torch.ones_like(scale))

        freq_global = torch.cat(freq_vec_list, dim=-1)
        freq_global = torch.where(valid_mask.unsqueeze(-1), freq_global, torch.zeros_like(freq_global))
        freq_embed = self.freq_encoder(freq_global)
        freq_embed = torch.where(mask_full, freq_embed, torch.zeros_like(freq_embed))

        if collect_stats:
            self._update_last_stats(
                N,
                valid_mask,
                low_records,
                mid_records,
                high_records,
                contrast_records,
                centroid_records,
                bandwidth_records,
                peak_records,
                total_log_records,
                scale,
            )
        else:
            self.last_low_mean = None
            self.last_mid_mean = None
            self.last_high_mean = None
            self.last_contrast_mean = None
            self.last_centroid_mean = None
            self.last_bandwidth_mean = None
            self.last_peak_mean = None
            self.last_total_log_mean = None
            self.last_valid_ratio = None
            self.last_scale_mean = None

        bias_out = bias.to(dtype=seq.dtype)
        scale_out = scale.to(dtype=seq.dtype)
        freq_out = freq_embed.to(dtype=seq.dtype)
        return bias_out, scale_out, freq_out
