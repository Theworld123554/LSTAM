import torch
import torch.nn as nn
import spconv.pytorch as spconv


class MSSSTCLoss(nn.Module):
    """
    MS-SSTC loss.

    The loss keeps the original isotropic sparse consistency term, then adds:
      1. directional temporal-vs-spatial reweighting
      2. optional temporal TV2 smoothing

    Axis convention:
      SparseConv3d uses (Z, Y, X), and X is treated as the time axis.
      Therefore:
        - isotropic kernel: [k, k, t]
        - temporal kernel: [1, 1, t]
        - spatial kernel: [k, k, 1]
        - TV2 kernel: [1, 1, 3]
    """

    def __init__(self, k: int, t: int, cfg, weight_clip_eps: float = 1e-5):
        super().__init__()
        assert k >= 1 and t >= 1
        self.k = int(k)
        self.t = int(t)
        self.cfg = cfg
        self.eps = float(weight_clip_eps)

        # Optional hyperparameters from cfg.
        self.gamma = float(getattr(cfg, "gamma", 1.8))
        self.dir_alpha_target = float(
            getattr(cfg, "ms_sstc_dir_alpha", getattr(cfg, "stc_dir_alpha", 0.3))
        )
        self.dir_beta = float(
            getattr(cfg, "ms_sstc_dir_beta", getattr(cfg, "stc_dir_beta", 2.0))
        )
        self.tv2_lambda_target = float(
            getattr(cfg, "ms_sstc_tv2_lambda", getattr(cfg, "stc_tv2_lambda", 0.02))
        )

        # Warm-up epochs for the directional and TV2 terms.
        self.dir_warmup_epochs = int(
            getattr(cfg, "ms_sstc_dir_warmup", getattr(cfg, "stc_dir_warmup", 5))
        )
        self.tv2_warmup_epochs = int(
            getattr(cfg, "ms_sstc_tv2_warmup", getattr(cfg, "stc_tv2_warmup", 10))
        )

        # 1) Multi-scale isotropic kernels.
        self.t_list = self._parse_list(
            getattr(cfg, "ms_sstc_t_list", getattr(cfg, "stc_t_list", None)), fallback=[self.t]
        )
        self.k_list = self._parse_list(
            getattr(cfg, "ms_sstc_k_list", getattr(cfg, "stc_k_list", None)), fallback=[self.k]
        )

        self.iso_convs = nn.ModuleList()
        for k_i in self.k_list:
            for t_i in self.t_list:
                conv = spconv.SubMConv3d(
                    1,
                    1,
                    kernel_size=[k_i, k_i, t_i],
                    stride=1,
                    padding=[k_i // 2, k_i // 2, t_i // 2],
                    bias=False,
                )
                with torch.no_grad():
                    conv.weight.data.fill_(1.0)
                conv.requires_grad_(False)
                self.iso_convs.append(conv)

        # 2) Temporal [1, 1, t] and spatial [k, k, 1] kernels.
        self.time_convs = nn.ModuleList()
        for t_i in self.t_list:
            conv = spconv.SubMConv3d(
                1,
                1,
                kernel_size=[1, 1, t_i],
                stride=1,
                padding=[0, 0, t_i // 2],
                bias=False,
            )
            with torch.no_grad():
                conv.weight.data.fill_(1.0)
            conv.requires_grad_(False)
            self.time_convs.append(conv)

        self.space_convs = nn.ModuleList()
        for k_i in self.k_list:
            conv = spconv.SubMConv3d(
                1,
                1,
                kernel_size=[k_i, k_i, 1],
                stride=1,
                padding=[k_i // 2, k_i // 2, 0],
                bias=False,
            )
            with torch.no_grad():
                conv.weight.data.fill_(1.0)
            conv.requires_grad_(False)
            self.space_convs.append(conv)

        self._init_ms_weights()

        # 3) Temporal TV2 kernel [1, 1, 3].
        self.tv2_conv = spconv.SubMConv3d(
            1,
            1,
            kernel_size=[1, 1, 3],
            stride=1,
            padding=[0, 0, 1],
            bias=False,
        )
        self._tv2_disabled = False
        self._init_tv2_kernel_safely()

        # Runtime stats for logging.
        self._last_ms_sstc_main = 0.0
        self._last_tv2 = 0.0

        # Active weights updated by set_epoch.
        self._dir_alpha = 0.0
        self._tv2_lambda = 0.0
        self._dir_open = False
        self._tv2_open = False
        self._last_dir_alpha = 0.0
        self._last_tv2_lambda = 0.0

    @staticmethod
    def _parse_list(value, fallback):
        if value is None:
            return list(fallback)
        if isinstance(value, (list, tuple)):
            return [int(v) for v in value]
        if isinstance(value, str):
            items = [v.strip() for v in value.split(",") if v.strip()]
            return [int(v) for v in items] if items else list(fallback)
        return list(fallback)

    def _init_ms_weights(self):
        iso_num = len(self.k_list) * len(self.t_list)
        time_num = len(self.t_list)
        space_num = len(self.k_list)
        self.register_buffer("iso_weights", self._default_weights(iso_num))
        self.register_buffer("time_weights", self._default_weights(time_num))
        self.register_buffer("space_weights", self._default_weights(space_num))

    @staticmethod
    def _default_weights(size):
        return torch.full((size,), 1.0 / float(size))

    def _init_tv2_kernel_safely(self):
        """
        Initialize the TV2 kernel as [1, -2, 1] along the kernel axis of
        length 3 without assuming a fixed spconv weight layout.
        """
        with torch.no_grad():
            w = self.tv2_conv.weight
            try:
                w.zero_()
                # Inspect the three kernel dimensions without assuming their order.
                k_sizes = [w.size(2), w.size(3), w.size(4)]
                axes = [2, 3, 4]
                if 3 not in k_sizes:
                    # Disable TV2 safely if this spconv build cannot host [1, 1, 3].
                    self._tv2_disabled = True
                    return
                time_axis = axes[k_sizes.index(3)]
                centers = [s // 2 for s in k_sizes]
                base = [0, 0, centers[0], centers[1], centers[2]]

                idx = list(base)
                idx[time_axis] = 0
                w[tuple(idx)] = 1.0
                idx = list(base)
                idx[time_axis] = 1
                w[tuple(idx)] = -2.0
                idx = list(base)
                idx[time_axis] = 2
                w[tuple(idx)] = 1.0
            except Exception:
                # Disable TV2 on any initialization failure.
                self._tv2_disabled = True

        self.tv2_conv.requires_grad_(False)

    def set_epoch(self, epoch: int):
        """Update warm-up dependent weights at the start of each epoch."""
        # Linear warm-up in [0, 1].
        wa = 1.0 if self.dir_warmup_epochs <= 0 else min(1.0, epoch / max(1, self.dir_warmup_epochs))
        wt = 1.0 if self.tv2_warmup_epochs <= 0 else min(1.0, epoch / max(1, self.tv2_warmup_epochs))

        # Scale target weights by warm-up progress.
        self._dir_alpha = self.dir_alpha_target * wa
        self._tv2_lambda = self.tv2_lambda_target * wt

        # Open each branch only after its warm-up ratio is reached.
        gate_a = float(
            getattr(self.cfg, "ms_sstc_dir_gate_ratio", getattr(self.cfg, "stc_dir_gate_ratio", 1.0))
        )
        gate_t = float(
            getattr(self.cfg, "ms_sstc_tv2_gate_ratio", getattr(self.cfg, "stc_tv2_gate_ratio", 1.0))
        )
        self._dir_open = (wa >= gate_a) and (self.dir_alpha_target > 0)
        self._tv2_open = (wt >= gate_t) and (self.tv2_lambda_target > 0)

        # Cache observables for logging.
        self._last_dir_alpha = float(self._dir_alpha)
        self._last_tv2_lambda = float(self._tv2_lambda)

    @staticmethod
    def _sigmoid_stable(x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(x.clamp(min=-12.0, max=12.0))

    def forward(
        self,
        voxel: spconv.SparseConvTensor,
        p2v_map: torch.Tensor,
        preds: torch.Tensor,
        label: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            voxel: sparse voxel tensor with features shaped [V, 1] or [V].
            p2v_map: point-to-voxel mapping with shape [P].
            preds: foreground probabilities aligned with voxel.features.
            label: binary point labels with shape [P].
        """
        # 1) Multi-scale isotropic consistency.
        stc_iso_list = []
        iso_idx = 0
        for _k_i in self.k_list:
            for _t_i in self.t_list:
                stc_voxel = self.iso_convs[iso_idx](voxel)
                mean_stc = torch.mean(stc_voxel.features)
                stc_iso_vox = self._sigmoid_stable(stc_voxel.features - mean_stc)
                stc_iso = stc_iso_vox[p2v_map].squeeze().detach()
                stc_iso_list.append(stc_iso)
                iso_idx += 1
        stc_iso = torch.stack(stc_iso_list, dim=0)
        stc_iso = (self.iso_weights.view(-1, 1) * stc_iso).sum(dim=0)

        # 2) Directional weighting.
        if self._dir_open:
            time_scores = []
            for idx, t_i in enumerate(self.t_list):
                time_vox = self.time_convs[idx](voxel).features / float(t_i)
                time_scores.append(time_vox * self.time_weights[idx])
            time_score_vox = torch.stack(time_scores, dim=0).sum(dim=0)

            space_scores = []
            for idx, k_i in enumerate(self.k_list):
                space_vox = self.space_convs[idx](voxel).features / float(k_i * k_i)
                space_scores.append(space_vox * self.space_weights[idx])
            space_score_vox = torch.stack(space_scores, dim=0).sum(dim=0)

            dir_score_vox = self.dir_beta * (time_score_vox - space_score_vox)
            dir_w = self._sigmoid_stable(dir_score_vox)[p2v_map].squeeze().detach()
            stc_w = torch.clamp((1.0 - self._dir_alpha) * stc_iso + self._dir_alpha * dir_w, 0.0, 1.0)
        else:
            stc_w = stc_iso

        # 3) Weighted BCE term.
        p_point = preds[p2v_map].squeeze()
        p_point = torch.clamp(p_point, min=self.eps, max=1.0 - self.eps)
        y = label.view(-1).float()

        # Keep lower bounds on positive and negative weights for stability.
        wpos = torch.clamp(stc_w, min=0.2).pow(self.gamma)
        wneg = torch.clamp(1.0 - stc_w, min=0.2).pow(self.gamma)

        pos_loss = -torch.log(p_point)
        neg_loss = -torch.log(1.0 - p_point)
        ms_sstc_main = (y * wpos * pos_loss + (1.0 - y) * wneg * neg_loss).mean()

        # 4) Optional temporal TV2 smoothing.
        tv2_lambda = float(self._tv2_lambda)
        if (not self._tv2_disabled) and self._tv2_open and tv2_lambda > 1e-8:
            tv2_feat_vox = self.tv2_conv(voxel).features
            tv2_point = tv2_feat_vox[p2v_map].squeeze()
            tv2 = tv2_point.abs().mean()
        else:
            tv2 = torch.zeros_like(ms_sstc_main)

        loss = ms_sstc_main + tv2_lambda * tv2

        # Cache values for tqdm/MLflow logging.
        self._last_ms_sstc_main = float(ms_sstc_main.detach())
        self._last_tv2 = float(tv2.detach())
        self._last_dir_alpha = float(self._dir_alpha)
        self._last_tv2_lambda = tv2_lambda
        return loss
