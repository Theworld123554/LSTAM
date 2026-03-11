# losses/contrastive.py
"""
Pixel-wise supervised contrastive loss (ignore background option).

Ported from old train2.py.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from contextlib import contextmanager


# ---------------- 投影头：2层MLP + BN + L2 ----------------
@contextmanager
def maybe_autocast(enabled: bool):
    if enabled:
        with torch.cuda.amp.autocast(enabled=True):
            yield
    else:
        yield

class ContrastiveHead(nn.Module):
    """
    省显存版投影头：
    - BN -> LayerNorm（对特征做，稳+省）
    - 自动 chunk 前向，避免一次性吃下 P 个点
    - 可选只在本头里用 FP16 计算
    用法/接口与原来一致：z = proj_head(point_emb)
    """
    def __init__(
        self,
        in_dim: int,
        hid: int = 256,
        out: int = 128,
        p_drop: float = 0.0,
        chunk_size: int = 20000,     # 自动分块的大小，可按显存调
        use_fp16: bool = True,       # 只在本模块里用半精度，进一步省显存
    ):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hid, bias=False)
        self.norm1 = nn.LayerNorm(hid)      # ← 替代 BatchNorm1d
        self.act  = nn.ReLU(inplace=True)
        self.drop = nn.Dropout(p_drop)
        self.fc2  = nn.Linear(hid, out, bias=True)
        self.chunk_size = int(max(1, chunk_size))
        self.use_fp16 = bool(use_fp16)

    def _block(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.norm1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [P, C]
        return: [P, out] (L2 归一化)
        """
        P = x.size(0)
        outs = []
        with maybe_autocast(self.use_fp16):
            if P <= self.chunk_size:
                y = self._block(x)
            else:
                # 分块前向，避免峰值显存
                for i in range(0, P, self.chunk_size):
                    y_i = self._block(x[i : i + self.chunk_size])
                    outs.append(y_i)
                y = torch.cat(outs, dim=0)
        y = F.normalize(y, dim=1)
        return y

class PrototypeSupervisedContrastiveLoss(nn.Module):
    """
    基于“点→类原型”的对比：
      - 先可选抽样（max_samples）+ 前景/背景平衡（pos_ratio）
      - 计算各类“原型”（均值向量，L2 归一）
      - 只保留 Top-K 最难原型做竞争（hard_k）
      - 使用 AM-Softmax（scale_s, margin_m）收紧类间间隔 → 抑制误报
    """
    def __init__(
        self,
        temperature: float = 0.07,            # 兼容旧参数；内部用 scale_s = 1/temperature
        ignore_background: bool = False,
        max_samples: int | None = None,
        pos_ratio: float = 0.5,
        class_balance: bool = True,
        min_count_per_class: int = 5,
        hard_k: int = 4,                      # 每个样本只对抗 top-K 最难原型
        scale_s: float | None = None,         # 若为 None，用 1/temperature
        margin_m: float = 0.2,                # AM-Softmax 的加性间隔（越大越“顶开”）
        logit_clip: float = 20.0,             # 数值安全
        detach_z: bool = True,                # 兜底：强制不把梯度传回主干
    ):
        super().__init__()
        self.t = float(temperature)
        self.ignore_background = bool(ignore_background)
        self.max_samples = None if (max_samples is None or max_samples <= 0) else int(max_samples)
        self.pos_ratio = float(pos_ratio)
        self.class_balance = bool(class_balance)
        self.min_count = int(min_count_per_class)
        self.hard_k = int(max(1, hard_k))
        self.s = float(scale_s) if scale_s is not None else (1.0 / max(1e-6, self.t))
        self.m = float(margin_m)
        self.logit_clip = float(logit_clip)
        self.detach_z = bool(detach_z)

    @torch.no_grad()
    def _balanced_sample(self, labels: torch.Tensor) -> torch.Tensor:
        N = labels.numel()
        if self.max_samples is None or N <= self.max_samples:
            return torch.arange(N, device=labels.device)

        fg = torch.nonzero(labels > 0, as_tuple=False).squeeze(1)
        bg = torch.nonzero(labels == 0, as_tuple=False).squeeze(1)

        if self.ignore_background:
            if fg.numel() <= self.max_samples:
                return fg
            return fg[torch.randperm(fg.numel(), device=labels.device)[: self.max_samples]]

        pos_q = max(1, int(self.max_samples * self.pos_ratio))
        neg_q = self.max_samples - pos_q
        if fg.numel() > pos_q:
            fg = fg[torch.randperm(fg.numel(), device=labels.device)[: pos_q]]
        if bg.numel() > neg_q:
            bg = bg[torch.randperm(bg.numel(), device=labels.device)[: neg_q]]
        sel = torch.cat([fg, bg], 0)
        if sel.numel() > 1:
            sel = sel[torch.randperm(sel.numel(), device=labels.device)]
        return sel

    def forward(self, z: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        device = z.device
        if z.numel() == 0:
            return torch.tensor(0.0, device=device, requires_grad=True)

        # —— 兜底：强制不把梯度回传主干（即使 train 里忘了 detach）——
        if self.detach_z and z.requires_grad:
            z = z.detach()

        labels = labels.view(-1).long()
        P = z.size(0)
        if labels.numel() != P:
            raise ValueError(f"[PrototypeContrast] z和labels长度不一致: {P} vs {labels.numel()}")

        # —— 抽样（像 pixel 一样），保持前景/背景平衡 —— 
        if self.max_samples is not None and P > self.max_samples:
            sel = self._balanced_sample(labels)
            if sel.numel() < 2:
                return torch.tensor(0.0, device=device, requires_grad=True)
            z = z.index_select(0, sel)
            labels = labels.index_select(0, sel)
            P = z.size(0)

        # —— 可选：忽略背景（仅在原型/竞争中忽略）——
        eff_mask = labels > 0 if self.ignore_background else torch.ones_like(labels, dtype=torch.bool)
        if eff_mask.sum() < 2:
            return torch.tensor(0.0, device=device, requires_grad=True)
        z = F.normalize(z, dim=1)
        z_eff = z[eff_mask]
        y_eff = labels[eff_mask]

        # —— 计算类原型（均值），过滤样本数太少的类 —— 
        uniq = torch.unique(y_eff)
        protos, kept_lbls, counts = [], [], []
        for k in uniq.tolist():
            idx = (y_eff == k)
            cnt = int(idx.sum().item())
            if cnt < self.min_count:
                continue
            p = F.normalize(z_eff[idx].mean(dim=0, keepdim=True), dim=1)   # [1,D]
            protos.append(p)
            kept_lbls.append(k)
            counts.append(cnt)

        if len(protos) == 0:
            return torch.tensor(0.0, device=device, requires_grad=True)

        Pmat = torch.cat(protos, 0)              # [K,D]
        K = Pmat.size(0)

        # —— 计算 logits，并做 Hard-Negative 聚焦（只保留每样本 top-K 难负原型）——
        z32 = z.to(torch.float32)
        P32 = Pmat.to(torch.float32)
        sim = torch.matmul(z32, P32.t())                # [P, K] float32

        # 映射 label -> 原型索引
        lut = {int(k): i for i, k in enumerate(kept_lbls)}
        tgt = torch.tensor([lut.get(int(li.item()), -1) for li in labels],
                        device=device, dtype=torch.long)

        valid = tgt >= 0
        if valid.sum() < 2:
            return torch.tensor(0.0, device=device, requires_grad=True)
        sim = sim[valid]                                # [Pv, K] float32
        tgt = tgt[valid]                                # [Pv]

        # 2) Hard-Negative：用 dtype 安全的最小值作为哨兵
        with torch.no_grad():
            neg_sim = sim.clone()
            neg_fill = torch.finfo(neg_sim.dtype).min   # e.g., -3.4e38 for float32
            neg_sim.scatter_(1, tgt.unsqueeze(1), neg_fill)
            topk_vals, topk_idx = torch.topk(neg_sim, k=min(self.hard_k, P32.size(0) if P32.ndim>0 else (Pmat.size(0)-1), K-1), dim=1)
            keep_mask = torch.zeros_like(sim, dtype=torch.bool)
            keep_mask.scatter_(1, topk_idx, True)
            keep_mask[torch.arange(sim.size(0), device=device), tgt] = True  # 也保留目标原型

        # 3) AM-Softmax + 掩蔽（先对未掩蔽项 clamp，再把被掩蔽项设为最小值）
        logits = self.s * sim                           # float32
        logits[torch.arange(logits.size(0), device=device), tgt] -= self.s * self.m

        # 数值安全：只裁剪保留项；被屏蔽项保持“极小”
        neg_big = torch.finfo(logits.dtype).min
        logits_clamped = torch.clamp(logits, min=-self.logit_clip, max=self.logit_clip)
        logits = torch.where(keep_mask, logits_clamped, torch.full_like(logits, neg_big))

        # 类频次重加权
        if self.class_balance:
            cnt = torch.tensor([float(c) for c in counts], device=device)
            inv = 1.0 / (cnt + 1e-6)
            weights = inv[tgt]
            weights = weights / (weights.mean() + 1e-6)
            loss = F.cross_entropy(logits, tgt, reduction='none')
            loss = (loss * weights).mean()
        else:
            loss = F.cross_entropy(logits, tgt)

        return loss


# ---------------- 你原来的像素级 SupCon（保留，接口不变） ----------------
class PixelWiseSupervisedContrastiveLoss(nn.Module):
    def __init__(
        self,
        temperature: float = 0.07,
        ignore_background: bool = False,
        max_samples: int | None = 15000,
    ):
        super().__init__()
        self.temperature = temperature
        self.ignore_background = ignore_background
        self.max_samples = max_samples

    def forward(self, emb: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        emb:     (N, C, H, W) – L2-normalised inside.
        targets: (N, H, W)   – long mask.
        """
        n, c, h, w = emb.shape
        feats = F.normalize(emb.permute(0, 2, 3, 1).reshape(-1, c), dim=1)
        labels = targets.view(-1)

        if self.ignore_background:
            valid_mask = labels != 0
            feats, labels = feats[valid_mask], labels[valid_mask]

        total = feats.shape[0]
        if self.max_samples and total > self.max_samples:
            idx = torch.randperm(total, device=feats.device)[: self.max_samples]
            feats, labels, total = feats[idx], labels[idx], self.max_samples

        if total < 2:
            return torch.tensor(0.0, device=feats.device, requires_grad=True)

        sim = torch.matmul(feats, feats.t()) / self.temperature  # (total,total)
        label_eq = labels.unsqueeze(0) == labels.unsqueeze(1)
        pos_mask = label_eq.float()
        pos_mask.fill_diagonal_(0)

        exp_sim = torch.exp(sim)
        sum_pos = (exp_sim * pos_mask).sum(dim=1)
        sum_all = exp_sim.sum(dim=1) - torch.exp(sim.diagonal())

        valid = sum_pos > 0
        loss = -torch.log(sum_pos[valid] / sum_all[valid]).mean()
        return loss