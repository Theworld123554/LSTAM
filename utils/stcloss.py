# import torch
# import torch.nn as nn
# from torch.autograd import Function
# from lib.hais_ops import HAIS_OP
# import numpy as np
# import spconv.pytorch as spconv

# class STCLoss(nn.Module):
#     def __init__(self, k, t, cfg, weight_clip_eps=1e-5):
#         super(STCLoss, self).__init__()
#         self.k = k
#         self.t = t
#         self.vol = self.k * self.k * self.t
#         self.cfg = cfg

#         # >>> 读取 gamma；若 cfg 里没写，则默认 2
#         self.gamma = getattr(cfg, "gamma", 2)

#         self.stc_conv = spconv.SubMConv3d(
#             1, 1,
#             kernel_size=[self.k, self.k, self.t],
#             stride=1,
#             padding=[self.k // 2, self.k // 2, self.t // 2],
#             bias=False
#         )
#         self.stc_conv.weight.data.fill_(1.)
#         self.stc_conv.requires_grad_(False)
#         self.eps = weight_clip_eps

#     def forward(self, voxel, p2v_map, preds, label):
#         stc_voxel = self.stc_conv(voxel)
#         mean_stc = torch.mean(stc_voxel.features)
#         stc_weights = torch.sigmoid(stc_voxel.features - mean_stc)
#         stc_weights = stc_weights[p2v_map].squeeze().detach()

#         preds = preds[p2v_map].squeeze().clamp(0, 1)

#         pos_loss = -torch.log(preds + self.eps)
#         neg_loss = -torch.log(1 - preds + self.eps)

#         # >>> γ 指数项：抑制噪声，强化目标
#         weight_pos = (stc_weights ** self.gamma)
#         weight_neg = ((1 - stc_weights) ** self.gamma)

#         loss = label * weight_pos * pos_loss + (1 - label) * weight_neg * neg_loss
#         return loss.mean()




# utils/stcloss.py
# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
import spconv.pytorch as spconv


class STCLoss(nn.Module):
    """
    STC++: 基于原 STC 的时空一致性，加入：
      (1) 方向一致 (Time-priority): 比较时间聚合与空间聚合，偏向沿时间更连贯的区域
      (2) 二阶时序平滑 TV2: |p(t+1) - 2p(t) + p(t-1)|，抑制瞬时闪点

    维度约定（与项目保持一致）：
      SparseConv3d 的空间顺序是 (Z, Y, X)，其中我们把 **X 轴视为时间轴**。
      因此：
        - 各向同性聚合核为 [k, k, t]
        - 纯时间聚合核为 [1, 1, t]
        - 纯空间聚合核为 [k, k, 1]
        - TV2 核为 [1, 1, 3]，其权重写法在 __init__ 中做了自适配，避免 spconv 版本差异带来的越界。

    使用方式不变：
      loss = stc(voxel, p2v_map, preds, label)

      其中：
        voxel.features   : [V, 1]，为当前 batch 的稀疏体素上的预测概率（网络返回的 voxel）
        p2v_map          : [P] long，把点映射到 voxel.features 的索引
        preds            : [V, 1] 或 [V]，与 voxel.features 一致；仍然从 preds[p2v_map] 取点级预测
        label            : [P] {0,1}
    """

    def __init__(self, k: int, t: int, cfg, weight_clip_eps: float = 1e-5):
        super().__init__()
        assert k >= 1 and t >= 1
        self.k = int(k)
        self.t = int(t)
        self.cfg = cfg
        self.eps = float(weight_clip_eps)

        # ----- 超参（cfg 里可选）-----
        self.gamma = float(getattr(cfg, "gamma", 1.8))               # ← 从 2.0 降到 1.8
        self.dir_alpha_target = float(getattr(cfg, "stc_dir_alpha", 0.3))  # ← 先小一点
        self.dir_beta  = float(getattr(cfg, "stc_dir_beta", 2.0))          # ← 降温
        self.tv2_lambda_target = float(getattr(cfg, "stc_tv2_lambda", 0.02))  # ← 先轻一点
        # ---- 新增：warmup 轮数（线性从 0 -> target）----
        self.dir_warmup_epochs = int(getattr(cfg, "stc_dir_warmup", 5))
        self.tv2_warmup_epochs = int(getattr(cfg, "stc_tv2_warmup", 10))

        # ====== 1) 原 STC：各向同性 box 聚合 (k×k×t) ======
        self.stc_conv = spconv.SubMConv3d(
            1, 1,
            kernel_size=[self.k, self.k, self.t],
            stride=1,
            padding=[self.k // 2, self.k // 2, self.t // 2],
            bias=False
        )
        with torch.no_grad():
            self.stc_conv.weight.data.fill_(1.0)
        self.stc_conv.requires_grad_(False)

        # ====== 2) 时间聚合 (1×1×t) 与 空间聚合 (k×k×1) ======
        self.time_conv = spconv.SubMConv3d(
            1, 1,
            kernel_size=[1, 1, self.t],
            stride=1,
            padding=[0, 0, self.t // 2],
            bias=False
        )
        with torch.no_grad():
            self.time_conv.weight.data.fill_(1.0)
        self.time_conv.requires_grad_(False)

        self.space_conv = spconv.SubMConv3d(
            1, 1,
            kernel_size=[self.k, self.k, 1],
            stride=1,
            padding=[self.k // 2, self.k // 2, 0],
            bias=False
        )
        with torch.no_grad():
            self.space_conv.weight.data.fill_(1.0)
        self.space_conv.requires_grad_(False)

        # ====== 3) 时间二阶差分 TV2 (1×1×3) —— 兼容各种权重维度顺序 ======
        self.tv2_conv = spconv.SubMConv3d(
            1, 1,
            kernel_size=[1, 1, 3],
            stride=1,
            padding=[0, 0, 1],
            bias=False
        )
        self._tv2_disabled = False
        self._init_tv2_kernel_safely()

        # 运行时可观测量（可选，用于日志）
        self._last_stc_main = 0.0
        self._last_tv2 = 0.0
        # 运行时有效权重（会被 set_epoch 更新）
        self._dir_alpha = 0.0
        self._tv2_lambda = 0.0

    def _init_tv2_kernel_safely(self):
        """
        健壮地把 tv2 卷积核写成 [1, -2, 1]（沿“长度=3”的核维）。
        不假设 spconv 的权重存储轴顺序，避免 IndexError。
        """
        with torch.no_grad():
            w = self.tv2_conv.weight  # 形状大致是 [out, in, k?, k?, k?]
            try:
                w.zero_()
                # 三个核维度（不依赖具体顺序）
                k_sizes = [w.size(2), w.size(3), w.size(4)]
                axes = [2, 3, 4]
                if 3 not in k_sizes:
                    # 极端情况：某些版本若不支持 1×1×3，这里安全降级关闭 tv2
                    self._tv2_disabled = True
                    return
                time_axis = axes[k_sizes.index(3)]      # 哪一维长度是 3，就把它当作“时间核维”
                centers = [s // 2 for s in k_sizes]     # 三个核维的中心
                base = [0, 0, centers[0], centers[1], centers[2]]

                idx = list(base); idx[time_axis] = 0; w[tuple(idx)] = 1.0
                idx = list(base); idx[time_axis] = 1; w[tuple(idx)] = -2.0
                idx = list(base); idx[time_axis] = 2; w[tuple(idx)] = 1.0
            except Exception:
                # 任意出错都安全关闭 tv2，以免训练中断
                self._tv2_disabled = True

        self.tv2_conv.requires_grad_(False)

    def set_epoch(self, epoch: int):
        """在 train 每个 epoch 开头调用。"""
        # 线性 warmup [0,1]
        wa = 1.0 if self.dir_warmup_epochs <= 0 else min(1.0, epoch / max(1, self.dir_warmup_epochs))
        wt = 1.0 if self.tv2_warmup_epochs <= 0 else min(1.0, epoch / max(1, self.tv2_warmup_epochs))

        # 目标权重按进度缩放
        self._dir_alpha   = self.dir_alpha_target * wa
        self._tv2_lambda  = self.tv2_lambda_target * wt

        # —— 新增：开关门槛（达到一定比例才真正“启用分支”）——
        gate_a = float(getattr(self.cfg, "stc_dir_gate_ratio", 1.0))   # e.g. 1.0 = 完成warmup后开启
        gate_t = float(getattr(self.cfg, "stc_tv2_gate_ratio", 1.0))
        self._dir_open = (wa >= gate_a) and (self.dir_alpha_target > 0)
        self._tv2_open = (wt >= gate_t) and (self.tv2_lambda_target > 0)

        # 记录观测值
        self._last_dir_alpha   = float(self._dir_alpha)
        self._last_tv2_lambda  = float(self._tv2_lambda)

    @staticmethod
    def _sigmoid_stable(x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(x.clamp(min=-12.0, max=12.0))  # ← 再收紧一点


    def forward(self,
                voxel: spconv.SparseConvTensor,
                p2v_map: torch.Tensor,
                preds: torch.Tensor,
                label: torch.Tensor) -> torch.Tensor:
        """
        voxel : 稀疏体素，features=[V,1]（或 [V]）
        p2v_map: [P] long，点->体素索引
        preds  : 与 voxel.features 对齐的前景概率
        label  : [P] {0,1}
        """
        # ===== 1) 原 STC 权重（各向同性 box）=====
        stc_voxel = self.stc_conv(voxel)                          # 稀疏->稀疏
        mean_stc  = torch.mean(stc_voxel.features)
        stc_iso_vox = self._sigmoid_stable(stc_voxel.features - mean_stc)  # [V]
        stc_iso = stc_iso_vox[p2v_map].squeeze().detach()                   # [P]

        # ===== 2) 方向一致：按需计算（门控）=====
        if bool(getattr(self, "_dir_open", False)):
            time_vox  = self.time_conv(voxel).features / float(self.t)
            space_vox = self.space_conv(voxel).features / float(self.k * self.k)
            dir_score_vox = self.dir_beta * (time_vox - space_vox)
            dir_w = self._sigmoid_stable(dir_score_vox)[p2v_map].squeeze().detach()
            stc_w = torch.clamp((1.0 - self._dir_alpha) * stc_iso + self._dir_alpha * dir_w, 0.0, 1.0)
        else:
            stc_w = stc_iso

        # ===== 3) 主交叉熵项（加权 & 数值稳定）=====
        p_point = preds[p2v_map].squeeze()
        p_point = torch.clamp(p_point, min=self.eps, max=1.0 - self.eps)
        y = label.view(-1).float()

        # 给正/负权重加下限，避免早期把分数“压死”
        wpos = torch.clamp(stc_w,       min=0.2).pow(self.gamma)
        wneg = torch.clamp(1.0 - stc_w, min=0.2).pow(self.gamma)

        pos_loss = -torch.log(p_point)
        neg_loss = -torch.log(1.0 - p_point)
        stc_main = (y * wpos * pos_loss + (1.0 - y) * wneg * neg_loss).mean()

        # ===== 4) 二阶时序平滑（TV2）：按需计算（门控）=====
        tv2_lambda = float(getattr(self, "_tv2_lambda", 0.0))
        if (not getattr(self, "_tv2_disabled", False)) and bool(getattr(self, "_tv2_open", False)) and tv2_lambda > 1e-8:
            tv2_feat_vox = self.tv2_conv(voxel).features
            tv2_point = tv2_feat_vox[p2v_map].squeeze()
            tv2 = tv2_point.abs().mean()
        else:
            tv2 = torch.zeros_like(stc_main)  # ← 不再引用 p_point

        loss = stc_main + tv2_lambda * tv2

        # 记录到对象里，便于 tqdm/MLflow 打印
        self._last_stc_main = float(stc_main.detach())
        self._last_tv2 = float(tv2.detach())
        self._last_dir_alpha = float(getattr(self, "_dir_alpha", 0.0))
        self._last_tv2_lambda = tv2_lambda
        return loss



