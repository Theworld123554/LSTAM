import os
from configs.configs import cfg
import torch
import torch.nn as nn
import numpy as np
from dataset.ev_uav import EvUAV
import random
from model.evspsegnet import evspsegnet
from utils.stcloss import STCLoss

import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR  # ⇐ 替换为余弦退火
from torch.optim.lr_scheduler import LinearLR
import mlflow
import tqdm
from utils.eval import evalute
from utils.contrastive import (
    PixelWiseSupervisedContrastiveLoss,
    PrototypeSupervisedContrastiveLoss,
    ContrastiveHead,
)
import torch.nn.functional as F

def setup(seed):
    seed_n = seed
    print('random seed:' + str(seed_n))
    g = torch.Generator()
    g.manual_seed(seed_n)
    random.seed(seed_n)
    np.random.seed(seed_n)
    torch.manual_seed(seed_n)
    torch.cuda.manual_seed(seed_n)
    torch.cuda.manual_seed_all(seed_n)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.enabled = False
    torch.use_deterministic_algorithms(True)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':16:8'
    os.environ['PYTHONHASHSEED'] = str(seed_n)


def gather_point_embedding(feat_buf, key: str, p2v_map: torch.Tensor) -> torch.Tensor:
    """
    从 feat_buf[key] 拿到特征，并按 p2v_map 映射到每个点的特征。
    - 要求 feat_buf[key] 是 [V, C] 的 2D Tensor（up1_pre 就是）
    - 做强校验；一旦不对齐，抛错定位。
    返回: [P, C]
    """
    assert key in feat_buf, f"{key} hook 未触发，请检查 contrast_feature_from='{key}' 的 hook 注册。"
    v = feat_buf[key]
    # 支持直接 Tensor 或 SparseConvTensor.features
    feats = v if isinstance(v, torch.Tensor) else (v.features if hasattr(v, "features") else v)
    assert isinstance(feats, torch.Tensor) and feats.dim() == 2, \
        f"{key} 期望 [V,C] Tensor，拿到的是 {type(v)} 维度={getattr(v, 'dim', lambda: 'NA')()}"

    # p2v_map 要是 Long & 同设备
    idx = p2v_map.view(-1)
    if idx.dtype != torch.long:
        idx = idx.long()
    if idx.device != feats.device:
        idx = idx.to(feats.device, non_blocking=True)

    # 强校验：索引合法
    V = feats.size(0)
    assert int(idx.min()) >= 0 and int(idx.max()) < V, \
        f"p2v_map 越界：min={int(idx.min())}, max={int(idx.max())}, V={V}。请确认使用 up1_pre 且映射一致。"

    point_emb = feats.index_select(0, idx)  # [P, C]
    return point_emb



if __name__ == '__main__':

    seed = 37
    setup(seed)
    device = "cuda:0"

    net = evspsegnet(cfg).train()
    net.cuda()

    # ---- 对比学习：只在启用时准备 ----
    use_contrast = bool(getattr(cfg, 'contrast_enabled', False))
    feat_src = getattr(cfg, 'contrast_feature_from', 'pa3')

    proj_head = None
    contrast_crit = None
    feat_buf = {}

    if use_contrast:
        def _save_out(name):
            def hook(module, inp, out):
                feat_buf[name] = out.features if hasattr(out, 'features') else out
            return hook

        if feat_src == 'conv1':
            net.conv1.register_forward_hook(_save_out('conv1'))
        elif feat_src == 'conv3':
            net.conv3.register_forward_hook(_save_out('conv3'))
        elif feat_src == 'pa3':
            net.pa3.register_forward_hook(_save_out('pa3'))
        elif feat_src == 'up1_pre':
            def _save_pre(name):
                def hook(module, inp):
                    feat_buf[name] = inp[0]
                return hook
            net.semantic_linear[0].register_forward_pre_hook(_save_pre('up1_pre'))

        # 选择损失：默认用更稳的“原型对比”
        loss_type = getattr(cfg, 'contrast_loss_type', 'prototype')  # 'prototype' / 'pixel'
        if loss_type == 'prototype':
            contrast_crit = PrototypeSupervisedContrastiveLoss(
            temperature=float(getattr(cfg, 'contrast_temperature', 0.07)),
            ignore_background=bool(getattr(cfg, 'contrast_ignore_background', True)),
            max_samples=int(getattr(cfg, 'contrast_max_samples', 15000)),  # ← 就加这一行
            class_balance=True,).cuda()
        else:
            contrast_crit = PixelWiseSupervisedContrastiveLoss(
                temperature=float(getattr(cfg, 'contrast_temperature', 0.07)),
                ignore_background=bool(getattr(cfg, 'contrast_ignore_background', True)),
                max_samples=int(getattr(cfg, 'contrast_max_samples', 15000)),
            ).cuda()

    # --- λ/分支控制（无 warmup）
    lambda_contrast = float(getattr(cfg, 'contrast_lambda', 0.0))
    final_lambda = float(getattr(cfg, 'contrast_lambda', 0.1))
    warmup_ep = int(getattr(cfg, 'contrast_warmup_epochs', 5))
    detach_feat = bool(getattr(cfg, 'contrast_detach_feature', True))  # 默认 True（关键）

    dataset = EvUAV(cfg, mode='train')
    train_sampler = torch.utils.data.sampler.RandomSampler(list(range(len(dataset))))
    train_dataloader = torch.utils.data.DataLoader(
        dataset, batch_size=cfg.batch_size, collate_fn=dataset.custom_collate, sampler=train_sampler
    )

    stc_criterion = STCLoss(k=cfg.k, t=cfg.t, cfg=cfg).cuda()

    optimizer = optim.Adam(filter(lambda p: p.requires_grad, net.parameters()), lr=cfg.lr)
    # 余弦退火（默认 eta_min=0）
    # scheduler = CosineAnnealingLR(optimizer, T_max=cfg.epochs, eta_min=1e-3)
    eta_min = 1e-6
    end_factor = eta_min / cfg.lr  # 目标lr / 初始lr
    scheduler = LinearLR(optimizer, start_factor=1.0, end_factor=end_factor, total_iters=cfg.epochs)

    best_loss = 1e5
    best_iou = 0
    proj_head = None  # 延迟创建（拿到通道数再建）

    # for val
    val_dataset = EvUAV(cfg, mode='val')
    val_dataloader = torch.utils.data.DataLoader(
        val_dataset, batch_size=cfg.batch_size, collate_fn=val_dataset.custom_collate
    )
    evaluter = evalute(cfg)

    # mlflow
    mlflow.set_experiment('train')
    with mlflow.start_run(run_name='train'):
        global_step = 0

        for epoch in range(cfg.epochs):
            # —— 新增：告知 STC++ 当前 epoch，用于 warmup ——
            if hasattr(stc_criterion, "set_epoch"):
                stc_criterion.set_epoch(epoch)
            net.train()
            running_loss = 0.0

            pbar = tqdm.tqdm(
                total=len(train_dataloader), unit="Batch", unit_scale=True,
                desc=f"Epoch: {epoch}", position=0, leave=True
            )

            for step, ev in enumerate(train_dataloader):
                feat_buf.clear()
                x = ev['voxel_ev']
                label = ev['seg_label'].cuda(non_blocking=True)   # 可能是一维 [P]
                p2v_map = ev['p2v_map'].long().cuda(non_blocking=True)

                preds, voxel = net(x)  # 前向之后，hook 已经把 conv1 特征放进 feat_buf

                # —— 原有 STC 损失（保持不变）——
                stc_loss = stc_criterion(voxel, p2v_map, preds, label.float())


                # ========= 等 FA 训练 / Equal-FA penalty =========
                fa_pen = torch.zeros([], device=preds.device)

                if bool(getattr(cfg, 'fa_equal_enabled', True)):
                    # 取点级前景概率（与你 val 阶段一致：preds[p2v_map]）
                    point_pred = preds[p2v_map].squeeze()  # [P] 或 [P,2]
                    if point_pred.ndim == 1:
                        # 二分类单通道，按 logit 处理
                        probs = torch.sigmoid(point_pred.float())
                    else:
                        # 多通道 → 取前景类1的概率
                        probs = torch.softmax(point_pred.float(), dim=-1)[:, 1]

                    gt = (label.view(-1) > 0).float()        # [P], 前景=1
                    neg_mask = (gt < 0.5).float()
                    if neg_mask.sum() > 0:
                        tau   = float(getattr(cfg, 'fa_tau',   0.5))      # 阈值
                        alpha = float(getattr(cfg, 'fa_alpha', 10.0))     # 平滑强度
                        # 平滑的“二值化”近似：σ(α(p-τ))
                        pred_soft = torch.sigmoid(alpha * (probs - tau))
                        # 近似 FA（在负样本上求均值）
                        fp_rate = (pred_soft * neg_mask).sum() / (neg_mask.sum() + 1e-8)

                        target_fa = float(getattr(cfg, 'fa_target', 1.63e-4))
                        # 只惩罚超出部分
                        l_fa = torch.clamp(fp_rate - target_fa, min=0.0)
                        fa_lambda = float(getattr(cfg, 'fa_lambda', 0.1))
                        fa_pen = fa_lambda * l_fa

                # ========= 对比（按开关）=========
                con_loss = torch.zeros([], device=preds.device)
                cur_lambda = 0.0 if epoch < warmup_ep else final_lambda

                if use_contrast and cur_lambda > 0.0:
                    # 1) 取来源键（建议 cfg 已设 up1_pre）
                    if   feat_src == 'conv1':   key = 'conv1'
                    elif feat_src == 'conv3':   key = 'conv3'
                    elif feat_src == 'pa3':     key = 'pa3'
                    elif feat_src == 'up1_pre': key = 'up1_pre'
                    else:
                        raise ValueError(f"未知的 contrast_feature_from: {feat_src}")

                    # 2) 稳健聚合到点级特征 [P, C]
                    point_emb = gather_point_embedding(feat_buf, key, p2v_map)

                    # 3) 与标签强校验一遍（防止任何潜在不对齐）
                    P = label.numel()
                    assert point_emb.size(0) == P, \
                        f"对齐失败: point_emb={point_emb.size(0)}, labels={P}。请确认 feature_from={feat_src} 与 p2v_map 对齐"

                    if detach_feat:
                        point_emb = point_emb.detach()

                    point_lbl = label.view(-1).long()  # [P]

                    # 4) 投影到对比空间（2层MLP + BN + L2）
                    if proj_head is None:
                        in_ch = point_emb.size(1)
                        hid = int(getattr(cfg, 'contrast_proj_hidden', 256))
                        out = int(getattr(cfg, 'contrast_proj_dim', 128))
                        proj_head = ContrastiveHead(in_dim=in_ch, hid=hid, out=out, p_drop=0.0).cuda()
                        optimizer.add_param_group({'params': proj_head.parameters(), 'lr': cfg.lr})
                    z = proj_head(point_emb)  # [P, out], 已 L2

                    # 5) 对比损失
                    loss_type = getattr(cfg, 'contrast_loss_type', 'prototype')
                    if loss_type == 'prototype':
                        con_loss = contrast_crit(z, point_lbl)  # 原型对比（推荐）
                    else:
                        emb_4d = z.t().unsqueeze(0).unsqueeze(-1)  # [1, D, P, 1]
                        tgt_4d = point_lbl.view(1, -1, 1)         # [1, P, 1]
                        con_loss = contrast_crit(emb_4d, tgt_4d)

                # ---- 总损失（注意用 cur_lambda）----
                loss = stc_loss + cur_lambda * con_loss + fa_pen

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                running_loss += float(loss.item())
                stc_main_val = getattr(stc_criterion, "_last_stc_main", None)
                tv2_val      = getattr(stc_criterion, "_last_tv2", None)
                postfix = {
                    "loss": f"{loss.item():.6f}",
                    "stc":  f"{stc_loss.item():.5f}",
                }
                if stc_main_val is not None:
                    postfix["stc_main"] = f"{stc_main_val:.5f}"
                if tv2_val is not None:
                    postfix["tv2"] = f"{tv2_val:.5f}"

                if use_contrast and cur_lambda > 0.0:
                    postfix["con"] = f"{con_loss.item():.5f}"
                    postfix["lam"] = f"{cur_lambda:.3f}"

                pbar.set_postfix(**postfix)
                pbar.update(1)

                # global_step 级日志如需可打开
                # mlflow.log_metric('loss_batch', float(loss.item()), step=global_step)
                # mlflow.log_metric('loss_contrast_batch', float(con_loss.item()), step=global_step)
                global_step += 1

                if loss.item() < best_loss:
                    os.makedirs(cfg.model_save_root, exist_ok=True)
                    torch.save(net.state_dict(), f"{cfg.model_save_root}/best_loss_seed{seed}.pt")
                    best_loss = float(loss.item())

                if (step + 1) % 100 == 0:
                    torch.cuda.empty_cache()

            pbar.close()
            scheduler.step()

            avg_train_loss = running_loss / max(1, len(train_dataloader))
            mlflow.log_metric('train_loss', float(avg_train_loss), step=epoch)
            mlflow.log_metric('train_contrast', float(con_loss.item()), step=epoch)  # 记录最后一个 batch 的对比损失

            # —— 每 5 个 epoch 验证一次 —— #
            if (epoch + 1) % 5 == 0:
                net.eval()
                with torch.no_grad():
                    if hasattr(evaluter, "reset") and callable(evaluter.reset):
                        evaluter.reset()
                    elif hasattr(evaluter, "matches"):
                        evaluter.matches = {}

                    for sample, ev in enumerate(val_dataloader):
                        x = ev['voxel_ev']
                        label = ev['seg_label'].float().cuda(non_blocking=True)
                        p2v_map = ev['p2v_map'].long().cuda(non_blocking=True)
                        ev_locs = ev['locs'].float().requires_grad_()

                        preds, voxel = net(x)
                        preds = preds[p2v_map].squeeze().cpu()

                        evaluter.matches[str(sample)] = {
                            'seg_pred': preds,
                            'seg_gt': label.cpu()
                        }

                    iou = evaluter.evaluate_semantic_segmantation_miou()
                    seg_acc = getattr(evaluter, 'evaluate_seg_acc', lambda: None)()
                    pd      = getattr(evaluter, 'evaluate_pd',      lambda: None)()
                    fa      = getattr(evaluter, 'evaluate_fa',      lambda: None)()

                    logline = f"[Val][Epoch {epoch+1}] iou:{float(iou):.9f}"
                    if seg_acc is not None: logline += f",seg_acc:{float(seg_acc):.9f}"
                    if pd is not None:      logline += f",pd:{float(pd):.9f}"
                    if fa is not None:      logline += f",fa:{float(fa):.9f}"
                    print(logline)

                    mlflow.log_metric('val_iou', float(iou), step=epoch)
                    if seg_acc is not None: mlflow.log_metric('val_seg_acc', float(seg_acc), step=epoch)
                    if pd is not None:      mlflow.log_metric('val_pd', float(pd), step=epoch)
                    if fa is not None:      mlflow.log_metric('val_fa', float(fa), step=epoch)

                    if float(iou) > best_iou:
                        best_iou = float(iou)
                        os.makedirs(cfg.model_save_root, exist_ok=True)
                        torch.save(net.state_dict(), f"{cfg.model_save_root}/best_iou_seed{seed}.pt")

                net.train()

