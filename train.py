import os
from configs.configs import cfg
import torch
import numpy as np
from dataset.ev_uav import EvUAV
import random
from model.lstam.unet import LSTAM
from utils.ms_sstc_loss import MSSSTCLoss

import torch.optim as optim
from torch.optim.lr_scheduler import LinearLR
import mlflow
import tqdm
from utils.eval import evalute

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
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.enabled = False
    # torch.use_deterministic_algorithms(True)
    # os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':16:8'
    os.environ['PYTHONHASHSEED'] = str(seed_n)




if __name__ == '__main__':

    seed = 37
    setup(seed)

    net = LSTAM(cfg).train()
    net.cuda()

    dataset = EvUAV(cfg, mode='train')
    train_sampler = torch.utils.data.sampler.RandomSampler(list(range(len(dataset))))
    train_dataloader = torch.utils.data.DataLoader(
        dataset, batch_size=cfg.batch_size, collate_fn=dataset.custom_collate, sampler=train_sampler
    )

    ms_sstc_criterion = MSSSTCLoss(k=cfg.k, t=cfg.t, cfg=cfg).cuda()

    gate_names = ["gate_proj", "ms3m_gate", "normL", "normS", "gamma_ms", "gamma_long"]
    gate_params, base_params = [], []
    for n, p in net.named_parameters():
        if not p.requires_grad:
            continue
        if any(k in n for k in gate_names):
            gate_params.append(p)
        else:
            base_params.append(p)
    optimizer = optim.AdamW([
        {"params": gate_params, "lr": cfg.lr, "weight_decay": 0.0},
        {"params": base_params, "lr": cfg.lr, "weight_decay": getattr(cfg, "weight_decay", 0.0)},
    ])
    eta_min = 1e-4
    end_factor = eta_min / cfg.lr
    scheduler = LinearLR(optimizer, start_factor=1.0, end_factor=end_factor, total_iters=cfg.epochs)

    best_loss = 1e5
    best_iou = 0

    # for val
    val_dataset = EvUAV(cfg, mode='val')
    val_dataloader = torch.utils.data.DataLoader(
        val_dataset, batch_size=cfg.batch_size, collate_fn=val_dataset.custom_collate
    )
    evaluter = evalute(cfg)

    # mlflow
    os.makedirs("mlruns", exist_ok=True)
    mlflow.set_tracking_uri("file:" + os.path.abspath("mlruns"))
    mlflow.set_experiment('train')
    with mlflow.start_run(run_name='train'):
        global_step = 0
        for epoch in range(cfg.epochs):
            if hasattr(ms_sstc_criterion, "set_epoch"):
                ms_sstc_criterion.set_epoch(epoch)
            if hasattr(net, "set_epoch"):
                net.set_epoch(epoch)
            net.train()
            running_loss = 0.0
            running_ms_sstc = 0.0
            running_ms_sstc_main = 0.0
            running_tv2 = 0.0
            have_ms_sstc_main = False
            have_tv2 = False

            pbar = tqdm.tqdm(
                total=len(train_dataloader), unit="Batch", unit_scale=True,
                desc=f"Epoch: {epoch}", position=0, leave=True
            )

            for step, ev in enumerate(train_dataloader):
                x = ev['voxel_ev']
                label = ev['seg_label'].cuda(non_blocking=True)
                p2v_map = ev['p2v_map'].long().cuda(non_blocking=True)

                preds, voxel = net(x)

                ms_sstc_loss = ms_sstc_criterion(voxel, p2v_map, preds, label.float())

                # Total loss.
                loss = ms_sstc_loss

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                running_loss += float(loss.item())
                running_ms_sstc += float(ms_sstc_loss.item())
                ms_sstc_main_val = getattr(ms_sstc_criterion, "_last_ms_sstc_main", None)
                if ms_sstc_main_val is not None:
                    running_ms_sstc_main += float(ms_sstc_main_val)
                    have_ms_sstc_main = True
                tv2_val = getattr(ms_sstc_criterion, "_last_tv2", None)
                if tv2_val is not None:
                    running_tv2 += float(tv2_val)
                    have_tv2 = True

                postfix = {
                    "loss": f"{loss.item():.6f}",
                    "ms_sstc": f"{ms_sstc_loss.item():.5f}",
                }
                if ms_sstc_main_val is not None:
                    postfix["ms_sstc_main"] = f"{ms_sstc_main_val:.5f}"
                if tv2_val is not None:
                    postfix["tv2"] = f"{tv2_val:.5f}"

                pbar.set_postfix(**postfix)
                pbar.update(1)

                # Enable batch-level logging here if needed.
                # mlflow.log_metric('loss_batch', float(loss.item()), step=global_step)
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
            avg_ms_sstc = running_ms_sstc / max(1, len(train_dataloader))
            avg_ms_sstc_main = running_ms_sstc_main / max(1, len(train_dataloader)) if have_ms_sstc_main else None
            avg_tv2 = running_tv2 / max(1, len(train_dataloader)) if have_tv2 else None
            mlflow.log_metric('train_loss', float(avg_train_loss), step=epoch)

            if (epoch + 1) % 5 == 0:
                logline = f"[Train][Epoch {epoch+1}] loss:{avg_train_loss:.6f},ms_sstc:{avg_ms_sstc:.5f}"
                if avg_ms_sstc_main is not None:
                    logline += f",ms_sstc_main:{avg_ms_sstc_main:.5f}"
                if avg_tv2 is not None:
                    logline += f",tv2:{avg_tv2:.5f}"
                print(logline)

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
