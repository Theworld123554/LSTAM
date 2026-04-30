import os
import random
import socket
from contextlib import nullcontext

import mlflow
import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.optim as optim
import tqdm
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim.lr_scheduler import LinearLR
from torch.utils.data.distributed import DistributedSampler

from configs.configs import cfg
from dataset.ev_uav import EvUAV
from model.lstam.unet import LSTAM
from utils.eval import evalute
from utils.ms_sstc_loss import MSSSTCLoss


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


def _find_free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _init_distributed(rank, world_size, master_port):
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ["MASTER_PORT"] = str(master_port)
    torch.cuda.set_device(rank)
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)


def _cleanup_distributed():
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def _is_main_process(rank):
    return rank == 0


def _reduce_mean(value, device, world_size):
    if world_size <= 1:
        return float(value)
    tensor = torch.tensor(float(value), dtype=torch.float32, device=device)
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    tensor /= float(world_size)
    return float(tensor.item())


def _unwrap_model(net):
    return net.module if isinstance(net, DDP) else net


def _save_checkpoint(net, path):
    torch.save(_unwrap_model(net).state_dict(), path)


def train_worker(rank, world_size, master_port):
    if world_size > 1:
        _init_distributed(rank, world_size, master_port)
    else:
        torch.cuda.set_device(0)

    seed = int(getattr(cfg, "seed", 37))
    setup(seed + rank)
    device = torch.device(f"cuda:{rank}")
    main_process = _is_main_process(rank)

    net = LSTAM(cfg).to(device).train()
    if world_size > 1:
        net = DDP(net, device_ids=[rank], output_device=rank, find_unused_parameters=True)

    dataset = EvUAV(cfg, mode='train')
    if world_size > 1:
        train_sampler = DistributedSampler(
            dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            seed=seed,
            drop_last=False,
        )
    else:
        train_sampler = torch.utils.data.sampler.RandomSampler(list(range(len(dataset))))

    train_dataloader = torch.utils.data.DataLoader(
        dataset, batch_size=cfg.batch_size, collate_fn=dataset.custom_collate, sampler=train_sampler
    )

    ms_sstc_criterion = MSSSTCLoss(k=cfg.k, t=cfg.t, cfg=cfg).to(device)

    gate_names = ["gate_proj", "ms3m_gate", "normL", "normS", "gamma_ms", "gamma_long"]
    gate_params, base_params = [], []
    for n, p in _unwrap_model(net).named_parameters():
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

    if main_process:
        val_dataset = EvUAV(cfg, mode='val')
        val_dataloader = torch.utils.data.DataLoader(
            val_dataset, batch_size=cfg.batch_size, collate_fn=val_dataset.custom_collate
        )
        evaluter = evalute(cfg)
    else:
        val_dataloader = None
        evaluter = None

    if main_process:
        os.makedirs("mlruns", exist_ok=True)
        mlflow.set_tracking_uri("file:" + os.path.abspath("mlruns"))
        mlflow.set_experiment('train')
        run_context = mlflow.start_run(run_name='train' if world_size == 1 else f'train_ddp_{world_size}gpu')
    else:
        run_context = nullcontext()

    try:
        with run_context:
            global_step = 0
            for epoch in range(cfg.epochs):
                if world_size > 1:
                    train_sampler.set_epoch(epoch)

                criterion_epoch = getattr(ms_sstc_criterion, "set_epoch", None)
                if callable(criterion_epoch):
                    criterion_epoch(epoch)
                model_epoch = getattr(_unwrap_model(net), "set_epoch", None)
                if callable(model_epoch):
                    model_epoch(epoch)

                net.train()
                running_loss = 0.0
                running_ms_sstc = 0.0
                running_ms_sstc_main = 0.0
                running_tv2 = 0.0
                have_ms_sstc_main = False
                have_tv2 = False

                pbar = None
                if main_process:
                    pbar = tqdm.tqdm(
                        total=len(train_dataloader), unit="Batch", unit_scale=True,
                        desc=f"Epoch: {epoch}", position=0, leave=True
                    )

                for step, ev in enumerate(train_dataloader):
                    x = ev['voxel_ev']
                    label = ev['seg_label'].to(device, non_blocking=True)
                    p2v_map = ev['p2v_map'].long().to(device, non_blocking=True)

                    preds, voxel = net(x)

                    ms_sstc_loss = ms_sstc_criterion(voxel, p2v_map, preds, label.float())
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

                    if main_process:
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

                    global_step += 1

                    if main_process and loss.item() < best_loss:
                        os.makedirs(cfg.model_save_root, exist_ok=True)
                        _save_checkpoint(net, f"{cfg.model_save_root}/best_loss_seed{seed}.pt")
                        best_loss = float(loss.item())

                    if (step + 1) % 100 == 0:
                        torch.cuda.empty_cache()

                if pbar is not None:
                    pbar.close()
                scheduler.step()

                local_steps = max(1, len(train_dataloader))
                avg_train_loss = running_loss / local_steps
                avg_ms_sstc = running_ms_sstc / local_steps
                avg_ms_sstc_main = running_ms_sstc_main / local_steps if have_ms_sstc_main else None
                avg_tv2 = running_tv2 / local_steps if have_tv2 else None

                avg_train_loss = _reduce_mean(avg_train_loss, device, world_size)
                avg_ms_sstc = _reduce_mean(avg_ms_sstc, device, world_size)
                if avg_ms_sstc_main is not None:
                    avg_ms_sstc_main = _reduce_mean(avg_ms_sstc_main, device, world_size)
                if avg_tv2 is not None:
                    avg_tv2 = _reduce_mean(avg_tv2, device, world_size)

                if main_process:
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
                                label = ev['seg_label'].float().to(device, non_blocking=True)
                                p2v_map = ev['p2v_map'].long().to(device, non_blocking=True)

                                preds, voxel = _unwrap_model(net)(x)
                                preds = preds[p2v_map].squeeze().cpu()

                                evaluter.matches[str(sample)] = {
                                    'seg_pred': preds,
                                    'seg_gt': label.cpu()
                                }

                            iou = evaluter.evaluate_semantic_segmantation_miou()
                            seg_acc = getattr(evaluter, 'evaluate_seg_acc', lambda: None)()
                            logline = f"[Val][Epoch {epoch+1}] iou:{float(iou):.9f}"
                            if seg_acc is not None:
                                logline += f",seg_acc:{float(seg_acc):.9f}"
                            print(logline)

                            mlflow.log_metric('val_iou', float(iou), step=epoch)
                            if seg_acc is not None:
                                mlflow.log_metric('val_seg_acc', float(seg_acc), step=epoch)

                            if float(iou) > best_iou:
                                best_iou = float(iou)
                                os.makedirs(cfg.model_save_root, exist_ok=True)
                                _save_checkpoint(net, f"{cfg.model_save_root}/best_iou_seed{seed}.pt")

                        net.train()

                if world_size > 1:
                    dist.barrier()
    finally:
        _cleanup_distributed()


def main():
    requested_gpus = int(getattr(cfg, "gpus", 1))
    if requested_gpus < 1:
        raise ValueError("--gpus must be >= 1")

    available_gpus = torch.cuda.device_count()
    if available_gpus <= 0:
        raise RuntimeError("CUDA is required for training")
    if requested_gpus > available_gpus:
        raise RuntimeError(f"Requested {requested_gpus} GPUs, but only {available_gpus} CUDA devices are visible")

    if requested_gpus == 1:
        train_worker(rank=0, world_size=1, master_port=None)
    else:
        master_port = _find_free_port()
        print(f"Using DDP training on {requested_gpus} GPUs")
        mp.spawn(train_worker, nprocs=requested_gpus, args=(requested_gpus, master_port), join=True)


if __name__ == '__main__':
    main()

