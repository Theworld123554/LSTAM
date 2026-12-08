import os
import sys
import time
import random
import socket
from contextlib import nullcontext

# Keep the DDP/checkpoint compatibility change local to this FRED trainer.
# Other training entry points retain their original checkpoint behavior.
os.environ.setdefault("LSTAM_NONREENTRANT_CHECKPOINT", "1")

if not any(a == "--config" or a.startswith("--config=") for a in sys.argv[1:]):
    sys.argv += ["--config", os.path.join(os.path.dirname(__file__), "configs", "fred_lstam.yaml")]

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
from dataset.fred import FRED
from model.lstam.unet import LSTAM
from utils.eval import evalute
from utils.ms_sstc_loss import MSSSTCLoss


def setup(seed):
    print('random seed:' + str(seed), flush=True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.enabled = False
    os.environ['PYTHONHASHSEED'] = str(seed)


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


def _maybe_filter_by_valid_mask(ev, label: torch.Tensor, p2v_map: torch.Tensor, device):
    valid_mask = ev.get('valid_mask', None)
    if valid_mask is None:
        return label, p2v_map
    vm = valid_mask.view(-1)
    if vm.dtype != torch.bool:
        vm = vm > 0
    vm = vm.to(device, non_blocking=True)
    if int(vm.sum().item()) == 0:
        return None, None
    return label[vm], p2v_map[vm]


def train_worker(rank, world_size, master_port):
    if world_size > 1:
        _init_distributed(rank, world_size, master_port)
    else:
        torch.cuda.set_device(0)

    device = torch.device(f"cuda:{rank}")
    main_process = rank == 0
    seed = int(getattr(cfg, "seed", 37))
    setup(seed + rank)

    net = LSTAM(cfg).to(device).train()
    if world_size > 1:
        stsaa_checkpoint = bool(getattr(cfg, "STSAA_MAMBA_CHECKPOINT", False))
        if stsaa_checkpoint:
            # Sparse FRED clips do not use exactly the same parameter subset on
            # every iteration.  With activation checkpointing enabled, track
            # unused parameters dynamically instead of asserting a static graph.
            net = DDP(
                net,
                device_ids=[rank],
                output_device=rank,
                find_unused_parameters=True,
                gradient_as_bucket_view=True,
                bucket_cap_mb=16,
            )
        else:
            net = DDP(
                net,
                device_ids=[rank],
                output_device=rank,
                static_graph=True,
                gradient_as_bucket_view=True,
                bucket_cap_mb=16,
            )

    dataset = FRED(cfg, mode='train')
    if world_size > 1:
        train_sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True, seed=seed, drop_last=False)
    else:
        train_sampler = torch.utils.data.sampler.RandomSampler(list(range(len(dataset))))

    train_dataloader = torch.utils.data.DataLoader(dataset, batch_size=cfg.batch_size, collate_fn=dataset.custom_collate, sampler=train_sampler)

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
    eta_min = 1e-6
    scheduler = LinearLR(optimizer, start_factor=1.0, end_factor=eta_min / cfg.lr, total_iters=cfg.epochs)

    best_loss = 1e5
    best_iou = 0.0
    debug_max_steps = int(getattr(cfg, "debug_max_steps", 0))
    debug_skip_val = bool(getattr(cfg, "debug_skip_val", False))

    if main_process and not debug_skip_val:
        val_dataset = FRED(cfg, mode='val')
        val_dataloader = torch.utils.data.DataLoader(val_dataset, batch_size=cfg.batch_size, collate_fn=val_dataset.custom_collate)
        evaluter = evalute(cfg)
    else:
        val_dataloader = None
        evaluter = None

    if main_process:
        os.makedirs("mlruns", exist_ok=True)
        mlflow.set_tracking_uri("file:" + os.path.abspath("mlruns"))
        mlflow.set_experiment('train_fred')
        run_context = mlflow.start_run(run_name=f"train_fred_{world_size}gpu")
    else:
        run_context = nullcontext()

    try:
        with run_context:
            global_step = 0
            for epoch in range(cfg.epochs):
                if world_size > 1:
                    train_sampler.set_epoch(epoch)
                if hasattr(ms_sstc_criterion, "set_epoch"):
                    ms_sstc_criterion.set_epoch(epoch)
                if hasattr(_unwrap_model(net), "set_epoch"):
                    _unwrap_model(net).set_epoch(epoch)

                net.train()
                running_loss = 0.0
                running_ms_sstc = 0.0
                running_ms_sstc_main = 0.0
                running_tv2 = 0.0
                have_ms_sstc_main = False
                have_tv2 = False
                steps_done = 0
                epoch_t0 = time.time()

                pbar = None
                if main_process:
                    pbar = tqdm.tqdm(total=(debug_max_steps or len(train_dataloader)), unit="Batch", unit_scale=True, desc=f"Epoch: {epoch}", position=0, leave=True)

                for step, ev in enumerate(train_dataloader):
                    step_t0 = time.time()
                    x = ev['voxel_ev']
                    label = ev['seg_label'].to(device, non_blocking=True)
                    p2v_map = ev['p2v_map'].long().to(device, non_blocking=True)
                    label, p2v_map = _maybe_filter_by_valid_mask(ev, label, p2v_map, device)
                    has_labels = label is not None
                    if world_size > 1:
                        # All ranks must either enter backward or skip the batch.
                        valid = torch.tensor(int(has_labels), device=device)
                        dist.all_reduce(valid, op=dist.ReduceOp.MIN)
                        has_labels = bool(valid.item())
                    if not has_labels:
                        del x, label, p2v_map, ev
                        continue

                    # Release the preceding step's gradient buffers before building
                    # the next sample's activations.  The original NeRDD loop did
                    # this after forward/loss, which can hold both at once and OOM
                    # on dense FRED clips without changing the effective batch.
                    optimizer.zero_grad(set_to_none=True)

                    preds, voxel = net(x)
                    loss = ms_sstc_criterion(voxel, p2v_map, preds, label.float())

                    loss.backward()
                    optimizer.step()

                    loss_value = float(loss.item())
                    steps_done += 1
                    global_step += 1
                    running_loss += loss_value
                    running_ms_sstc += loss_value
                    ms_sstc_main_val = getattr(ms_sstc_criterion, "_last_ms_sstc_main", None)
                    if ms_sstc_main_val is not None:
                        running_ms_sstc_main += float(ms_sstc_main_val)
                        have_ms_sstc_main = True
                    tv2_val = getattr(ms_sstc_criterion, "_last_tv2", None)
                    if tv2_val is not None:
                        running_tv2 += float(tv2_val)
                        have_tv2 = True

                    if main_process:
                        dt = time.time() - step_t0
                        mem = torch.cuda.max_memory_allocated(device) / 1024**3
                        pbar.set_postfix(loss=f"{loss_value:.5f}", sec=f"{dt:.1f}", peak=f"{mem:.1f}G")
                        pbar.update(1)
                        print(f"[StepTime][rank0][epoch {epoch} step {step}] sec:{dt:.3f},loss:{loss_value:.6f},peak_gb:{mem:.3f}", flush=True)

                    if main_process and loss_value < best_loss and not debug_max_steps:
                        best_loss = loss_value
                        os.makedirs(cfg.model_save_root, exist_ok=True)
                        _save_checkpoint(net, f"{cfg.model_save_root}/best_loss_seed{seed}.pt")

                    # Do not retain the preceding clip's sparse input/output while
                    # DataLoader collates the next clip on the GPU.  Dense FRED
                    # clips can otherwise overlap in memory at the iterator boundary.
                    del loss, preds, voxel, x, label, p2v_map, ev

                    if debug_max_steps and steps_done >= debug_max_steps:
                        break
                    if (step + 1) % 50 == 0:
                        torch.cuda.empty_cache()

                if pbar is not None:
                    pbar.close()
                scheduler.step()

                denom = max(1, steps_done)
                avg_train_loss = _reduce_mean(running_loss / denom, device, world_size)
                avg_ms_sstc = _reduce_mean(running_ms_sstc / denom, device, world_size)
                avg_ms_sstc_main = _reduce_mean(running_ms_sstc_main / denom, device, world_size) if have_ms_sstc_main else None
                avg_tv2 = _reduce_mean(running_tv2 / denom, device, world_size) if have_tv2 else None

                if main_process:
                    logline = f"[Train][Epoch {epoch+1}] loss:{avg_train_loss:.6f},ms_sstc:{avg_ms_sstc:.5f},steps:{steps_done},epoch_sec:{time.time()-epoch_t0:.1f}"
                    if avg_ms_sstc_main is not None:
                        logline += f",ms_sstc_main:{avg_ms_sstc_main:.5f}"
                    if avg_tv2 is not None:
                        logline += f",tv2:{avg_tv2:.5f}"
                    print(logline, flush=True)
                    mlflow.log_metric('train_loss', float(avg_train_loss), step=epoch)

                if debug_max_steps:
                    break

                if main_process and (not debug_skip_val) and (epoch + 1) % 5 == 0:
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
                            label, p2v_map = _maybe_filter_by_valid_mask(ev, label, p2v_map, device)
                            if label is None:
                                continue
                            preds, voxel = _unwrap_model(net)(x)
                            preds = preds[p2v_map].reshape(-1).cpu()
                            evaluter.matches[str(sample)] = {'seg_pred': preds, 'seg_gt': label.cpu()}
                        eval_tau = float(getattr(cfg, 'eval_tau', 0.9))
                        iou = evaluter.evaluate_semantic_segmantation_miou(thresh=eval_tau)
                        seg_acc = getattr(evaluter, 'evaluate_seg_acc', lambda thresh=eval_tau: None)(thresh=eval_tau)
                        logline = f"[Val][Epoch {epoch+1}] tau:{eval_tau:.3f},iou:{float(iou):.9f}"
                        if seg_acc is not None:
                            logline += f",seg_acc:{float(seg_acc):.9f}"
                        print(logline, flush=True)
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
    if requested_gpus > available_gpus:
        raise RuntimeError(f"Requested {requested_gpus} GPUs, visible {available_gpus}")
    if requested_gpus == 1:
        train_worker(0, 1, None)
    else:
        master_port = _find_free_port()
        print(f"Using DDP FRED training on {requested_gpus} GPUs", flush=True)
        mp.spawn(train_worker, nprocs=requested_gpus, args=(requested_gpus, master_port), join=True)


if __name__ == '__main__':
    main()
