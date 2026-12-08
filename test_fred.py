"""Evaluate a trusted plain FRED state_dict on frame-aligned event clips."""
import os
import sys
import time

import torch
import tqdm

from utils.fred_metrics import FastRoc


def _maybe_filter_by_valid_mask(ev, preds: torch.Tensor, label_cpu: torch.Tensor, idx, ts, ev_locs: torch.Tensor):
    valid_mask = ev.get("valid_mask", None)
    if valid_mask is None:
        return preds, label_cpu, idx, ts, ev_locs
    vm = valid_mask.view(-1)
    if vm.dtype != torch.bool:
        vm = vm > 0
    vm_np = vm.cpu().numpy()
    preds = preds[vm]
    label_cpu = label_cpu[vm]
    idx = idx[vm_np]
    ev_locs = ev_locs[vm.to(ev_locs.device, non_blocking=True)]
    ts = ev_locs[:, 3]
    return preds, label_cpu, idx, ts, ev_locs


def main():
    if not any(a == "--config" or a.startswith("--config=") for a in sys.argv[1:]):
        sys.argv.extend(["--config", os.path.join(os.path.dirname(__file__), "configs", "fred_lstam.yaml")])
    from configs.configs import cfg
    from dataset.fred import FRED
    from model.lstam.unet import LSTAM

    t0 = time.time()
    tau = float(getattr(cfg, "eval_tau", 0.9))
    if cfg.batch_size != 1:
        raise ValueError("FRED detection metrics require one clip per batch")
    if not os.path.isfile(cfg.model_path):
        raise FileNotFoundError(f"Missing FRED checkpoint: {cfg.model_path}")
    net = LSTAM(cfg)
    execution = str(getattr(cfg, "inference_stsaa_mamba_execution", "compact")).lower()
    if execution not in {"compact", "direct_masked"}:
        raise ValueError(f"unknown inference execution: {execution}")
    if hasattr(net.encoder, "stsaa_mamba_execution"):
        net.encoder.stsaa_mamba_execution = execution
        net.decoder.dec_stsaa_mamba_execution = execution
    elif execution != "compact":
        raise ValueError("direct_masked inference requires the efficient branch")
    net.load_state_dict(torch.load(cfg.model_path, map_location="cpu", weights_only=True), strict=True)
    net = net.eval().cuda()
    dataset = FRED(cfg, mode=getattr(cfg, "test_split", "test"))
    loader = torch.utils.data.DataLoader(dataset, batch_size=cfg.batch_size, collate_fn=dataset.custom_collate)
    print(f"Evaluating FRED split: {getattr(cfg, 'test_split', 'test')!r} with {len(dataset)} samples", flush=True)
    print("dict load:", cfg.model_path, flush=True)

    inter = 0
    union = 0
    tp_pos = 0
    pos_total = 0
    roc = FastRoc(cfg)

    pbar = tqdm.tqdm(total=len(loader), desc="video", unit="video", unit_scale=True, position=0, leave=True)
    with torch.no_grad():
        for sample, ev in enumerate(loader):
            x = ev["voxel_ev"]
            label = ev["seg_label"].float().cuda()
            label_cpu = label.detach().cpu()
            p2v_map = ev["p2v_map"].long().cuda()
            ev_locs = ev["locs"].float()
            idx = ev["idx_label"]
            ts = ev_locs[:, 3]

            preds, _ = net(x)
            preds = preds[p2v_map].reshape(-1).cpu()
            preds, label_cpu, idx, ts, ev_locs = _maybe_filter_by_valid_mask(ev, preds, label_cpu, idx, ts, ev_locs)

            pred_bin_t = preds >= tau
            label_pos_t = label_cpu == 1
            inter += int((label_pos_t & pred_bin_t).sum().item())
            union += int((label_pos_t | pred_bin_t).sum().item())
            tp_pos += int((label_pos_t & pred_bin_t).sum().item())
            pos_total += int(label_pos_t.sum().item())

            roc.update(ts, preds, idx, label_cpu, ev_locs, tau)
            pbar.update(1)
    pbar.close()

    iou = inter / max(1, union)
    acc = tp_pos / max(1, pos_total)
    pd, fa = roc.result()
    print(
        f"[FRED fixed threshold] tau={tau:.2f} -> "
        f"IoU={iou:.6f}, Acc={acc:.6f}, Pd={pd:.6f}, Fa={fa:.6e}",
        flush=True,
    )
    print(
        f"[Counts] obj={roc.obj_num}, correct={roc.correct_num}, false={roc.false_num}, "
        f"frames={roc.frame_num}, denom={max(1, roc.frame_num * roc.roc_w * roc.roc_h)}, sec={time.time()-t0:.1f}",
        flush=True,
    )
    print(f"[Paper units] IoU={100*iou:.2f}%, Acc={100*acc:.2f}%, Pd={100*pd:.2f}%, Fa={1e4*fa:.2f} (1e-4)")


if __name__ == "__main__":
    main()
