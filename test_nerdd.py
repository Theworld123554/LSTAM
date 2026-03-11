import os
import torch
import sys
import re
if "--config" not in sys.argv:
    sys.argv += ["--config", os.path.join(os.path.dirname(__file__), "configs", "nerdd.yaml")]
from configs.configs import cfg
from dataset.nerdd import NeRDD
from model.lstam.unet import LSTAM
from utils.eval import evalute
from utils.vis_nerdd import render_event_frame, bbox_from_supervised_pos_events, bboxes_from_supervised_pos_events
import tqdm
import cv2
import numpy as np


def _maybe_filter_by_valid_mask(ev, preds: torch.Tensor, label_cpu: torch.Tensor, idx, ts, ev_locs: torch.Tensor):
    valid_mask = ev.get('valid_mask', None)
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


def _extract_seq_tag(npz_name: str) -> str:
    stem = os.path.splitext(os.path.basename(npz_name))[0]
    m = re.match(r"^(Archive_\d+_\d+)_", stem)
    if m:
        return m.group(1)
    parts = stem.split("_")
    if len(parts) >= 3 and parts[0] == "Archive":
        return "_".join(parts[:3])
    return "unknown_seq"


def _frame_mask_from_tbin(coords_full: np.ndarray, whole_t: int, center_ratio: float, width_bins: int) -> np.ndarray:
    n = int(coords_full.shape[0])
    if n <= 0:
        return np.zeros((0,), dtype=bool)
    t = coords_full[:, 2].astype(np.int32, copy=False)
    c = int(round(np.clip(float(center_ratio), 0.0, 1.0) * float(max(whole_t - 1, 1))))
    hw = max(1, int(width_bins) // 2)
    mask = (t >= c - hw) & (t <= c + hw)
    if np.any(mask):
        return mask
    c = int(np.median(t))
    mask = (t >= c - hw) & (t <= c + hw)
    if np.any(mask):
        return mask
    return np.ones((n,), dtype=bool)


def _parse_sample_meta(npz_name: str):
    stem = os.path.splitext(os.path.basename(npz_name))[0]
    m = re.match(r"^(Archive_\d+)_(\d+)_(?:clip|blank)_([0-9p]+)_([0-9p]+)$", stem)
    if not m:
        return None
    archive = m.group(1)
    seq = m.group(2)
    t0 = float(m.group(3).replace("p", "."))
    t1 = float(m.group(4).replace("p", "."))
    return archive, seq, f"{archive}_{seq}", t0, t1


def _map_box_to_src(x1: int, y1: int, x2: int, y2: int, *, dst_w: int, dst_h: int, src_w: int, src_h: int):
    scale = float(dst_w) / float(src_w)
    pad_y = (float(dst_h) - float(src_h) * scale) * 0.5
    inv = 1.0 / max(scale, 1e-8)
    x1s = int(round(float(x1) * inv))
    x2s = int(round(float(x2) * inv))
    y1s = int(round((float(y1) - pad_y) * inv))
    y2s = int(round((float(y2) - pad_y) * inv))
    x1s = max(0, min(src_w - 1, x1s))
    x2s = max(0, min(src_w - 1, x2s))
    y1s = max(0, min(src_h - 1, y1s))
    y2s = max(0, min(src_h - 1, y2s))
    if x2s < x1s:
        x1s, x2s = x2s, x1s
    if y2s < y1s:
        y1s, y2s = y2s, y1s
    return x1s, y1s, x2s, y2s


def _render_raw_event_window(
    raw_pack,
    *,
    t_center: float,
    window_s: float,
    min_events: int,
    max_window_s: float,
    mode: str,
    q: float,
    gamma: float,
    blur_ksize: int,
    bg_level: int,
    res: tuple,
):
    x_all, y_all, p_all, t_s = raw_pack
    if t_s.size == 0:
        return None
    w_cur = max(1e-4, float(window_s))
    i0 = i1 = 0
    for _ in range(8):
        a = max(0.0, float(t_center) - 0.5 * w_cur)
        b = min(float(t_s[-1]), float(t_center) + 0.5 * w_cur)
        i0 = int(np.searchsorted(t_s, a, side="left"))
        i1 = int(np.searchsorted(t_s, b, side="left"))
        if (i1 - i0) >= int(min_events) or w_cur >= float(max_window_s):
            break
        w_cur = min(float(max_window_s), w_cur * 2.0)
    if i1 <= i0:
        return None
    n = int(i1 - i0)
    coords_raw = np.zeros((n, 3), dtype=np.int32)
    coords_raw[:, 0] = x_all[i0:i1]
    coords_raw[:, 1] = y_all[i0:i1]
    return render_event_frame(
        coords_raw,
        p_all[i0:i1],
        res=res,
        mode=mode,
        q=q,
        gamma=gamma,
        blur_ksize=blur_ksize,
        bg_level=bg_level,
    )


def _normalize_frame_centers(v):
    if isinstance(v, str):
        vals = []
        for x in v.split(","):
            x = x.strip()
            if not x:
                continue
            try:
                vals.append(float(x))
            except Exception:
                pass
    elif isinstance(v, (list, tuple)):
        vals = []
        for x in v:
            try:
                vals.append(float(x))
            except Exception:
                pass
    else:
        try:
            vals = [float(v)]
        except Exception:
            vals = []
    vals = [max(0.0, min(1.0, x)) for x in vals]
    if not vals:
        vals = [0.35, 0.65]
    return vals


if __name__ == '__main__':
    device = "cuda:0"

    net = LSTAM(cfg).eval()
    net.cuda()

    test_split = getattr(cfg, "test_split", "test")
    dataset = NeRDD(cfg, mode=test_split)

    test_dataloader = torch.utils.data.DataLoader(
        dataset, batch_size=cfg.batch_size, collate_fn=dataset.custom_collate
    )

    print(f"Evaluating split: '{test_split}' with {len(dataset)} samples")

    net.load_state_dict(torch.load(cfg.model_path))
    print('dict load: ', cfg.model_path)

    pbar = tqdm.tqdm(
        total=len(test_dataloader),
        desc='video',
        unit='video',
        unit_scale=True,
        position=0,
        leave=True
    )

    evaluter = evalute(cfg)

    triplet_paths = []
    eval_tau = float(getattr(cfg, "eval_tau", 0.9))
    vis_dir = getattr(cfg, "vis_dir", os.path.join(getattr(cfg, "curves_dir", "."), "vis"))
    model_prefix = os.path.splitext(os.path.basename(getattr(cfg, "model_path", "model.pt")))[0]
    vis_backend = str(getattr(cfg, "vis_backend", "nerdd2d")).lower()
    vis_mode = str(getattr(cfg, "vis_mode", "gray_white")).lower()
    vis_q = float(getattr(cfg, "vis_q", 99.5))
    vis_gamma = float(getattr(cfg, "vis_gamma", 0.6))
    vis_blur = int(getattr(cfg, "vis_blur", 0))
    vis_bg_level = int(getattr(cfg, "vis_bg_level", 24))
    vis_frame_centers = _normalize_frame_centers(getattr(cfg, "vis_frame_centers", [0.35, 0.65]))
    vis_frame_bins = int(getattr(cfg, "vis_frame_bins", 24))
    vis_event_window_s = float(getattr(cfg, "vis_event_window_s", 0.04))
    vis_event_min_events = int(getattr(cfg, "vis_event_min_events", 12000))
    vis_event_max_window_s = float(getattr(cfg, "vis_event_max_window_s", 0.5))
    vis_data_root = str(getattr(cfg, "nerdd_data_root", os.path.join("NeRDD", "DATA")))
    vis_min_pos_events = int(getattr(cfg, "vis_min_pos_events", 50))
    vis_bbox_mode = str(getattr(cfg, "vis_bbox_mode", "cc")).lower()  # 'cc' or 'envelope'
    vis_cc_topk = int(getattr(cfg, "vis_cc_topk", 3))
    vis_cc_min_area = int(getattr(cfg, "vis_cc_min_area", 30))
    vis_cc_dilate = int(getattr(cfg, "vis_cc_dilate_ksize", 3))
    os.makedirs(vis_dir, exist_ok=True)
    current_raw_seq = None
    current_raw_pack = None

    for sample, ev in enumerate(test_dataloader):
        with torch.no_grad():
            x = ev['voxel_ev']
            label = ev['seg_label'].float().cuda()
            label_cpu = label.detach().cpu()
            p2v_map = ev['p2v_map'].long().cuda()
            ev_locs = ev['locs'].float().requires_grad_()
            idx = ev['idx_label']
            ts = ev_locs[:, 3]
            valid_mask = ev.get("valid_mask", None)
            p01_full = ev.get("p01", None)

            preds, voxel = net(x)
            preds = preds[p2v_map].squeeze().cpu()

            # Keep full (unfiltered) arrays for visualization context.
            coords_full = ev_locs[:, 1:4].detach().cpu().numpy().astype(np.int32, copy=False)
            label_full = label_cpu.numpy()
            valid_full = (
                valid_mask.detach().cpu().numpy()
                if valid_mask is not None
                else np.ones((coords_full.shape[0],), dtype=np.uint8)
            )
            p01_np = (
                p01_full.detach().cpu().numpy().astype(np.float32, copy=False)
                if p01_full is not None
                else np.zeros((coords_full.shape[0],), dtype=np.float32)
            )
            preds_full = preds.numpy()

            preds, label_cpu, idx, ts, ev_locs = _maybe_filter_by_valid_mask(
                ev, preds, label_cpu, idx, ts, ev_locs
            )

            if cfg.eval:
                evaluter.matches[str(sample)] = {}
                evaluter.matches[str(sample)]['seg_pred'] = preds
                evaluter.matches[str(sample)]['seg_gt'] = label_cpu
                if cfg.roc:
                    evaluter.roc_update(ts, preds, idx, label_cpu, ev_locs)

            if getattr(cfg, "save", False) or bool(getattr(cfg, "vis", False)):
                if vis_backend in {"nerdd2d", "2d"}:
                    sample_name = dataset.file_list[sample] if sample < len(dataset.file_list) else f"sample{sample:04d}.npz"
                    sample_stem = os.path.splitext(os.path.basename(sample_name))[0]
                    meta = _parse_sample_meta(sample_name)
                    seq_tag = _extract_seq_tag(sample_name)
                    seq_dir = os.path.join(vis_dir, seq_tag)
                    pred_dir = os.path.join(seq_dir, "ours")
                    gt_dir = os.path.join(seq_dir, "GT")
                    os.makedirs(pred_dir, exist_ok=True)
                    os.makedirs(gt_dir, exist_ok=True)

                    for frame_id, center_ratio in enumerate(vis_frame_centers):
                        frame_mask = _frame_mask_from_tbin(
                            coords_full,
                            whole_t=int(getattr(cfg, "whole_t", 8000)),
                            center_ratio=float(center_ratio),
                            width_bins=vis_frame_bins,
                        )
                        coords_vis = coords_full[frame_mask]
                        label_vis = label_full[frame_mask]
                        valid_vis = valid_full[frame_mask]
                        p01_vis = p01_np[frame_mask]
                        pred_vis = preds_full[frame_mask]

                        src_w = 1280
                        src_h = 720
                        img = None
                        if meta is not None:
                            archive, seq, _, t0_clip, t1_clip = meta
                            seq_key = f"{archive}/{seq}"
                            if seq_key != current_raw_seq:
                                current_raw_seq = None
                                current_raw_pack = None
                                ev_path = os.path.join(vis_data_root, archive, str(seq), "Event", "output_events.npz")
                                if os.path.isfile(ev_path):
                                    arr = np.load(ev_path)["data"]
                                    x_all = arr[:, 0].astype(np.int32, copy=False)
                                    y_all = arr[:, 1].astype(np.int32, copy=False)
                                    p_all = (arr[:, 2].astype(np.int8, copy=False) > 0).astype(np.float32, copy=False)
                                    t_us = arr[:, 3].astype(np.int64, copy=False)
                                    t_s = (t_us - t_us[0]).astype(np.float64) / 1e6
                                    current_raw_pack = (x_all, y_all, p_all, t_s)
                                    current_raw_seq = seq_key
                            if current_raw_pack is not None:
                                x_all, y_all, p_all, t_s = current_raw_pack
                                src_w = int(x_all.max()) + 1 if x_all.size else 1280
                                src_h = int(y_all.max()) + 1 if y_all.size else 720
                                tc = float(t0_clip) + float(center_ratio) * (float(t1_clip) - float(t0_clip))
                                img = _render_raw_event_window(
                                    (x_all, y_all, p_all, t_s),
                                    t_center=tc,
                                    window_s=vis_event_window_s,
                                    min_events=vis_event_min_events,
                                    max_window_s=vis_event_max_window_s,
                                    mode=vis_mode,
                                    q=vis_q,
                                    gamma=vis_gamma,
                                    blur_ksize=vis_blur,
                                    bg_level=vis_bg_level,
                                    res=(src_w, src_h),
                                )
                        if img is None:
                            img = render_event_frame(
                                coords_vis,
                                p01_vis,
                                res=tuple(getattr(cfg, "res", [346, 260])),
                                mode=vis_mode,
                                q=vis_q,
                                gamma=vis_gamma,
                                blur_ksize=vis_blur,
                                bg_level=vis_bg_level,
                            )
                            src_w = int(img.shape[1])
                            src_h = int(img.shape[0])

                        if vis_bbox_mode == "envelope":
                            box_gt = bbox_from_supervised_pos_events(
                                coords_vis, label_vis, valid_vis, min_pos_events=vis_min_pos_events
                            )
                            gt_boxes = [box_gt] if box_gt is not None else []
                        else:
                            gt_boxes = bboxes_from_supervised_pos_events(
                                coords_vis,
                                label_vis,
                                valid_vis,
                                res=tuple(getattr(cfg, "res", [346, 260])),
                                min_pos_events=vis_min_pos_events,
                                topk=vis_cc_topk,
                                min_area=vis_cc_min_area,
                                dilate_ksize=vis_cc_dilate,
                            )
                        pred_bin = (pred_vis >= eval_tau).astype(np.float32)
                        if vis_bbox_mode == "envelope":
                            box_pred = bbox_from_supervised_pos_events(
                                coords_vis, pred_bin, valid_vis, min_pos_events=vis_min_pos_events
                            )
                            pred_boxes = [box_pred] if box_pred is not None else []
                        else:
                            pred_boxes = bboxes_from_supervised_pos_events(
                                coords_vis,
                                pred_bin,
                                valid_vis,
                                res=tuple(getattr(cfg, "res", [346, 260])),
                                min_pos_events=vis_min_pos_events,
                                topk=vis_cc_topk,
                                min_area=vis_cc_min_area,
                                dilate_ksize=vis_cc_dilate,
                            )
                        img_gt = img.copy()
                        img_pred = img.copy()
                        dst_w, dst_h = tuple(getattr(cfg, "res", [346, 260]))

                        for box in gt_boxes:
                            if box is None:
                                continue
                            x1, y1, x2, y2 = box
                            x1, y1, x2, y2 = _map_box_to_src(
                                x1, y1, x2, y2, dst_w=int(dst_w), dst_h=int(dst_h), src_w=int(src_w), src_h=int(src_h)
                            )
                            cv2.rectangle(img_gt, (x1, y1), (x2, y2), (0, 255, 255), 2)
                        for box in pred_boxes:
                            if box is None:
                                continue
                            x1, y1, x2, y2 = box
                            x1, y1, x2, y2 = _map_box_to_src(
                                x1, y1, x2, y2, dst_w=int(dst_w), dst_h=int(dst_h), src_w=int(src_w), src_h=int(src_h)
                            )
                            cv2.rectangle(img_pred, (x1, y1), (x2, y2), (0, 255, 0), 2)

                        pred_path = os.path.join(pred_dir, f"{sample_stem}_f{frame_id}.png")
                        gt_path = os.path.join(gt_dir, f"{sample_stem}_f{frame_id}.png")
                        cv2.imwrite(pred_path, img_pred)
                        cv2.imwrite(gt_path, img_gt)
                        triplet_paths.append(pred_path)
                        triplet_paths.append(gt_path)

        pbar.update(1)

    if cfg.eval:
        eval_tau = float(getattr(cfg, "eval_tau", 0.9))
        iou = evaluter.evaluate_semantic_segmantation_miou(thresh=eval_tau)
        seg_acc = evaluter.evaluate_semantic_segmantation_accuracy(thresh=eval_tau)

        pd = fa = None
        if cfg.roc:
            pd, fa = evaluter.cal_roc()

        sweep_start = float(getattr(cfg, "sweep_start", 0.70))
        sweep_stop = float(getattr(cfg, "sweep_stop", 1.00))
        sweep_step = float(getattr(cfg, "sweep_step", 0.01))
        taus = torch.arange(sweep_start, sweep_stop + 1e-9, sweep_step).tolist()

        save_dir = getattr(cfg, "curves_dir", ".")
        prefix = os.path.splitext(os.path.basename(getattr(cfg, "model_path", "model.pt")))[0]

        sweep = evaluter.sweep_iou_acc(taus, save_dir=save_dir, prefix=prefix)

        print(
            f"[Fixed-tau] tau={eval_tau:.2f} -> IoU={float(iou):.6f}, Acc={float(seg_acc):.6f}"
            + ("" if pd is None else f", Pd={float(pd):.6f}, Fa={float(fa):.6e}")
        )
        print(
            f"[Sweep] best IoU={sweep['best_iou']:.6f} @ tau={sweep['best_iou_tau']:.3f} | "
            f"best Acc={sweep['best_acc']:.6f} @ tau={sweep['best_acc_tau']:.3f}"
        )
        print(f"[Saved] {sweep['iou_png']}, {sweep['acc_png']}")

    if getattr(cfg, "save", False) and triplet_paths:
        print(f"[NeRDD-Vis] saved {len(triplet_paths)} figures to {vis_dir}")

