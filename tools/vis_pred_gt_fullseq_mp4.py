#!/usr/bin/env python3
import argparse
import math
import os
import re
import sys
import subprocess
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import yaml
import cv2

import spconv.pytorch as spconv

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from dataset.basedataset import voxelization, voxelization_idx  # noqa: E402
from model.lstam.unet import LSTAM  # noqa: E402


@dataclass(frozen=True)
class BBox:
    x1: float
    y1: float
    x2: float
    y2: float


def load_cfg_flat(yaml_path: str):
    with open(yaml_path, "r", encoding="utf-8") as f:
        y = yaml.safe_load(f)
    class Cfg:  # simple attribute bag
        pass
    cfg = Cfg()
    for section, kv in y.items():
        if not isinstance(kv, dict):
            continue
        for k, v in kv.items():
            setattr(cfg, k, v)
    return cfg


def load_labels_grouped(txt_path: str) -> Tuple[np.ndarray, Dict[float, List[BBox]]]:
    """
    Multi-box aware:
      - Each line is a bbox: t: x1,y1,x2,y2
      - Same timestamp can appear multiple times => multiple boxes in the same frame.
    Returns:
      - times_sorted: unique sorted timestamps
      - boxes_by_time: dict[t] -> list of boxes
    """
    boxes_by_time: Dict[float, List[BBox]] = {}
    num_re = re.compile(r"[-+]?(?:\d+\.\d+|\d+)")
    with open(txt_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or ":" not in line:
                continue
            t_str, rest = line.split(":", 1)
            try:
                t = float(t_str.strip())
            except ValueError:
                continue
            nums = num_re.findall(rest)
            if len(nums) < 4:
                continue
            x1, y1, x2, y2 = map(float, nums[:4])
            boxes_by_time.setdefault(t, []).append(BBox(x1=x1, y1=y1, x2=x2, y2=y2))
    times_sorted = np.array(sorted(boxes_by_time.keys()), dtype=np.float64)
    return times_sorted, boxes_by_time


def match_time_hybrid(
    t_frame: float,
    times: np.ndarray,
    hold_dt: float,
    lookahead_dt: float,
) -> Optional[float]:
    if times.size == 0:
        return None
    # binary search rightmost <= t_frame
    lo, hi = 0, int(times.size)
    while lo < hi:
        mid = (lo + hi) // 2
        if float(times[mid]) <= float(t_frame):
            lo = mid + 1
        else:
            hi = mid
    idx_right = lo
    prev_t = float(times[idx_right - 1]) if idx_right - 1 >= 0 else None
    next_t = float(times[idx_right]) if idx_right < int(times.size) else None

    if prev_t is not None:
        dt_prev = float(t_frame) - prev_t
        if 0.0 <= dt_prev <= float(hold_dt):
            return prev_t
    if next_t is not None:
        dt_next = next_t - float(t_frame)
        if 0.0 <= dt_next <= float(lookahead_dt):
            return next_t
    return None


def clamp_box(x1: int, y1: int, x2: int, y2: int, w: int, h: int) -> Tuple[int, int, int, int]:
    x1 = max(0, min(int(x1), w - 1))
    x2 = max(0, min(int(x2), w - 1))
    y1 = max(0, min(int(y1), h - 1))
    y2 = max(0, min(int(y2), h - 1))
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return x1, y1, x2, y2


def draw_rect_rgb(img: np.ndarray, x1: int, y1: int, x2: int, y2: int, color: Tuple[int, int, int], width: int = 2):
    h, w, _ = img.shape
    x1, y1, x2, y2 = clamp_box(x1, y1, x2, y2, w, h)
    r, g, b = color
    for k in range(width):
        xa1 = max(0, x1 - k)
        xa2 = min(w - 1, x2 + k)
        ya1 = max(0, y1 - k)
        ya2 = min(h - 1, y2 + k)
        img[ya1 : ya1 + 1, xa1 : xa2 + 1, 0] = r
        img[ya1 : ya1 + 1, xa1 : xa2 + 1, 1] = g
        img[ya1 : ya1 + 1, xa1 : xa2 + 1, 2] = b
        img[ya2 : ya2 + 1, xa1 : xa2 + 1, 0] = r
        img[ya2 : ya2 + 1, xa1 : xa2 + 1, 1] = g
        img[ya2 : ya2 + 1, xa1 : xa2 + 1, 2] = b
        img[ya1 : ya2 + 1, xa1 : xa1 + 1, 0] = r
        img[ya1 : ya2 + 1, xa1 : xa1 + 1, 1] = g
        img[ya1 : ya2 + 1, xa1 : xa1 + 1, 2] = b
        img[ya1 : ya2 + 1, xa2 : xa2 + 1, 0] = r
        img[ya1 : ya2 + 1, xa2 : xa2 + 1, 1] = g
        img[ya1 : ya2 + 1, xa2 : xa2 + 1, 2] = b


def render_event_count_log(
    x: np.ndarray,
    y: np.ndarray,
    w: int,
    h: int,
    gain: float,
) -> np.ndarray:
    flat = y.astype(np.int64) * int(w) + x.astype(np.int64)
    cnt = np.bincount(flat, minlength=int(w) * int(h)).reshape(int(h), int(w)).astype(np.float32, copy=False)
    frame = np.clip(np.log1p(cnt) * float(gain), 0, 255).astype(np.uint8)
    return frame


def map_xy_to_evuav(x: np.ndarray, y: np.ndarray, res_xy: Tuple[int, int], src_xy: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray]:
    dst_w, dst_h = int(res_xy[0]), int(res_xy[1])
    src_w, src_h = int(src_xy[0]), int(src_xy[1])
    scale = dst_w / float(src_w)
    new_h = src_h * scale
    pad_y = (dst_h - new_h) / 2.0
    x_m = np.floor(x.astype(np.float64) * scale).astype(np.int32)
    y_m = np.floor(y.astype(np.float64) * scale + pad_y).astype(np.int32)
    x_m = np.clip(x_m, 0, dst_w - 1)
    y_m = np.clip(y_m, 0, dst_h - 1)
    return x_m, y_m


def ceil_to(x: int, m: int) -> int:
    return int(((int(x) + int(m) - 1) // int(m)) * int(m))


def sample_uniform_indices(n: int, k: int) -> np.ndarray:
    if n <= k:
        return np.arange(n, dtype=np.int64)
    return np.linspace(0, n - 1, num=k, dtype=np.int64)


def fmt_token(x: float, nd: int = 3) -> str:
    return f"{float(x):.{nd}f}".replace(".", "p")


def run_inference_one_clip(
    net: torch.nn.Module,
    cfg,
    *,
    x_raw: np.ndarray,
    y_raw: np.ndarray,
    p01: np.ndarray,
    t_clip_s: np.ndarray,
    clip_s: float,
    max_events: int,
    device: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns sampled arrays (sorted by time):
      t_clip_s_samp, x_raw_samp, y_raw_samp, pred_prob_samp
    """
    n = int(t_clip_s.shape[0])
    keep = sample_uniform_indices(n, int(max_events))
    xk = x_raw[keep]
    yk = y_raw[keep]
    pk = p01[keep]
    tk = t_clip_s[keep].astype(np.float64, copy=False)
    order = np.argsort(tk, kind="mergesort")
    xk = xk[order]
    yk = yk[order]
    pk = pk[order]
    tk = tk[order]

    # Map to EV-UAV grid for the network.
    res_xy = tuple(getattr(cfg, "res", [346, 260]))
    src_xy = (1280, 720)
    x_m, y_m = map_xy_to_evuav(xk, yk, res_xy=res_xy, src_xy=src_xy)

    whole_t = int(getattr(cfg, "whole_t", 8000))
    t_norm = np.clip(tk / float(clip_s), 0.0, 1.0)
    t_bin = np.floor(t_norm * float(whole_t - 1)).astype(np.int32)
    t_bin = np.clip(t_bin, 0, whole_t - 1)

    locs = np.stack([np.zeros((x_m.shape[0],), dtype=np.int64), x_m.astype(np.int64), y_m.astype(np.int64), t_bin.astype(np.int64)], axis=1)
    locs_t = torch.from_numpy(locs).to(torch.int64).contiguous()
    voxel_locs, p2v_map, v2p_map = voxelization_idx(locs_t, 1, 4)

    x_norm = (x_m.astype(np.float32) / float(res_xy[0])).astype(np.float32)
    y_norm = (y_m.astype(np.float32) / float(res_xy[1])).astype(np.float32)
    t_norm32 = t_norm.astype(np.float32)
    feats = np.stack([x_norm, y_norm, t_norm32, pk.astype(np.float32)], axis=1).astype(np.float32)
    feats_t = torch.from_numpy(feats).contiguous().float()

    feats_vox = voxelization(feats_t.to(device, non_blocking=True), v2p_map.to(device, non_blocking=True), 4)

    spatial_shape = np.array(
        [
            ceil_to(int(res_xy[0]), 32),
            ceil_to(int(res_xy[1]), 32),
            ceil_to(int(whole_t), 32),
        ],
        dtype=np.int32,
    )
    voxel_ev = spconv.SparseConvTensor(feats_vox, voxel_locs.int().to(device), spatial_shape, 1)

    with torch.no_grad():
        preds, _ = net(voxel_ev)
        pred_p = preds[p2v_map.to(device)].squeeze()
        pred_np = pred_p.detach().float().cpu().numpy()

    return tk, xk, yk, pred_np


def pred_boxes_from_points(
    xs: np.ndarray,
    ys: np.ndarray,
    *,
    w: int,
    h: int,
    mask: np.ndarray,
    dilate_ksize: int,
    min_area: int,
    topk: int,
) -> List[Tuple[int, int, int, int]]:
    """
    Convert per-frame predicted foreground points into multiple boxes via connected components.
    Returns list of boxes (x1,y1,x2,y2), sorted by component area desc.
    """
    mask.fill(0)
    if xs.size == 0:
        return []
    xs_i = xs.astype(np.int32, copy=False)
    ys_i = ys.astype(np.int32, copy=False)
    # Clamp just in case
    xs_i = np.clip(xs_i, 0, int(w) - 1)
    ys_i = np.clip(ys_i, 0, int(h) - 1)
    mask[ys_i, xs_i] = 255

    if int(dilate_ksize) >= 3 and int(dilate_ksize) % 2 == 1:
        k = int(dilate_ksize)
        kernel = np.ones((k, k), np.uint8)
        cv2.dilate(mask, kernel, dst=mask, iterations=1)

    num, _labels, stats, _centroids = cv2.connectedComponentsWithStats(mask, connectivity=8, ltype=cv2.CV_32S)
    boxes: List[Tuple[int, int, int, int, int]] = []
    for i in range(1, int(num)):
        x, y, ww, hh, area = stats[i].tolist()
        if int(area) < int(min_area):
            continue
        x1 = int(x)
        y1 = int(y)
        x2 = int(x + ww - 1)
        y2 = int(y + hh - 1)
        boxes.append((int(area), x1, y1, x2, y2))
    boxes.sort(reverse=True, key=lambda t: t[0])
    out: List[Tuple[int, int, int, int]] = [(b[1], b[2], b[3], b[4]) for b in boxes[: int(topk)]]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(REPO_ROOT, "configs", "nerdd.yaml"))
    ap.add_argument("--model_path", default=None, help="override cfg.model_path")
    ap.add_argument("--data_root", default=os.path.join(REPO_ROOT, "NeRDD", "DATA"))
    ap.add_argument("--archive", required=True)
    ap.add_argument("--seq", required=True)
    ap.add_argument("--t0", type=float, default=0.0)
    ap.add_argument("--t1", type=float, required=True)
    ap.add_argument("--fps", type=float, default=25.0)
    ap.add_argument("--clip_s", type=float, default=4.0)
    ap.add_argument("--max_events", type=int, default=700000)
    ap.add_argument("--tau", type=float, default=0.9)
    ap.add_argument("--min_pos_events", type=int, default=80)
    ap.add_argument("--pred_topk", type=int, default=3)
    ap.add_argument("--pred_min_area", type=int, default=30)
    ap.add_argument("--pred_dilate_ksize", type=int, default=3)
    ap.add_argument("--hold_dt", type=float, default=0.5)
    ap.add_argument("--lookahead_dt", type=float, default=0.05)
    ap.add_argument("--gain", type=float, default=90.0)
    ap.add_argument("--bitrate", default="8M")
    ap.add_argument("--ffmpeg", default="ffmpeg")
    ap.add_argument("--out_dir", default=os.path.join(REPO_ROOT, "vis", "NeRDD_event_pred_bbox_mp4_fullseq"))
    args = ap.parse_args()

    cfg = load_cfg_flat(args.config)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    # Model
    net = LSTAM(cfg).eval().to(device)
    ckpt = args.model_path or getattr(cfg, "model_path", None)
    if not ckpt:
        raise SystemExit("missing cfg.model_path in config")
    ckpt_path = str(ckpt)
    if not os.path.isabs(ckpt_path):
        ckpt_path = os.path.join(REPO_ROOT, ckpt_path)
    if not os.path.isfile(ckpt_path):
        raise SystemExit(f"missing checkpoint: {ckpt_path}")
    net.load_state_dict(torch.load(ckpt_path, map_location=device))

    base = os.path.join(args.data_root, args.archive, str(args.seq))
    ev_path = os.path.join(base, "Event", "output_events.npz")
    txt_path = os.path.join(base, "ev_rgb_coordinates.txt")
    if not os.path.isfile(ev_path):
        raise SystemExit(f"missing events: {ev_path}")
    if not os.path.isfile(txt_path):
        raise SystemExit(f"missing labels: {txt_path}")

    label_times, boxes_by_time = load_labels_grouped(txt_path)

    data = np.load(ev_path)["data"]  # [x,y,p,t_us]
    x_all = data[:, 0].astype(np.int32, copy=False)
    y_all = data[:, 1].astype(np.int32, copy=False)
    p_all = (data[:, 2].astype(np.int8, copy=False) > 0).astype(np.uint8, copy=False)
    t_us_all = data[:, 3].astype(np.int64, copy=False)
    t_s_all = (t_us_all - t_us_all[0]).astype(np.float64) / 1e6

    w = int(x_all.max()) + 1
    h = int(y_all.max()) + 1
    if w <= 0 or h <= 0:
        raise SystemExit("invalid resolution")

    # Precompute frame index ranges over full event stream (for background rendering)
    dt = 1.0 / float(args.fps)
    n_frames = int(math.ceil((float(args.t1) - float(args.t0)) / dt))
    edges = (float(args.t0) + np.arange(n_frames + 1, dtype=np.float64) * dt)
    edges[-1] = float(args.t1)
    starts = np.searchsorted(t_s_all, edges[:-1], side="left").astype(np.int64)
    ends = np.searchsorted(t_s_all, edges[1:], side="left").astype(np.int64)

    os.makedirs(args.out_dir, exist_ok=True)
    out_name = (
        f"{args.archive}_{args.seq}_t{fmt_token(args.t0,3)}_{fmt_token(args.t1,3)}_"
        f"fps{fmt_token(args.fps,1)}_tau{fmt_token(args.tau,2)}_clip{fmt_token(args.clip_s,1)}.mp4"
    )
    out_path = os.path.join(args.out_dir, out_name)

    ffmpeg = str(args.ffmpeg)
    cmd = [
        ffmpeg,
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s:v",
        f"{w}x{h}",
        "-r",
        f"{args.fps}",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libopenh264",
        "-b:v",
        str(args.bitrate),
        "-maxrate",
        str(args.bitrate),
        "-bufsize",
        "2M",
        "-pix_fmt",
        "yuv420p",
        out_path,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    # Clip loop state
    clip_idx = -1
    clip_pred = None  # (tk, xk, yk, pk)
    clip_t0 = 0.0
    clip_t1 = 0.0
    # Pred CC mask reused across frames
    pred_mask = np.zeros((h, w), dtype=np.uint8)

    for fi in range(n_frames):
        ft0 = float(edges[fi])
        ft1 = float(edges[fi + 1])
        t_mid = (ft0 + ft1) / 2.0

        # Background from full events in this frame
        i0 = int(starts[fi])
        i1 = int(ends[fi])
        if i1 > i0:
            gray = render_event_count_log(x_all[i0:i1], y_all[i0:i1], w=w, h=h, gain=float(args.gain))
        else:
            gray = np.zeros((h, w), dtype=np.uint8)
        img = np.stack([gray, gray, gray], axis=2)

        # Determine which 4s clip we're in, run inference once per clip
        cur_clip = int(math.floor((t_mid - float(args.t0)) / float(args.clip_s)))
        if cur_clip != clip_idx:
            clip_idx = cur_clip
            clip_t0 = float(args.t0) + float(cur_clip) * float(args.clip_s)
            clip_t1 = clip_t0 + float(args.clip_s)
            # Extract full events for this clip
            s = int(np.searchsorted(t_s_all, clip_t0, side="left"))
            e = int(np.searchsorted(t_s_all, clip_t1, side="right"))
            if e > s:
                x_clip = x_all[s:e]
                y_clip = y_all[s:e]
                p_clip = p_all[s:e]
                t_clip = t_s_all[s:e] - clip_t0
                clip_pred = run_inference_one_clip(
                    net,
                    cfg,
                    x_raw=x_clip,
                    y_raw=y_clip,
                    p01=p_clip,
                    t_clip_s=t_clip,
                    clip_s=float(args.clip_s),
                    max_events=int(args.max_events),
                    device=device,
                )
            else:
                clip_pred = None

        # GT bbox (yellow)
        t_match = match_time_hybrid(
            t_mid,
            label_times,
            hold_dt=float(args.hold_dt),
            lookahead_dt=float(args.lookahead_dt),
        )
        if t_match is not None:
            for b in boxes_by_time.get(float(t_match), []):
                draw_rect_rgb(img, int(b.x1), int(b.y1), int(b.x2), int(b.y2), color=(255, 255, 0), width=2)

        # Pred bbox(es) (green) from sampled points in this clip + within this frame window
        if clip_pred is not None:
            tk, xk, yk, pk = clip_pred
            # Frame window in clip-local time
            a = ft0 - clip_t0
            b = ft1 - clip_t0
            j0 = int(np.searchsorted(tk, a, side="left"))
            j1 = int(np.searchsorted(tk, b, side="left"))
            if j1 > j0:
                sel = pk[j0:j1] >= float(args.tau)
                if int(sel.sum()) >= int(args.min_pos_events):
                    xs = xk[j0:j1][sel]
                    ys = yk[j0:j1][sel]
                    for (x1, y1, x2, y2) in pred_boxes_from_points(
                        xs,
                        ys,
                        w=w,
                        h=h,
                        mask=pred_mask,
                        dilate_ksize=int(args.pred_dilate_ksize),
                        min_area=int(args.pred_min_area),
                        topk=int(args.pred_topk),
                    ):
                        draw_rect_rgb(img, x1, y1, x2, y2, color=(0, 255, 0), width=2)

        assert proc.stdin is not None
        proc.stdin.write(img.astype(np.uint8, copy=False).tobytes(order="C"))

    assert proc.stdin is not None
    proc.stdin.close()
    ret = proc.wait()
    if ret != 0:
        raise SystemExit(f"ffmpeg failed with code {ret}")

    print(out_path)


if __name__ == "__main__":
    main()
