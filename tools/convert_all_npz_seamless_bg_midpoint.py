#!/usr/bin/env python3
"""
NeRDD -> offline npz converter (4s seamless clips) using *midpoint time-interval* bbox assignment.

Compared to `convert_all_npz_seamless_bg.py` (hybrid prev/next + hold/lookahead), this script:

- Groups bboxes by timestamp (multi-box aware).
- Assigns each event timestamp to a bbox-timestamp via *midpoints* between adjacent bbox timestamps:
    mid[i] = (t[i] + t[i+1]) / 2
    j(t) = searchsorted(mid, t, side="right")
  BUT only for t in [t_first, t_last]. Outside that range -> unlabeled -> background.

This is closer to "extrapolate 2D bbox along its corresponding Δt interval" (XYT 3D bbox),
while avoiding "infinite/long hold" beyond the annotated time range.

Note:
- We still keep the same clip-making (4s stride=4s) and per-clip event sampling.
- `--hold_dt/--lookahead_dt` are accepted for CLI compatibility but not used for labeling.
"""

import argparse
import csv
import json
import math
import os
import time
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


@dataclass(frozen=True)
class BBox:
    x1: float
    y1: float
    x2: float
    y2: float


@dataclass(frozen=True)
class Clip:
    t0: float
    t1: float
    is_blank: bool


def _human(nbytes: int) -> str:
    units = ["B", "K", "M", "G", "T"]
    v = float(nbytes)
    for u in units:
        if v < 1024.0:
            return f"{v:.2f}{u}"
        v /= 1024.0
    return f"{v:.2f}P"


def _fmt_time(s: float) -> str:
    return f"{float(s):.3f}".replace(".", "p")


def read_split_list(path: str) -> List[str]:
    seqs: List[str] = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            seqs.append(line)
    return seqs


def parse_bbox_file(path: str) -> Tuple[np.ndarray, List[List[BBox]]]:
    # Multi-box aware: keep all boxes per timestamp.
    boxes_by_time: Dict[float, List[BBox]] = {}
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or ":" not in line:
                continue
            t_str, rest = line.split(":", 1)
            try:
                t = float(t_str.strip())
            except Exception:
                continue
            parts = [p.strip() for p in rest.strip().split(",")]
            if len(parts) < 4:
                parts = rest.replace(",", " ").split()
            if len(parts) < 4:
                continue
            try:
                x1, y1, x2, y2 = float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3])
            except Exception:
                continue
            boxes_by_time.setdefault(t, []).append(BBox(x1=x1, y1=y1, x2=x2, y2=y2))

    if not boxes_by_time:
        return np.zeros((0,), dtype=np.float64), []
    items = sorted(boxes_by_time.items(), key=lambda x: x[0])
    times = np.array([t for t, _ in items], dtype=np.float64)
    boxes = [bs for _, bs in items]
    return times, boxes


def build_coverage_midpoint(times: np.ndarray) -> List[Tuple[float, float]]:
    """Coverage used to decide if a clip is blank: any bbox exists within [t_first, t_last]."""
    if times.size == 0:
        return []
    return [(float(times[0]), float(times[-1]))]


def build_seamless_clips(
    t_end: float,
    *,
    clip_s: float,
    stride_s: float,
    cov: Sequence[Tuple[float, float]],
) -> List[Clip]:
    t_end = float(max(0.0, t_end))
    clip_s = float(clip_s)
    stride_s = float(stride_s)
    if clip_s <= 0 or stride_s <= 0 or t_end < clip_s:
        return []

    n = int(math.floor((t_end - clip_s) / stride_s)) + 1
    clips: List[Clip] = []
    j = 0
    cov = list(cov)
    for i in range(n):
        t0 = float(i) * stride_s
        t1 = t0 + clip_s
        while j < len(cov) and cov[j][1] <= t0:
            j += 1
        is_blank = True
        if j < len(cov) and cov[j][0] < t1:
            is_blank = False
        clips.append(Clip(t0=t0, t1=t1, is_blank=is_blank))
    return clips


def sample_indices(n: int, k: int, mode: str, rng: np.random.Generator) -> np.ndarray:
    if n <= k:
        return np.arange(n, dtype=np.int64)
    mode = str(mode).lower()
    if mode == "random":
        return rng.choice(n, size=k, replace=False).astype(np.int64, copy=False)
    return np.linspace(0, n - 1, num=k, dtype=np.int64)


def map_xy_to_evuav(
    x: np.ndarray,
    y: np.ndarray,
    res_xy: Tuple[int, int],
    src_xy: Tuple[int, int],
) -> Tuple[np.ndarray, np.ndarray]:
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


def match_label_midpoint_index(t_s: np.ndarray, label_times: np.ndarray) -> np.ndarray:
    """
    Midpoint assignment within [t_first, t_last]:
      mid[i] = (t[i] + t[i+1]) / 2
      j(t) = searchsorted(mid, t, side="right")  in [0..M-1]
    Outside the annotated range -> -1 (unlabeled/background).
    """
    if label_times.size == 0 or t_s.size == 0:
        return np.full((t_s.shape[0],), -1, dtype=np.int64)

    times = label_times.astype(np.float64, copy=False)
    if times.size == 1:
        out = np.full((t_s.shape[0],), -1, dtype=np.int64)
        in_range = (t_s >= float(times[0])) & (t_s <= float(times[0]))
        out[in_range] = 0
        return out

    mids = (times[:-1] + times[1:]) * 0.5
    out = np.full((t_s.shape[0],), -1, dtype=np.int64)
    in_range = (t_s >= float(times[0])) & (t_s <= float(times[-1]))
    if not np.any(in_range):
        return out
    out[in_range] = np.searchsorted(mids, t_s[in_range], side="right").astype(np.int64, copy=False)
    return out


def build_event_seg_from_bbox(
    x: np.ndarray,
    y: np.ndarray,
    t_s: np.ndarray,
    label_times: np.ndarray,
    label_boxes: Sequence[Sequence[BBox]],
) -> Tuple[np.ndarray, np.ndarray]:
    n = int(t_s.shape[0])
    seg = np.zeros((n,), dtype=np.float16)
    idx = np.zeros((n,), dtype=np.float16)
    if label_times.size == 0 or n == 0:
        return seg, idx

    j = match_label_midpoint_index(t_s, label_times)
    sup = j >= 0
    if not np.any(sup):
        return seg, idx

    sup_idx = np.nonzero(sup)[0].astype(np.int64)
    jj = j[sup_idx].astype(np.int64, copy=False)
    order = np.argsort(jj, kind="mergesort")
    sup_idx = sup_idx[order]
    jj = jj[order]

    start = 0
    while start < int(jj.shape[0]):
        cur = int(jj[start])
        end = start + 1
        while end < int(jj.shape[0]) and int(jj[end]) == cur:
            end += 1

        inds = sup_idx[start:end]
        xs = x[inds].astype(np.float64, copy=False)
        ys = y[inds].astype(np.float64, copy=False)

        boxes_t = label_boxes[cur]
        inside_any = np.zeros((inds.shape[0],), dtype=bool)
        idx_assign = np.zeros((inds.shape[0],), dtype=np.float16)
        for bi, b in enumerate(boxes_t):
            inside = (
                (xs >= float(b.x1))
                & (xs <= float(b.x2))
                & (ys >= float(b.y1))
                & (ys <= float(b.y2))
            )
            new = inside & (~inside_any)
            if np.any(new):
                idx_assign[new] = np.float16(bi + 1)
            inside_any |= inside

        seg[inds] = inside_any.astype(np.float16)
        idx[inds] = idx_assign
        start = end

    return seg, idx


def convert_one_sequence(
    *,
    seq_rel: str,
    split: str,
    data_root: str,
    out_root: str,
    clip_s: float,
    stride_s: float,
    whole_t: int,
    res_xy: Tuple[int, int],
    src_xy: Tuple[int, int],
    max_events: int,
    sample_mode: str,
    blank_keep_ratio: float,
    blank_keep_min: int,
    blank_keep_max: int,
    seed: int,
    save_compressed: bool,
) -> Dict[str, object]:
    seq_dir = os.path.join(data_root, seq_rel)
    event_npz = os.path.join(seq_dir, "Event", "output_events.npz")
    label_path = os.path.join(seq_dir, "ev_rgb_coordinates.txt")
    if not os.path.exists(event_npz):
        raise FileNotFoundError(event_npz)

    label_times, label_boxes = (np.zeros((0,), dtype=np.float64), [])
    if os.path.exists(label_path):
        label_times, label_boxes = parse_bbox_file(label_path)

    data = np.load(event_npz)["data"].astype(np.int64, copy=False)  # (N,4): [x,y,p,t_us]
    if data.shape[0] == 0:
        return {
            "seq": seq_rel,
            "split": split,
            "clips_total": 0,
            "clips_kept": 0,
            "clips_blank_total": 0,
            "clips_blank_kept": 0,
            "events_written": 0,
            "bytes_written": 0,
        }

    t_us0 = int(data[0, 3])
    t_rel_us = (data[:, 3].astype(np.int64, copy=False) - t_us0).astype(np.int64, copy=False)
    t_end = float(t_rel_us.max()) * 1e-6

    cov = build_coverage_midpoint(label_times)
    clips_all = build_seamless_clips(t_end, clip_s=clip_s, stride_s=stride_s, cov=cov)
    if not clips_all:
        return {
            "seq": seq_rel,
            "split": split,
            "clips_total": 0,
            "clips_kept": 0,
            "clips_blank_total": 0,
            "clips_blank_kept": 0,
            "events_written": 0,
            "bytes_written": 0,
        }

    blank_idxs = [i for i, c in enumerate(clips_all) if c.is_blank]
    nonblank_idxs = [i for i, c in enumerate(clips_all) if not c.is_blank]

    keep_mask = np.ones((len(clips_all),), dtype=bool)
    blank_keep = len(blank_idxs)
    if split == "train" and len(blank_idxs) > 0:
        target = int(round(len(nonblank_idxs) * float(blank_keep_ratio)))
        target = max(int(blank_keep_min), target)
        target = min(int(blank_keep_max), target)
        blank_keep = min(len(blank_idxs), target)
        if blank_keep < len(blank_idxs):
            sel = np.linspace(0, len(blank_idxs) - 1, num=blank_keep, dtype=np.int64)
            keep_blank_set = {blank_idxs[int(i)] for i in sel.tolist()}
            for bi in blank_idxs:
                if bi not in keep_blank_set:
                    keep_mask[bi] = False

    out_split_dir = os.path.join(out_root, split)
    os.makedirs(out_split_dir, exist_ok=True)

    bytes_written = 0
    events_written = 0
    rng = np.random.default_rng(int(seed) ^ (hash(seq_rel) & 0xFFFFFFFF))

    for ci, c in enumerate(clips_all):
        if not bool(keep_mask[ci]):
            continue
        start_us = int(round(c.t0 * 1e6))
        end_us = int(round(c.t1 * 1e6))
        s = int(np.searchsorted(t_rel_us, start_us, side="left"))
        e = int(np.searchsorted(t_rel_us, end_us, side="right"))
        if e <= s:
            continue
        rows = data[s:e]
        n = int(rows.shape[0])
        if n <= 0:
            continue

        if n > int(max_events):
            keep = sample_indices(n, int(max_events), mode=sample_mode, rng=rng)
            rows = rows[keep]
            rows = rows[np.argsort(rows[:, 3], kind="mergesort")]

        x = rows[:, 0].astype(np.int64, copy=False)
        y = rows[:, 1].astype(np.int64, copy=False)
        p = rows[:, 2].astype(np.int64, copy=False)
        t_us = (rows[:, 3].astype(np.int64, copy=False) - t_us0).astype(np.int64, copy=False)

        x_m, y_m = map_xy_to_evuav(x, y, res_xy=res_xy, src_xy=src_xy)

        clip_us = float(clip_s) * 1e6
        t_rel = t_us.astype(np.float64) - float(start_us)
        t_norm = np.clip(t_rel / clip_us, 0.0, 1.0)
        t_bin = np.floor(t_norm * float(whole_t - 1)).astype(np.int32)
        t_bin = np.clip(t_bin, 0, whole_t - 1)

        seg, idx = build_event_seg_from_bbox(
            x=x,
            y=y,
            t_s=t_us.astype(np.float64) / 1e6,
            label_times=label_times,
            label_boxes=label_boxes,
        )

        ev_loc = np.stack([x_m, y_m, t_bin], axis=1).astype(np.int32)
        x_norm = (x_m.astype(np.float32) / float(res_xy[0])).astype(np.float16)
        y_norm = (y_m.astype(np.float32) / float(res_xy[1])).astype(np.float16)
        t_norm16 = t_norm.astype(np.float16)
        p01 = (p > 0).astype(np.float16)
        evs_norm = np.stack([x_norm, y_norm, t_norm16, p01, seg, idx], axis=1).astype(np.float16)

        seq_tag = seq_rel.replace("/", "_")
        kind = "blank" if c.is_blank else "clip"
        fname = f"{seq_tag}_{kind}_{_fmt_time(c.t0)}_{_fmt_time(c.t1)}.npz"
        out_path = os.path.join(out_split_dir, fname)

        if save_compressed:
            np.savez_compressed(out_path, ev_loc=ev_loc, evs_norm=evs_norm)
        else:
            np.savez(out_path, ev_loc=ev_loc, evs_norm=evs_norm)

        bytes_written += int(os.path.getsize(out_path))
        events_written += int(ev_loc.shape[0])

    return {
        "seq": seq_rel,
        "split": split,
        "clips_total": int(len(clips_all)),
        "clips_kept": int(int(keep_mask.sum())),
        "clips_blank_total": int(len(blank_idxs)),
        "clips_blank_kept": int(blank_keep),
        "events_written": int(events_written),
        "bytes_written": int(bytes_written),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default=os.path.join(REPO_ROOT, "NeRDD", "DATA"))
    ap.add_argument("--splits_root", default=os.path.join(REPO_ROOT, "NeRDD"))
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--clip_s", type=float, default=4.0)
    ap.add_argument("--stride_s", type=float, default=4.0)
    ap.add_argument("--whole_t", type=int, default=8000)
    ap.add_argument("--res_w", type=int, default=346)
    ap.add_argument("--res_h", type=int, default=260)
    ap.add_argument("--src_w", type=int, default=1280)
    ap.add_argument("--src_h", type=int, default=720)
    ap.add_argument("--max_events", type=int, default=700000)
    # kept for CLI compatibility; not used in midpoint mode
    ap.add_argument("--hold_dt", type=float, default=0.5)
    ap.add_argument("--lookahead_dt", type=float, default=0.05)
    ap.add_argument("--sample_mode", choices=["uniform", "random"], default="uniform")
    ap.add_argument("--blank_keep_ratio", type=float, default=0.5)
    ap.add_argument("--blank_keep_min", type=int, default=4)
    ap.add_argument("--blank_keep_max", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save_compressed", action="store_true")
    ap.add_argument("--only_split", choices=["all", "train", "val", "test"], default="all")
    ap.add_argument("--log_path", default=None)
    ap.add_argument("--json_path", default=None)
    args = ap.parse_args()

    os.makedirs(args.out_root, exist_ok=True)
    for split in ("train", "val", "test"):
        os.makedirs(os.path.join(args.out_root, split), exist_ok=True)

    log_path = args.log_path or os.path.join(args.out_root, "convert_summary.tsv")
    json_path = args.json_path or os.path.join(args.out_root, "convert_summary.json")

    splits = [
        ("train", read_split_list(os.path.join(args.splits_root, "train.txt"))),
        ("val", read_split_list(os.path.join(args.splits_root, "val.txt"))),
        ("test", read_split_list(os.path.join(args.splits_root, "test.txt"))),
    ]
    if args.only_split != "all":
        split_map = {
            "train": os.path.join(args.splits_root, "train.txt"),
            "val": os.path.join(args.splits_root, "val.txt"),
            "test": os.path.join(args.splits_root, "test.txt"),
        }
        splits = [(args.only_split, read_split_list(split_map[args.only_split]))]

    done_keys = set()
    if os.path.exists(log_path):
        with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("seq\t"):
                    continue
                parts = line.split("\t")
                if len(parts) >= 2 and parts[2] != "ERROR":
                    done_keys.add((parts[1], parts[0]))

    write_header = not os.path.exists(log_path)
    f_log = open(log_path, "a", newline="")
    writer = csv.writer(f_log, delimiter="\t")
    if write_header:
        writer.writerow(
            [
                "seq",
                "split",
                "clips_total",
                "clips_kept",
                "clips_blank_total",
                "clips_blank_kept",
                "events_written",
                "bytes_written",
                "size_human",
            ]
        )
        f_log.flush()

    started = time.time()
    done = 0
    total = sum(len(seqs) for _, seqs in splits)

    agg = {
        "params": vars(args),
        "splits": {},
        "total": {
            "seqs": 0,
            "clips_total": 0,
            "clips_kept": 0,
            "clips_blank_total": 0,
            "clips_blank_kept": 0,
            "events_written": 0,
            "bytes_written": 0,
        },
    }

    for split, seqs in splits:
        split_tot = {
            "seqs": 0,
            "clips_total": 0,
            "clips_kept": 0,
            "clips_blank_total": 0,
            "clips_blank_kept": 0,
            "events_written": 0,
            "bytes_written": 0,
        }
        for seq_rel in seqs:
            if (split, seq_rel) in done_keys:
                done += 1
                continue
            t0 = time.time()
            try:
                stats = convert_one_sequence(
                    seq_rel=seq_rel,
                    split=split,
                    data_root=args.data_root,
                    out_root=args.out_root,
                    clip_s=args.clip_s,
                    stride_s=args.stride_s,
                    whole_t=args.whole_t,
                    res_xy=(args.res_w, args.res_h),
                    src_xy=(args.src_w, args.src_h),
                    max_events=args.max_events,
                    sample_mode=args.sample_mode,
                    blank_keep_ratio=args.blank_keep_ratio,
                    blank_keep_min=args.blank_keep_min,
                    blank_keep_max=args.blank_keep_max,
                    seed=args.seed,
                    save_compressed=bool(args.save_compressed),
                )
                writer.writerow(
                    [
                        stats["seq"],
                        stats["split"],
                        stats["clips_total"],
                        stats["clips_kept"],
                        stats["clips_blank_total"],
                        stats["clips_blank_kept"],
                        stats["events_written"],
                        stats["bytes_written"],
                        _human(int(stats["bytes_written"])),
                    ]
                )
                f_log.flush()

                for k in split_tot:
                    if k == "seqs":
                        continue
                    split_tot[k] += int(stats[k])
                split_tot["seqs"] += 1
                for k in agg["total"]:
                    if k == "seqs":
                        continue
                    agg["total"][k] += int(stats[k])
                agg["total"]["seqs"] += 1

                done += 1
                dt = time.time() - t0
                eta = (total - done) * (time.time() - started) / max(1, done)
                print(
                    f"[{done}/{total}] {split} {seq_rel} "
                    f"clips={stats['clips_kept']}/{stats['clips_total']} "
                    f"blank={stats['clips_blank_kept']}/{stats['clips_blank_total']} "
                    f"size={_human(int(stats['bytes_written']))} "
                    f"dt={dt:.1f}s eta={eta/60.0:.1f}m"
                )
            except Exception as exc:
                writer.writerow([seq_rel, split, "ERROR", str(exc)])
                f_log.flush()
                done += 1
                print(f"[{done}/{total}] ERROR {split} {seq_rel}: {exc}")

        agg["splits"][split] = split_tot

    f_log.close()
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(agg, f, ensure_ascii=False, indent=2)

    print(f"[done] wrote {log_path}")
    print(f"[done] wrote {json_path}")


if __name__ == "__main__":
    main()
