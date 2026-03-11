from typing import Tuple

import cv2
import numpy as np


def _norm_log_percentile(u: np.ndarray, q: float = 99.5, gamma: float = 0.6) -> np.ndarray:
    uf = np.log1p(u.astype(np.float32))
    if uf.size == 0:
        return np.zeros_like(uf, dtype=np.uint8)
    nz = uf[uf > 0]
    if nz.size == 0:
        return np.zeros_like(uf, dtype=np.uint8)
    vmax = float(np.percentile(nz, q))
    if not np.isfinite(vmax) or vmax <= 1e-6:
        return np.zeros_like(uf, dtype=np.uint8)
    v = np.clip(uf / vmax, 0.0, 1.0)
    if gamma > 0:
        v = v ** float(gamma)
    return (v * 255.0).astype(np.uint8)


def render_event_frame(
    ev_loc: np.ndarray,
    p01: np.ndarray,
    *,
    res: Tuple[int, int] = (346, 260),
    mode: str = "rb",
    q: float = 99.5,
    gamma: float = 0.6,
    blur_ksize: int = 3,
    bg_level: int = 20,
) -> np.ndarray:
    w, h = int(res[0]), int(res[1])
    x = ev_loc[:, 0].astype(np.int32, copy=False)
    y = ev_loc[:, 1].astype(np.int32, copy=False)
    p = p01.astype(np.uint8, copy=False)

    img_pos = np.zeros((h, w), dtype=np.uint32)
    img_neg = np.zeros((h, w), dtype=np.uint32)
    pos = p > 0
    np.add.at(img_pos, (y[pos], x[pos]), 1)
    np.add.at(img_neg, (y[~pos], x[~pos]), 1)

    mode = str(mode).lower()
    if mode in {"gray", "gray_black", "bw_black"}:
        # Black background + white events.
        tot = img_pos + img_neg
        g = _norm_log_percentile(tot, q=q, gamma=gamma)
        out = np.stack([g, g, g], axis=2)
    elif mode in {"gray_white", "bw_white", "mono_white"}:
        # White background + black events (paper-friendly).
        tot = img_pos + img_neg
        g = _norm_log_percentile(tot, q=q, gamma=gamma)
        gw = (255 - g).astype(np.uint8)
        out = np.stack([gw, gw, gw], axis=2)
    elif mode == "signed":
        rp = _norm_log_percentile(img_pos, q=q, gamma=gamma).astype(np.int16)
        bn = _norm_log_percentile(img_neg, q=q, gamma=gamma).astype(np.int16)
        base = np.full((h, w, 3), 110, dtype=np.int16)
        base[:, :, 2] = np.clip(base[:, :, 2] + rp, 0, 255)
        base[:, :, 0] = np.clip(base[:, :, 0] + bn, 0, 255)
        out = base.astype(np.uint8)
    else:
        r = _norm_log_percentile(img_pos, q=q, gamma=gamma)
        b = _norm_log_percentile(img_neg, q=q, gamma=gamma)
        bg = int(np.clip(bg_level, 0, 255))
        if bg >= 250:
            # White background mode: carve colors from white so red/blue stay visible.
            # BGR channels:
            #   red events suppress B/G, blue events suppress R/G.
            out_b = 255 - r.astype(np.int16)
            out_r = 255 - b.astype(np.int16)
            out_g = 255 - np.maximum(r, b).astype(np.int16)
            out = np.stack(
                [
                    np.clip(out_b, 0, 255),
                    np.clip(out_g, 0, 255),
                    np.clip(out_r, 0, 255),
                ],
                axis=2,
            ).astype(np.uint8)
        else:
            base = np.full((h, w, 3), bg, dtype=np.int16)
            base[:, :, 0] = np.clip(base[:, :, 0] + b.astype(np.int16), 0, 255)
            base[:, :, 2] = np.clip(base[:, :, 2] + r.astype(np.int16), 0, 255)
            out = base.astype(np.uint8)

    if int(blur_ksize) >= 3 and int(blur_ksize) % 2 == 1:
        out = cv2.GaussianBlur(out, (int(blur_ksize), int(blur_ksize)), 0)
    return out


def bbox_from_supervised_pos_events(ev_loc: np.ndarray, seg: np.ndarray, valid_mask: np.ndarray, min_pos_events: int = 50):
    sup = valid_mask.astype(bool)
    pos = sup & (seg > 0.5)
    if int(pos.sum()) < int(min_pos_events):
        return None
    xs = ev_loc[pos, 0].astype(np.int32, copy=False)
    ys = ev_loc[pos, 1].astype(np.int32, copy=False)
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def bboxes_from_supervised_pos_events(
    ev_loc: np.ndarray,
    seg: np.ndarray,
    valid_mask: np.ndarray,
    *,
    res: Tuple[int, int] = (346, 260),
    min_pos_events: int = 50,
    dilate_ksize: int = 3,
    min_area: int = 30,
    topk: int = 3,
):
    """
    Multi-box bbox extraction for visualization:
      - Build a binary mask from supervised positive events (seg>0.5).
      - Optionally dilate to connect sparse points.
      - Run connected components and return top-K boxes by component area.
    Returns: List[(x1,y1,x2,y2)] sorted by area desc.
    """
    w, h = int(res[0]), int(res[1])
    sup = valid_mask.astype(bool, copy=False)
    pos = sup & (seg > 0.5)
    if int(pos.sum()) < int(min_pos_events):
        return []

    xs = ev_loc[pos, 0].astype(np.int32, copy=False)
    ys = ev_loc[pos, 1].astype(np.int32, copy=False)
    xs = np.clip(xs, 0, w - 1)
    ys = np.clip(ys, 0, h - 1)

    mask = np.zeros((h, w), dtype=np.uint8)
    mask[ys, xs] = 255

    k = int(dilate_ksize)
    if k >= 3 and k % 2 == 1:
        kernel = np.ones((k, k), np.uint8)
        mask = cv2.dilate(mask, kernel, iterations=1)

    num, _labels, stats, _centroids = cv2.connectedComponentsWithStats(mask, connectivity=8, ltype=cv2.CV_32S)
    boxes = []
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
    return [(b[1], b[2], b[3], b[4]) for b in boxes[: int(topk)]]
