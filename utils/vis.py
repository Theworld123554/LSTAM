import os
import re
import zlib
from typing import List, Optional, Sequence

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
import cv2
import matplotlib
from mpl_toolkits.mplot3d import proj3d
from matplotlib.patches import Patch, Rectangle

matplotlib.use('Agg')


def _to_numpy(array):
    """Convert common tensor-like inputs to ``numpy.ndarray``."""

    if hasattr(array, "detach"):
        array = array.detach()
    if hasattr(array, "cpu"):
        array = array.cpu()
    if hasattr(array, "numpy"):
        return array.numpy()
    return np.asarray(array)


def _setup_triplet_axis(ax, title: str,
                        res: Optional[Sequence[float]] = None,
                        whole_t: Optional[float] = None) -> None:
    if title:
        ax.set_title(title)
    ax.grid(False)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    ax.set_axis_off()
    # Remove pane colors and axis lines to keep only the voxel visualization.
    pane_color = (1.0, 1.0, 1.0, 0.0)
    for axis in (getattr(ax, "w_xaxis", None), getattr(ax, "w_yaxis", None), getattr(ax, "w_zaxis", None)):
        if axis is None:
            continue
        try:
            axis.set_pane_color(pane_color)
            axis.line.set_color(pane_color)
        except AttributeError:
            # Fallback for older Matplotlib versions without pane setters.
            pane = getattr(axis, "pane", None)
            if pane is not None:
                try:
                    pane.set_facecolor(pane_color)
                    pane.set_edgecolor(pane_color)
                except AttributeError:
                    pass
    if res and len(res) >= 2:
        ax.set_xlim([0, res[0]])
        ax.set_ylim([0, res[1]])
    if whole_t is not None:
        ax.set_zlim([0, whole_t])
    ax.view_init(elev=20, azim=-60)



def _draw_wire_box_3d(ax, *,
                      res: Optional[Sequence[float]] = None,
                      whole_t: Optional[float] = None,
                      color: str = "#2f67d6",
                      lw: float = 1.35,
                      alpha: float = 0.95) -> None:
    """Draw a lightweight 3D wireframe box around the current axis bounds."""

    x0, x1 = ax.get_xlim3d()
    y0, y1 = ax.get_ylim3d()
    z0, z1 = ax.get_zlim3d()

    if res and len(res) >= 2:
        x0, x1 = 0.0, float(res[0])
        y0, y1 = 0.0, float(res[1])
    if whole_t is not None:
        z0, z1 = 0.0, float(whole_t)

    corners = np.array([
        [x0, y0, z0], [x1, y0, z0], [x0, y1, z0], [x1, y1, z0],
        [x0, y0, z1], [x1, y0, z1], [x0, y1, z1], [x1, y1, z1],
    ], dtype=np.float32)
    edges = [
        (0, 1), (0, 2), (1, 3), (2, 3),
        (4, 5), (4, 6), (5, 7), (6, 7),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]
    for i, j in edges:
        ax.plot3D(
            [corners[i, 0], corners[j, 0]],
            [corners[i, 1], corners[j, 1]],
            [corners[i, 2], corners[j, 2]],
            color=color,
            linewidth=lw,
            alpha=alpha,
            zorder=999,
        )


def _scatter_context(ax, coords_np: np.ndarray, *, seed: int, max_points: int = 25000,
                     alpha: float = 0.06, s: float = 1.0, color: str = "#BFBFBF", depthshade: bool = False) -> None:
    """Draw a faint subsample of points as spatial context."""

    if coords_np.size == 0:
        return

    n = int(coords_np.shape[0])
    if n <= 0:
        return

    if n > max_points:
        rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
        idx = rng.choice(n, size=int(max_points), replace=False)
        pts = coords_np[idx]
    else:
        pts = coords_np

    ax.scatter3D(
        pts[:, 0],
        pts[:, 1],
        pts[:, 2],
        marker=".",
        s=s,
        c=color,
        linewidths=0,
        alpha=alpha,
        depthshade=depthshade,
    )





def _overlay_error_markers_2d(
    fig,
    ax3d,
    coords_np: np.ndarray,
    *,
    tp_mask: np.ndarray,
    fp_mask: np.ndarray,
    fn_mask: np.ndarray,
    eps: float = 1e-6,
) -> None:
    """Overlay only *occluded* TP/FP/FN as 2D screen-space markers.

    Keeps most error points rendered in 3D (harmonious), while making the
    subset hidden behind dense background points visible.
    """

    # Ensure transforms/projection are up-to-date (Agg needs an explicit draw).
    try:
        fig.canvas.draw()
    except Exception:
        pass

    pos = ax3d.get_position()
    if pos.width <= 0 or pos.height <= 0:
        return

    P = ax3d.get_proj()

    # Global transparent overlay axes in figure coordinates.
    ax2 = fig.add_axes([0.0, 0.0, 1.0, 1.0], frameon=False)
    ax2.set_xlim(0.0, 1.0)
    ax2.set_ylim(0.0, 1.0)
    ax2.set_axis_off()
    ax2.patch.set_alpha(0.0)

    fig_w_px, fig_h_px = fig.canvas.get_width_height()
    grid_w = max(64, int(pos.width * fig_w_px))
    grid_h = max(64, int(pos.height * fig_h_px))

    def _proj_to_fig(mask: np.ndarray):
        if not np.any(mask):
            return None
        xs = coords_np[mask, 0]
        ys = coords_np[mask, 1]
        zs = coords_np[mask, 2]
        x2, y2, z2 = proj3d.proj_transform(xs, ys, zs, P)
        xy_disp = ax3d.transData.transform(np.column_stack([x2, y2]))
        xy_fig = fig.transFigure.inverted().transform(xy_disp)
        xf = xy_fig[:, 0]
        yf = xy_fig[:, 1]
        valid = (xf >= pos.x0) & (xf <= (pos.x0 + pos.width)) & (yf >= pos.y0) & (yf <= (pos.y0 + pos.height))
        if not np.any(valid):
            return None
        xf = xf[valid]
        yf = yf[valid]
        u = (xf - pos.x0) / pos.width
        v = (yf - pos.y0) / pos.height
        zz = np.asarray(z2)[valid]
        return xf, yf, u, v, zz

    # Depth buffer: per (u,v) bin keep min depth (closest). In mplot3d, smaller z is closer.
    bg = _proj_to_fig(np.ones((coords_np.shape[0],), dtype=bool))
    if bg is None:
        return
    _xf, _yf, u_bg, v_bg, z_bg = bg
    ix = np.clip((u_bg * grid_w).astype(np.int32), 0, grid_w - 1)
    iy = np.clip((v_bg * grid_h).astype(np.int32), 0, grid_h - 1)
    lin = (iy.astype(np.int64) * grid_w + ix.astype(np.int64))
    depth = np.full((grid_w * grid_h,), np.inf, dtype=np.float32)
    np.minimum.at(depth, lin, z_bg.astype(np.float32, copy=False))

    def _draw_occluded(mask: np.ndarray, color: str, label: str, *, marker: str, fill: bool, z: int) -> None:
        pr = _proj_to_fig(mask)
        if pr is None:
            return
        xf, yf, u, v, zdepth = pr
        ix = np.clip((u * grid_w).astype(np.int32), 0, grid_w - 1)
        iy = np.clip((v * grid_h).astype(np.int32), 0, grid_h - 1)
        lin = (iy.astype(np.int64) * grid_w + ix.astype(np.int64))
        occluded = zdepth > (depth[lin] + float(eps))
        if not np.any(occluded):
            return
        xx = xf[occluded]
        yy = yf[occluded]

        # Make classes distinguishable when they overlap in screen space:
        #   - TP: hollow green circle
        #   - FP: red square
        #   - FN: blue triangle
        if fill:
            ax2.scatter(xx, yy, s=18, c='black', alpha=0.15, linewidths=0, marker=marker, zorder=z - 1)
            ax2.scatter(xx, yy, s=8, c=color, alpha=0.65, linewidths=0, marker=marker, label=label, zorder=z)
        else:
            ax2.scatter(xx, yy, s=18, facecolors='none', edgecolors='black', alpha=0.14,
                       linewidths=1.4, marker=marker, zorder=z - 1)
            ax2.scatter(xx, yy, s=18, facecolors='none', edgecolors=color, alpha=0.75,
                       linewidths=1.1, marker=marker, label=label, zorder=z)


    _draw_occluded(tp_mask, '#2ca02c', 'TP (occluded)', marker='o', fill=False, z=1001)
    _draw_occluded(fp_mask, '#d62728', 'FP (occluded)', marker='s', fill=True, z=1002)
    _draw_occluded(fn_mask, '#1f77b4', 'FN (occluded)', marker='^', fill=True, z=1003)



def _project_xyz_to_fig_xy(fig, ax3d, pts_xyz: np.ndarray) -> np.ndarray:
    """Project 3D points to figure fraction coordinates (N,2)."""

    try:
        fig.canvas.draw()
    except Exception:
        pass

    proj = ax3d.get_proj()
    xs, ys, _ = proj3d.proj_transform(pts_xyz[:, 0], pts_xyz[:, 1], pts_xyz[:, 2], proj)
    disp = ax3d.transData.transform(np.c_[xs, ys])
    fig_xy = fig.transFigure.inverted().transform(disp)
    return fig_xy


def _draw_roi_rect_2d(fig, ax3d, *, roi_xy: Sequence[float], color: str, lw: float) -> None:
    """Draw an axis-aligned 2D rectangle around the projected ROI corners."""

    if roi_xy is None or len(roi_xy) < 4:
        return

    x0, y0, x1, y1 = map(float, roi_xy[:4])
    z0, z1 = ax3d.get_zlim()
    z = 0.5 * (float(z0) + float(z1))

    corners = np.asarray(
        [
            [x0, y0, z],
            [x1, y0, z],
            [x1, y1, z],
            [x0, y1, z],
        ],
        dtype=np.float64,
    )
    fig_xy = _project_xyz_to_fig_xy(fig, ax3d, corners)
    if not np.isfinite(fig_xy).all():
        return

    xmin, ymin = fig_xy.min(axis=0)
    xmax, ymax = fig_xy.max(axis=0)
    xmin = float(max(0.0, min(1.0, xmin)))
    xmax = float(max(0.0, min(1.0, xmax)))
    ymin = float(max(0.0, min(1.0, ymin)))
    ymax = float(max(0.0, min(1.0, ymax)))
    if xmax <= xmin or ymax <= ymin:
        return

    rect = Rectangle(
        (xmin, ymin),
        xmax - xmin,
        ymax - ymin,
        transform=fig.transFigure,
        fill=False,
        edgecolor=color,
        linewidth=lw,
        zorder=50,
    )
    fig.add_artist(rect)


def _add_roi_zoom_inset_3d(
    fig,
    ax3d,
    *,
    kind: str,
    coords_np: np.ndarray,
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    tp_mask: np.ndarray,
    fp_mask: np.ndarray,
    fn_mask: np.ndarray,
    roi_xy: Sequence[float],
    res: Optional[Sequence[float]],
    whole_t: Optional[float],
    bg_alpha: float,
    bg_s: float,
    fg_alpha: float,
    fg_s: float,
    color: str,
    lw: float,
) -> None:
    """Add a top-left zoomed inset for a ROI (in x/y space) and outline it."""

    if roi_xy is None or len(roi_xy) < 4:
        return

    x0, y0, x1, y1 = map(float, roi_xy[:4])
    if x1 <= x0 or y1 <= y0:
        return

    roi_mask = (
        (coords_np[:, 0] >= x0)
        & (coords_np[:, 0] <= x1)
        & (coords_np[:, 1] >= y0)
        & (coords_np[:, 1] <= y1)
    )
    if not np.any(roi_mask):
        return

    _draw_roi_rect_2d(fig, ax3d, roi_xy=roi_xy, color=color, lw=lw)

    ax_in = fig.add_axes([0.03, 0.70, 0.28, 0.28], projection='3d')
    try:
        ax_in.view_init(elev=float(getattr(ax3d, 'elev', 20.0)), azim=float(getattr(ax3d, 'azim', -60.0)))
    except Exception:
        pass

    pts = coords_np[roi_mask]

    inset_bg_alpha = min(float(bg_alpha) * 1.6, 0.85)
    inset_bg_s = float(bg_s)
    inset_fg_alpha = min(float(fg_alpha) * 1.05, 1.0)
    inset_fg_s = float(fg_s)

    if kind == 'pred':
        pm = pred_mask[roi_mask]
        if np.any(~pm):
            ax_in.scatter3D(pts[~pm, 0], pts[~pm, 1], pts[~pm, 2], marker='.', s=inset_bg_s, c='#A5A5A5', linewidths=0, alpha=inset_bg_alpha)
        if np.any(pm):
            ax_in.scatter3D(pts[pm, 0], pts[pm, 1], pts[pm, 2], marker='.', s=inset_fg_s, c='#FF4500', linewidths=0, alpha=inset_fg_alpha, depthshade=False)

    elif kind == 'gt':
        gm = gt_mask[roi_mask]
        if np.any(~gm):
            ax_in.scatter3D(pts[~gm, 0], pts[~gm, 1], pts[~gm, 2], marker='.', s=inset_bg_s, c='#A5A5A5', linewidths=0, alpha=inset_bg_alpha)
        if np.any(gm):
            ax_in.scatter3D(pts[gm, 0], pts[gm, 1], pts[gm, 2], marker='.', s=inset_fg_s, c='#1f77b4', linewidths=0, alpha=inset_fg_alpha, depthshade=False)

    elif kind == 'err':
        ax_in.scatter3D(pts[:, 0], pts[:, 1], pts[:, 2], marker='.', s=2.6, c='#A5A5A5', linewidths=0, alpha=inset_bg_alpha, depthshade=False)
        tm = tp_mask[roi_mask]
        fpm = fp_mask[roi_mask]
        fnm = fn_mask[roi_mask]
        if np.any(tm):
            ax_in.scatter3D(pts[tm, 0], pts[tm, 1], pts[tm, 2], marker='o', s=12, facecolors='none', edgecolors='#2ca02c', linewidths=1.2, alpha=0.80, depthshade=False)
        if np.any(fpm):
            ax_in.scatter3D(pts[fpm, 0], pts[fpm, 1], pts[fpm, 2], marker='o', s=12, c='#d62728', linewidths=0, alpha=0.70, depthshade=False)
        if np.any(fnm):
            ax_in.scatter3D(pts[fnm, 0], pts[fnm, 1], pts[fnm, 2], marker='o', s=12, c='#1f77b4', linewidths=0, alpha=0.70, depthshade=False)
    else:
        return

    _setup_triplet_axis(ax_in, '', res=None, whole_t=whole_t)
    ax_in.set_xlim([x0, x1])
    ax_in.set_ylim([y0, y1])
    if whole_t is not None:
        ax_in.set_zlim([0, whole_t])

    bbox = ax_in.get_position()
    rect = Rectangle((bbox.x0, bbox.y0), bbox.width, bbox.height, transform=fig.transFigure, fill=False, edgecolor=color, linewidth=lw, zorder=60)
    fig.add_artist(rect)

def _render_density_xy(coords_np: np.ndarray, *, res: Optional[Sequence[float]] = None,
                       gamma: float = 0.55) -> np.ndarray:
    """Render an XY density map (log-count) as uint8 grayscale."""

    if coords_np.size == 0:
        return np.zeros((1, 1), dtype=np.uint8)

    xy = coords_np[:, :2]
    x = np.rint(xy[:, 0]).astype(np.int64, copy=False)
    y = np.rint(xy[:, 1]).astype(np.int64, copy=False)

    if res and len(res) >= 2:
        w = int(res[0])
        h = int(res[1])
    else:
        w = int(np.max(x)) + 1
        h = int(np.max(y)) + 1

    w = max(1, w)
    h = max(1, h)

    x = np.clip(x, 0, w - 1)
    y = np.clip(y, 0, h - 1)

    flat = y * w + x
    cnt = np.bincount(flat, minlength=w * h).reshape(h, w).astype(np.float32, copy=False)

    img = np.log1p(cnt)
    vmax = float(img.max())
    if vmax > 0:
        img = img / vmax
    if gamma is not None and gamma > 0:
        img = np.power(img, float(gamma))

    return np.clip(img * 255.0, 0, 255).astype(np.uint8)


def _render_error_overlay_xy(
    coords_np: np.ndarray,
    *,
    tp_mask: np.ndarray,
    fp_mask: np.ndarray,
    fn_mask: np.ndarray,
    res: Optional[Sequence[float]] = None,
) -> np.ndarray:
    """Render FP/FN overlay on top of an XY density context image."""

    base = _render_density_xy(coords_np, res=res)
    h, w = base.shape

    def _count_mask(mask: np.ndarray) -> np.ndarray:
        if not np.any(mask):
            return np.zeros((h, w), dtype=np.float32)
        xy = coords_np[mask][:, :2]
        x = np.clip(np.rint(xy[:, 0]).astype(np.int64, copy=False), 0, w - 1)
        y = np.clip(np.rint(xy[:, 1]).astype(np.int64, copy=False), 0, h - 1)
        flat = y * w + x
        return np.bincount(flat, minlength=w * h).reshape(h, w).astype(np.float32, copy=False)

    fp_cnt = _count_mask(fp_mask)
    fn_cnt = _count_mask(fn_mask)

    def _norm(cnt: np.ndarray) -> np.ndarray:
        img = np.log1p(cnt)
        vmax = float(img.max())
        if vmax <= 0:
            return np.zeros_like(img)
        return img / vmax

    fp = _norm(fp_cnt)
    fn = _norm(fn_cnt)

    rgb = (base.astype(np.float32) / 255.0)
    rgb = np.stack([rgb, rgb, rgb], axis=2)

    a_fn = np.clip(fn * 0.85, 0.0, 0.85)
    a_fp = np.clip(fp * 0.65, 0.0, 0.65)

    # FN (red)
    rgb[..., 0] = rgb[..., 0] * (1.0 - a_fn) + 1.0 * a_fn
    rgb[..., 1] = rgb[..., 1] * (1.0 - a_fn)
    rgb[..., 2] = rgb[..., 2] * (1.0 - a_fn)

    # FP (yellow)
    rgb[..., 0] = rgb[..., 0] * (1.0 - a_fp) + 1.0 * a_fp
    rgb[..., 1] = rgb[..., 1] * (1.0 - a_fp) + 1.0 * a_fp
    rgb[..., 2] = rgb[..., 2] * (1.0 - a_fp)

    return np.clip(rgb * 255.0, 0, 255).astype(np.uint8)


def _setup_image_axis(ax, title: str) -> None:
    if title:
        ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_axis_off()



def _crop_white_border_inplace(path: str, *, white_thresh: int = 250, pad: int = 2) -> None:
    """Crop near-white borders from a saved PNG/JPG in-place."""

    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        return
    h, w = img.shape[:2]
    if h <= 2 or w <= 2:
        return

    mask = np.any(img < int(white_thresh), axis=2)
    if not bool(mask.any()):
        return

    ys, xs = np.where(mask)
    x0 = int(xs.min())
    x1 = int(xs.max())
    y0 = int(ys.min())
    y1 = int(ys.max())

    p = int(pad)
    x0 = max(0, x0 - p)
    y0 = max(0, y0 - p)
    x1 = min(w - 1, x1 + p)
    y1 = min(h - 1, y1 + p)

    if x1 <= x0 or y1 <= y0:
        return

    crop = img[y0 : y1 + 1, x0 : x1 + 1]
    cv2.imwrite(path, crop)



def _save_single_mask(coords_np: np.ndarray,
                      mask: np.ndarray,
                      title: str,
                      color: str,
                      save_path: str,
                      res: Optional[Sequence[float]],
                      whole_t: Optional[float]) -> None:
    fig = plt.figure(figsize=(6, 5))
    ax = fig.add_subplot(111, projection="3d")

    if np.any(mask):
        ax.scatter3D(coords_np[mask, 0], coords_np[mask, 1], coords_np[mask, 2],
                     marker='o', s=8, c=color, linewidths=0)
        suffix = f" (N={int(np.count_nonzero(mask))})"
    else:
        suffix = " (N=0)"
        ax.text2D(0.5, 0.5, "No points", transform=ax.transAxes, ha='center', va='center')

    _setup_triplet_axis(ax, title + suffix, res=res, whole_t=whole_t)
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1, wspace=0.02)
    plt.savefig(save_path, dpi=300, bbox_inches='tight', pad_inches=0.05)
    plt.close(fig)


def save_prediction_triplet(coords,
                            preds,
                            labels,
                            save_path: str,
                            thresh: float = 0.9,
                            res: Optional[Sequence[float]] = None,
                            whole_t: Optional[float] = None,
                            roi_xy: Optional[Sequence[float]] = None,
                            roi_color: str = "#005a26",
                            roi_lw: float = 2.6,
                            special_bg_low: Optional[Sequence[int]] = None) -> Optional[str]:
    """Render prediction / ground-truth / overlay scatter plots into a bundle.

    A directory named after ``save_path`` (without extension) will be created
    to store the triplet PNG. In addition, the three triplet panels are saved
    as individual PNGs under sibling folders:
      - ``<triplet_root>/pred/<sample>.png``
      - ``<triplet_root>/gt/<sample>.png``
      - ``<triplet_root>/err/<sample>.png``

    Args:
        coords: Tensor-like with shape ``[N, 3]`` storing ``(x, y, t)``.
        preds: Tensor-like with shape ``[N]`` representing confidence scores.
        labels: Tensor-like with shape ``[N]`` storing binary ground-truth.
        save_path: Destination base path (typically ending with ``.png``).
        thresh: Threshold for classifying predictions as foreground.
        res: Optional ``(width, height)`` pair to bound the X/Y axis.
        whole_t: Optional upper bound for the temporal axis.

    Returns:
        The triplet figure path if created, otherwise ``None`` when no points
        are available.
    """

    coords_np = _to_numpy(coords).reshape(-1, 3)
    if coords_np.size == 0:
        return None

    preds_np = _to_numpy(preds).reshape(-1)
    labels_np = _to_numpy(labels).reshape(-1)

    if not (preds_np.shape[0] == coords_np.shape[0] == labels_np.shape[0]):
        raise ValueError("coords, preds and labels must have identical lengths")

    pred_mask = preds_np >= thresh
    gt_mask = labels_np >= 0.5

    tp_mask = pred_mask & gt_mask
    fp_mask = pred_mask & (~gt_mask)
    fn_mask = (~pred_mask) & gt_mask

    tp = int(np.count_nonzero(tp_mask))
    fp = int(np.count_nonzero(fp_mask))
    fn = int(np.count_nonzero(fn_mask))
    denom = tp + fp + fn
    iou = tp / denom if denom > 0 else 0.0

    base_dir = os.path.splitext(save_path)[0]
    os.makedirs(base_dir, exist_ok=True)
    triplet_path = os.path.join(base_dir, "triplet.png")

    triplet_root = os.path.dirname(base_dir)
    sample_name = os.path.basename(base_dir)
    m = re.search(r"sample(\d+)", sample_name)
    sample_idx = int(m.group(1)) if m else None
    default_special_bg_low = {8, 22, 23}
    special_set = set(int(x) for x in (special_bg_low or default_special_bg_low))
    is_special = (sample_idx in special_set) if (sample_idx is not None) else False
    bg_alpha = 0.18 if is_special else 0.49
    bg_s = 3.2 if is_special else 3.9
    fg_alpha = 0.99 if is_special else 0.90
    fg_s = 9.0 if is_special else 5.0
    ctx_seed = zlib.crc32(sample_name.encode("utf-8"))
    pred_dir = os.path.join(triplet_root, "pred")
    gt_dir = os.path.join(triplet_root, "gt")
    err_dir = os.path.join(triplet_root, "err")
    os.makedirs(pred_dir, exist_ok=True)
    os.makedirs(gt_dir, exist_ok=True)
    os.makedirs(err_dir, exist_ok=True)

    pred_path = os.path.join(pred_dir, f"{sample_name}.png")
    gt_path = os.path.join(gt_dir, f"{sample_name}.png")
    err_pred_path = os.path.join(err_dir, f"{sample_name}__pred_fg.png")
    err_gt_path = os.path.join(err_dir, f"{sample_name}__gt_fg.png")

    def _save_panel(fig_path: str, kind: str) -> None:
        fig = plt.figure(figsize=(7, 6))
        ax = fig.add_subplot(111, projection="3d")
        if kind == "pred":
            if np.any(~pred_mask):
                ax.scatter3D(
                    coords_np[~pred_mask, 0],
                    coords_np[~pred_mask, 1],
                    coords_np[~pred_mask, 2],
                    marker=".",
                    s=bg_s,
                    c="#A5A5A5",
                    linewidths=0,
                    alpha=bg_alpha,
                )
            if np.any(pred_mask):
                ax.scatter3D(
                    coords_np[pred_mask, 0],
                    coords_np[pred_mask, 1],
                    coords_np[pred_mask, 2],
                    marker=".",
                    s=fg_s,
                    c="#FF4500",
                    linewidths=0,
                    alpha=fg_alpha,
                    depthshade=False,
                    label="Pred >= tau",
                )
            _setup_triplet_axis(ax, "", res=res, whole_t=whole_t)
            if roi_xy is not None:
                _add_roi_zoom_inset_3d(fig, ax, kind='pred', coords_np=coords_np, pred_mask=pred_mask, gt_mask=gt_mask, tp_mask=tp_mask, fp_mask=fp_mask, fn_mask=fn_mask, roi_xy=roi_xy, res=res, whole_t=whole_t, bg_alpha=bg_alpha, bg_s=bg_s, fg_alpha=fg_alpha, fg_s=fg_s, color=roi_color, lw=roi_lw)

        elif kind == "gt":
            if np.any(~gt_mask):
                ax.scatter3D(
                    coords_np[~gt_mask, 0],
                    coords_np[~gt_mask, 1],
                    coords_np[~gt_mask, 2],
                    marker=".",
                    s=bg_s,
                    c="#A5A5A5",
                    linewidths=0,
                    alpha=bg_alpha,
                )
            if np.any(gt_mask):
                ax.scatter3D(
                    coords_np[gt_mask, 0],
                    coords_np[gt_mask, 1],
                    coords_np[gt_mask, 2],
                    marker=".",
                    s=fg_s,
                    c="#1f77b4",
                    linewidths=0,
                    alpha=fg_alpha,
                    depthshade=False,
                    label="GT=1",
                )
            _setup_triplet_axis(ax, "", res=res, whole_t=whole_t)
            if roi_xy is not None:
                _add_roi_zoom_inset_3d(fig, ax, kind='gt', coords_np=coords_np, pred_mask=pred_mask, gt_mask=gt_mask, tp_mask=tp_mask, fp_mask=fp_mask, fn_mask=fn_mask, roi_xy=roi_xy, res=res, whole_t=whole_t, bg_alpha=bg_alpha, bg_s=bg_s, fg_alpha=fg_alpha, fg_s=fg_s, color=roi_color, lw=roi_lw)


        elif kind == "err_pred":
            # Error folder split view (1/2): prediction foreground only.
            if np.any(pred_mask):
                ax.scatter3D(
                    coords_np[pred_mask, 0],
                    coords_np[pred_mask, 1],
                    coords_np[pred_mask, 2],
                    marker=".",
                    s=fg_s,
                    c="#FF4500",
                    linewidths=0,
                    alpha=fg_alpha,
                    depthshade=False,
                    label="Pred >= tau",
                )
            _setup_triplet_axis(ax, "", res=res, whole_t=whole_t)
            _draw_wire_box_3d(ax, res=res, whole_t=whole_t, color="#1e3f86", lw=1.25, alpha=0.90)
            if roi_xy is not None:
                _add_roi_zoom_inset_3d(fig, ax, kind='pred', coords_np=coords_np, pred_mask=pred_mask, gt_mask=gt_mask, tp_mask=tp_mask, fp_mask=fp_mask, fn_mask=fn_mask, roi_xy=roi_xy, res=res, whole_t=whole_t, bg_alpha=bg_alpha, bg_s=bg_s, fg_alpha=fg_alpha, fg_s=fg_s, color=roi_color, lw=roi_lw)

        elif kind == "err_gt":
            # Error folder split view (2/2): ground-truth foreground only.
            if np.any(gt_mask):
                ax.scatter3D(
                    coords_np[gt_mask, 0],
                    coords_np[gt_mask, 1],
                    coords_np[gt_mask, 2],
                    marker=".",
                    s=fg_s,
                    c="#1f77b4",
                    linewidths=0,
                    alpha=fg_alpha,
                    depthshade=False,
                    label="GT=1",
                )
            _setup_triplet_axis(ax, "", res=res, whole_t=whole_t)
            _draw_wire_box_3d(ax, res=res, whole_t=whole_t, color="#1e3f86", lw=1.25, alpha=0.90)
            if roi_xy is not None:
                _add_roi_zoom_inset_3d(fig, ax, kind='gt', coords_np=coords_np, pred_mask=pred_mask, gt_mask=gt_mask, tp_mask=tp_mask, fp_mask=fp_mask, fn_mask=fn_mask, roi_xy=roi_xy, res=res, whole_t=whole_t, bg_alpha=bg_alpha, bg_s=bg_s, fg_alpha=fg_alpha, fg_s=fg_s, color=roi_color, lw=roi_lw)

        else:
            raise ValueError(f"Unknown panel kind: {kind}")

        fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
        plt.savefig(fig_path, dpi=300, bbox_inches="tight", pad_inches=0.0)
        try:
            _crop_white_border_inplace(fig_path)
        except Exception:
            pass
        plt.close(fig)

    # Save split panels
    _save_panel(pred_path, "pred")
    _save_panel(gt_path, "gt")
    _save_panel(err_pred_path, "err_pred")
    _save_panel(err_gt_path, "err_gt")

    # Save combined triplet (3 panels only; no extra TP/FP/FN/preds_heat outputs)
    fig = plt.figure(figsize=(18, 6.5))
    gs = fig.add_gridspec(1, 3, wspace=0.02)
    ax_pred = fig.add_subplot(gs[0, 0], projection="3d")
    if np.any(~pred_mask):
        ax_pred.scatter3D(coords_np[~pred_mask, 0], coords_np[~pred_mask, 1], coords_np[~pred_mask, 2],
                          marker='.', s=bg_s, c='#A5A5A5', linewidths=0, alpha=bg_alpha)
    if np.any(pred_mask):
        ax_pred.scatter3D(coords_np[pred_mask, 0], coords_np[pred_mask, 1], coords_np[pred_mask, 2],
                          marker='.', s=fg_s, c='#FF4500', linewidths=0, alpha=fg_alpha, depthshade=False, label='Pred >= tau')
    _setup_triplet_axis(ax_pred, "", res=res, whole_t=whole_t)
    if roi_xy is not None:
        _add_roi_zoom_inset_3d(fig, ax_pred, kind='pred', coords_np=coords_np, pred_mask=pred_mask, gt_mask=gt_mask, tp_mask=tp_mask, fp_mask=fp_mask, fn_mask=fn_mask, roi_xy=roi_xy, res=res, whole_t=whole_t, bg_alpha=bg_alpha, bg_s=bg_s, fg_alpha=fg_alpha, fg_s=fg_s, color=roi_color, lw=roi_lw)
    ax_gt = fig.add_subplot(gs[0, 1], projection="3d")
    if np.any(~gt_mask):
        ax_gt.scatter3D(coords_np[~gt_mask, 0], coords_np[~gt_mask, 1], coords_np[~gt_mask, 2],
                        marker='.', s=bg_s, c='#A5A5A5', linewidths=0, alpha=bg_alpha)
    if np.any(gt_mask):
        ax_gt.scatter3D(coords_np[gt_mask, 0], coords_np[gt_mask, 1], coords_np[gt_mask, 2],
                        marker='.', s=fg_s, c='#1f77b4', linewidths=0, alpha=fg_alpha, depthshade=False, label='GT=1')
    _setup_triplet_axis(ax_gt, "", res=res, whole_t=whole_t)
    if roi_xy is not None:
        _add_roi_zoom_inset_3d(fig, ax_gt, kind='gt', coords_np=coords_np, pred_mask=pred_mask, gt_mask=gt_mask, tp_mask=tp_mask, fp_mask=fp_mask, fn_mask=fn_mask, roi_xy=roi_xy, res=res, whole_t=whole_t, bg_alpha=bg_alpha, bg_s=bg_s, fg_alpha=fg_alpha, fg_s=fg_s, color=roi_color, lw=roi_lw)


    ax_mix = fig.add_subplot(gs[0, 2], projection="3d")
    ax_mix.scatter3D(
        coords_np[:, 0],
        coords_np[:, 1],
        coords_np[:, 2],
        marker='.',
        s=3.0,
        c='#A5A5A5',
        linewidths=0,
        alpha=bg_alpha,
        depthshade=False,
    )
    if np.any(tp_mask):
        ax_mix.scatter3D(coords_np[tp_mask, 0], coords_np[tp_mask, 1], coords_np[tp_mask, 2],
                         marker='o', s=10, facecolors='none', edgecolors='#2ca02c', linewidths=1.1, alpha=0.70, depthshade=False)
    if np.any(fp_mask):
        ax_mix.scatter3D(coords_np[fp_mask, 0], coords_np[fp_mask, 1], coords_np[fp_mask, 2],
                         marker='o', s=10, c='#d62728', linewidths=0, alpha=0.60, depthshade=False)
    if np.any(fn_mask):
        ax_mix.scatter3D(coords_np[fn_mask, 0], coords_np[fn_mask, 1], coords_np[fn_mask, 2],
                         marker='o', s=10, c='#1f77b4', linewidths=0, alpha=0.60, depthshade=False)
    _setup_triplet_axis(ax_mix, "", res=res, whole_t=whole_t)
    if roi_xy is not None:
        _add_roi_zoom_inset_3d(fig, ax_mix, kind='err', coords_np=coords_np, pred_mask=pred_mask, gt_mask=gt_mask, tp_mask=tp_mask, fp_mask=fp_mask, fn_mask=fn_mask, roi_xy=roi_xy, res=res, whole_t=whole_t, bg_alpha=bg_alpha, bg_s=bg_s, fg_alpha=fg_alpha, fg_s=fg_s, color=roi_color, lw=roi_lw)


    fig.subplots_adjust(left=0, right=1, bottom=0, top=1, wspace=0.02)
    _overlay_error_markers_2d(fig, ax_mix, coords_np, tp_mask=tp_mask, fp_mask=fp_mask, fn_mask=fn_mask)
    plt.savefig(triplet_path, dpi=300, bbox_inches='tight', pad_inches=0.0)
    try:
        _crop_white_border_inplace(triplet_path)
    except Exception:
        pass
    plt.close(fig)

    return triplet_path


def show_points_matplt(points, label=None, *, save_path: str = 'img.jpg'):
    """Visualize event point clouds with or without ground-truth labels.

    When ``label`` is provided, foreground events (label==1) are highlighted in
    red while background events remain gray, matching the previous
    visualization style. If ``label`` is ``None`` the raw point cloud is
    rendered entirely in blue.

    Args:
        points: ``[N, 3]`` array-like of ``(x, y, t)`` coordinates.
        label: Optional ``[N]`` array-like of binary labels.
        save_path: Destination path for the rendered figure.
    """

    points_np = _to_numpy(points).reshape(-1, 3)

    fig = plt.figure(figsize=(8, 6))
    ax = plt.axes(projection="3d")

    if label is not None:
        label_np = _to_numpy(label).reshape(-1)
        if label_np.shape[0] != points_np.shape[0]:
            raise ValueError("points and label must have identical lengths")

        events_selected = points_np[label_np == 1]
        events_no_selected = points_np[label_np == 0]

        if events_selected.size:
            ax.scatter3D(events_selected[:, 0], events_selected[:, 1], events_selected[:, 2],
                         '.', s=1, c='r', edgecolor='none')
        if events_no_selected.size:
            ax.scatter3D(events_no_selected[:, 0], events_no_selected[:, 1], events_no_selected[:, 2],
                         '.', s=2, c='#A5A5A5', edgecolor='none')
    else:
        ax.scatter3D(points_np[:, 0], points_np[:, 1], points_np[:, 2],
                     '.', s=1, c='#1f77b4', edgecolor='none')

    ax.set_xlim([0, 350])
    ax.set_ylim([0, 260])
    ax.grid(False)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    plt.axis('off')
    plt.savefig(save_path, dpi=600, bbox_inches='tight', pad_inches=0)
    # plt.show()
    # plt.close()


if __name__ == '__main__':
    npz_root = r'/root/autodl-tmp/EV-UAV/EV-UAV/scene6_dyn_train_03_like_evuav.npz'
    events = np.load(npz_root)
    evs_norm = events['evs_norm']
    evs_loc = events['ev_loc']
    points = evs_loc[:, 0:3]
    label = evs_norm[:, 4]
    show_points_matplt(points, label)
