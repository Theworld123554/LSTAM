"""Fixed-threshold detection metrics used for the archived FRED evaluation."""
from collections import defaultdict

import numpy as np


def _to_numpy(arr, dtype=None):
    if hasattr(arr, "detach"):
        out = arr.detach().cpu().numpy()
    else:
        out = np.asarray(arr)
    if dtype is not None:
        out = out.astype(dtype, copy=False)
    return out


class FastRoc:
    """Exact replacement for utils.eval.evalute ROC at one threshold, but avoids cv2 CC per event."""

    def __init__(self, cfg):
        self.pd_detT = float(getattr(cfg, "pd_detT", 1.0))
        self.correct_thresh = float(getattr(cfg, "correct_thresh", 0.5))
        res = getattr(cfg, "res", [346, 260])
        self.roc_w = int(res[0])
        self.roc_h = int(res[1])
        self.obj_num = 0
        self.correct_num = 0
        self.false_num = 0
        self.frame_num = 0

    @staticmethod
    def _incremental_components_false_num(xy_np, h, w):
        # Matches original behavior: after each in-bounds false event, add current #8-connected components.
        parent = {}
        rank = {}
        pix_count = defaultdict(int)
        comps = 0
        total = 0

        def find(a):
            pa = parent[a]
            while pa != parent[pa]:
                parent[pa] = parent[parent[pa]]
                pa = parent[pa]
            # path compress final
            while a != pa:
                na = parent[a]
                parent[a] = pa
                a = na
            return pa

        def union(a, b):
            nonlocal comps
            ra, rb = find(a), find(b)
            if ra == rb:
                return
            if rank[ra] < rank[rb]:
                ra, rb = rb, ra
            parent[rb] = ra
            if rank[ra] == rank[rb]:
                rank[ra] += 1
            comps -= 1

        # preserve event order, same as original loop over false_ev rows
        for x_raw, y_raw in xy_np:
            x = int(x_raw)
            y = int(y_raw)
            if x < 0 or x >= w or y < 0 or y >= h:
                continue
            key = y * w + x
            if key not in parent:
                parent[key] = key
                rank[key] = 0
                comps += 1
                # activate then union 8-neighbors already active
                for dy in (-1, 0, 1):
                    yy = y + dy
                    if yy < 0 or yy >= h:
                        continue
                    base = yy * w
                    for dx in (-1, 0, 1):
                        if dx == 0 and dy == 0:
                            continue
                        xx = x + dx
                        if xx < 0 or xx >= w:
                            continue
                        nk = base + xx
                        if nk in parent:
                            union(key, nk)
            # original caps pixel count at 255 but still counts components on duplicate events
            if pix_count[key] < 255:
                pix_count[key] += 1
            total += comps
        return total

    def update(self, ts, preds, idx, label, ev_locs, thresh):
        ts_np = _to_numpy(ts, np.float32)
        if ts_np.size == 0:
            return
        pred_np = _to_numpy(preds, np.float32)
        label_np = _to_numpy(label, np.uint8)
        idx_np = _to_numpy(idx, np.int64)
        ev_locs_np = _to_numpy(ev_locs, np.float32)
        xy_np_all = ev_locs_np[:, 1:3].astype(np.int32, copy=False)

        duration = float(ts_np.max() - ts_np.min())
        self.frame_num += int(duration / self.pd_detT)
        num_bins = int(duration / self.pd_detT + 1)

        for i in range(num_bins):
            mask = (ts_np > i * self.pd_detT) & (ts_np < (i + 1) * self.pd_detT)
            if not np.any(mask):
                continue
            idx_f = idx_np[mask]
            pred_f = pred_np[mask]
            label_f = label_np[mask]
            xy_f = xy_np_all[mask]
            pred_bin = (pred_f >= float(thresh)).astype(np.uint8)

            for idx_i in np.unique(idx_f):
                if int(idx_i) == 0:
                    continue
                self.obj_num += 1
                obj_mask = idx_f == idx_i
                label_i = label_f[obj_mask]
                if label_i.size == 0:
                    continue
                denom = float(label_i.sum())
                if denom <= 0:
                    continue
                num_correct_frame = int((pred_bin[obj_mask] == label_i).sum())
                if (num_correct_frame / denom) >= self.correct_thresh:
                    self.correct_num += 1

            false_ev = xy_f[(label_f == 0) & (pred_bin == 1)]
            self.false_num += self._incremental_components_false_num(false_ev, self.roc_h, self.roc_w)

    def result(self):
        pd = self.correct_num / max(1, self.obj_num)
        fa = self.false_num / max(1, self.frame_num * self.roc_w * self.roc_h)
        return pd, fa
