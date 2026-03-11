import json
import os

import cv2
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

matplotlib.use("Agg")


class evalute:
    def __init__(self, cfg):
        self.cfg = cfg
        self.roc_enabled = bool(getattr(cfg, "roc", False))
        self.pd_detT = float(getattr(cfg, "pd_detT", 1.0))
        self.correct_thresh = float(getattr(cfg, "correct_thresh", 0.5))
        res = getattr(cfg, "res", [346, 260])
        self.roc_w = int(res[0])
        self.roc_h = int(res[1])
        self.data = pd.DataFrame()
        self.reset()

    def reset(self):
        self.matches = {}
        self.whole_ev_num = 0
        self.obj_num = 0
        self.frame_num = 0
        self.correct_num = 0
        self.false_num = 0
        self.roc_records = []

    @staticmethod
    def _to_numpy(arr, dtype=None):
        if isinstance(arr, torch.Tensor):
            out = arr.detach().cpu().numpy()
        else:
            out = np.asarray(arr)
        if dtype is not None:
            out = out.astype(dtype, copy=False)
        return out

    def _build_roc_record(self, idx_frame, preds_frame_ori, label_frame, ev_locs_frame):
        idx_np = self._to_numpy(idx_frame, np.int64)
        pred_np = self._to_numpy(preds_frame_ori, np.float32)
        label_np = self._to_numpy(label_frame, np.uint8)
        xy_np = self._to_numpy(ev_locs_frame[:, :2], np.int32)
        return {"idx": idx_np, "pred": pred_np, "label": label_np, "xy": xy_np}

    def _roc_from_record(self, rec, thresh):
        idx_np = rec["idx"]
        pred_np = rec["pred"]
        label_np = rec["label"]
        xy_np = rec["xy"]

        if pred_np.size == 0:
            return 0, 0, 0

        pred_bin = (pred_np >= float(thresh)).astype(np.uint8)

        obj_num = 0
        correct_num = 0
        false_num = 0
        for idx_i in np.unique(idx_np):
            if int(idx_i) == 0:
                continue
            obj_num += 1
            obj_mask = idx_np == idx_i
            label_i = label_np[obj_mask]
            if label_i.size == 0:
                continue
            denom = float(label_i.sum())
            if denom <= 0:
                continue
            num_correct_frame = int((pred_bin[obj_mask] == label_i).sum())
            if (num_correct_frame / denom) >= self.correct_thresh:
                correct_num += 1

        false_mask = np.zeros((self.roc_h, self.roc_w), dtype=np.uint8)
        false_ev = xy_np[(label_np == 0) & (pred_bin == 1)]
        for ii in range(false_ev.shape[0]):
            x = int(false_ev[ii, 0])
            y = int(false_ev[ii, 1])
            if x < 0 or x >= self.roc_w or y < 0 or y >= self.roc_h:
                continue
            if false_mask[y, x] < 255:
                false_mask[y, x] += 1
            num_labels, _, _, _ = cv2.connectedComponentsWithStats(
                false_mask, connectivity=8, ltype=cv2.CV_32S
            )
            false_num += num_labels - 1

        return obj_num, correct_num, false_num

    def roc_update(self, ts, preds, idx, label, ev_locs, thresh=0.9):
        self.whole_ev_num += preds.shape[0]

        ts_np = self._to_numpy(ts, np.float32)
        if ts_np.size == 0:
            return
        duration = float(ts_np.max() - ts_np.min())
        self.frame_num += int(duration / self.pd_detT)

        num_bins = int(duration / self.pd_detT + 1)
        for i in range(num_bins):
            t_range = (ts > i * self.pd_detT) * (ts < (i + 1) * self.pd_detT)
            if int(t_range.sum().item()) == 0:
                continue

            idx_frame = idx[t_range]
            preds_frame = preds[t_range]
            label_frame = label[t_range]
            ev_locs_frame = ev_locs[:, 1:4][t_range]
            preds_frame_ori = preds_frame.clone()

            rec = self._build_roc_record(idx_frame, preds_frame_ori, label_frame, ev_locs_frame)
            self.roc_records.append(rec)

            obj_num_i, correct_num_i, false_num_i = self._roc_from_record(rec, thresh)
            self.obj_num += obj_num_i
            self.correct_num += correct_num_i
            self.false_num += false_num_i

    def cal_roc(self, thresh=None):
        if thresh is None:
            obj_num = self.obj_num
            correct_num = self.correct_num
            false_num = self.false_num
        else:
            obj_num = 0
            correct_num = 0
            false_num = 0
            for rec in self.roc_records:
                obj_i, cor_i, fal_i = self._roc_from_record(rec, thresh)
                obj_num += obj_i
                correct_num += cor_i
                false_num += fal_i

        pd = correct_num / max(1, obj_num)
        fa = false_num / max(1, self.frame_num * self.roc_w * self.roc_h)
        return pd, fa

    def evaluate_semantic_segmantation_miou(self, thresh=0.9):
        seg_gt_all = torch.cat([v["seg_gt"] for v in self.matches.values()], dim=0).cpu()
        seg_pred_all = torch.cat([v["seg_pred"] for v in self.matches.values()], dim=0).cpu()
        seg_pred_all = (seg_pred_all >= thresh).to(seg_gt_all.dtype)
        assert seg_gt_all.shape == seg_pred_all.shape

        iou_list = []
        for cls_idx in seg_gt_all.unique():
            if cls_idx == 1:
                intersection = ((seg_gt_all == cls_idx) & (seg_pred_all == cls_idx)).sum()
                union = ((seg_gt_all == cls_idx) | (seg_pred_all == cls_idx)).sum()
                iou_list.append(intersection.float() / union)
        return torch.tensor(iou_list).mean()

    def evaluate_semantic_segmantation_accuracy(self, thresh=0.9):
        seg_gt_all = torch.cat([v["seg_gt"] for v in self.matches.values()], dim=0).cuda()
        seg_pred_all = torch.cat([v["seg_pred"] for v in self.matches.values()], dim=0).cuda()
        seg_pred_all = (seg_pred_all >= thresh).to(seg_gt_all.dtype)
        assert seg_gt_all.shape == seg_pred_all.shape
        correct = (seg_gt_all[seg_gt_all == 1] == seg_pred_all[seg_gt_all == 1]).sum()
        whole = (seg_gt_all == 1).sum()
        return correct.float() / whole.float()

    def evaluate_seg_acc(self, thresh=0.9):
        return self.evaluate_semantic_segmantation_accuracy(thresh=thresh)

    def evaluate_pd(self, thresh=None):
        if not self.roc_enabled:
            return None
        pd, _ = self.cal_roc(thresh=thresh)
        return pd

    def evaluate_fa(self, thresh=None):
        if not self.roc_enabled:
            return None
        _, fa = self.cal_roc(thresh=thresh)
        return fa

    def _gather_probs_and_labels(self):
        """Concatenate probabilities and labels across all samples for threshold sweeps."""
        seg_gt_all = torch.cat([v["seg_gt"] for v in self.matches.values()], dim=0).cpu()
        seg_prob_all = torch.cat([v["seg_pred"] for v in self.matches.values()], dim=0).cpu()
        return seg_prob_all, seg_gt_all

    def _save_sweep_table(self, taus, iou_curve, acc_curve, pd_curve, fa_curve, save_dir, prefix):
        rows = []
        for i, tau in enumerate(taus):
            rows.append(
                {
                    "tau": float(tau),
                    "iou": float(iou_curve[i]),
                    "acc": float(acc_curve[i]),
                    "pd": None if pd_curve is None else float(pd_curve[i]),
                    "fa": None if fa_curve is None else float(fa_curve[i]),
                }
            )

        df = pd.DataFrame(rows)
        csv_path = os.path.join(save_dir, f"{prefix}_metrics_vs_tau.csv")
        json_path = os.path.join(save_dir, f"{prefix}_metrics_vs_tau.json")
        df.to_csv(csv_path, index=False, float_format="%.8f")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False, indent=2)
        return csv_path, json_path

    @torch.no_grad()
    def sweep_iou_acc(self, taus, save_dir=".", prefix="test"):
        """
        Sweep a list of thresholds and save the resulting curves.

        Returns:
        - iou_vs_tau: [(tau, iou), ...]
        - acc_vs_tau: [(tau, acc), ...]
        - pd_vs_fa:   [(pd, fa), ...] when cfg.roc=True
        """
        os.makedirs(save_dir, exist_ok=True)
        probs, gts = self._gather_probs_and_labels()

        iou_curve = []
        acc_curve = []
        pd_curve = []
        fa_curve = []
        has_roc_records = len(self.roc_records) > 0

        for tau in taus:
            pred_bin = (probs >= tau).to(gts.dtype)
            inter = ((gts == 1) & (pred_bin == 1)).sum().item()
            union = ((gts == 1) | (pred_bin == 1)).sum().item()
            iou_curve.append(float(inter / max(1, union)))
            if (gts == 1).sum().item() > 0:
                acc_curve.append(float((pred_bin[gts == 1] == 1).float().mean().item()))
            else:
                acc_curve.append(0.0)

            if has_roc_records:
                pd_t, fa_t = self.cal_roc(thresh=float(tau))
                pd_curve.append(float(pd_t))
                fa_curve.append(float(fa_t))

        plt.figure()
        plt.plot(taus, iou_curve)
        plt.xlabel("threshold tau")
        plt.ylabel("IoU")
        plt.grid(True)
        iou_png = os.path.join(save_dir, f"{prefix}_iou_vs_tau.png")
        plt.savefig(iou_png, dpi=200)
        plt.close()

        plt.figure()
        plt.plot(taus, acc_curve)
        plt.xlabel("threshold tau")
        plt.ylabel("Accuracy")
        plt.grid(True)
        acc_png = os.path.join(save_dir, f"{prefix}_acc_vs_tau.png")
        plt.savefig(acc_png, dpi=200)
        plt.close()

        pd_fa_png = None
        if has_roc_records:
            plt.figure()
            plt.plot(fa_curve, pd_curve)
            plt.xlabel("Fa")
            plt.ylabel("Pd")
            plt.grid(True)
            pd_fa_png = os.path.join(save_dir, f"{prefix}_pd_vs_fa.png")
            plt.savefig(pd_fa_png, dpi=200)
            plt.close()

        csv_path, json_path = self._save_sweep_table(
            taus=taus,
            iou_curve=iou_curve,
            acc_curve=acc_curve,
            pd_curve=pd_curve if has_roc_records else None,
            fa_curve=fa_curve if has_roc_records else None,
            save_dir=save_dir,
            prefix=prefix,
        )

        best_iou_idx = int(np.argmax(iou_curve)) if iou_curve else 0
        best_acc_idx = int(np.argmax(acc_curve)) if acc_curve else 0

        return {
            "iou_curve": [(float(taus[i]), float(iou_curve[i])) for i in range(len(taus))],
            "acc_curve": [(float(taus[i]), float(acc_curve[i])) for i in range(len(taus))],
            "pd_curve": ([(float(taus[i]), float(pd_curve[i])) for i in range(len(taus))] if has_roc_records else []),
            "fa_curve": ([(float(taus[i]), float(fa_curve[i])) for i in range(len(taus))] if has_roc_records else []),
            "best_iou_tau": float(taus[best_iou_idx]),
            "best_iou": float(iou_curve[best_iou_idx]),
            "best_acc_tau": float(taus[best_acc_idx]),
            "best_acc": float(acc_curve[best_acc_idx]),
            "iou_png": iou_png,
            "acc_png": acc_png,
            "pd_fa_png": pd_fa_png,
            "csv_path": csv_path,
            "json_path": json_path,
        }
