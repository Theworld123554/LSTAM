import os

import numpy as np
import spconv.pytorch as spconv
import torch

from configs.configs import cfg
from dataset.basedataset import BaseDataLoader, voxelization, voxelization_idx


class NeRDD(BaseDataLoader):
    """
    NeRDD offline clip loader.

    Directory layout under cfg.root:
      - train/*.npz
      - val/*.npz
      - test/*.npz

    Each clip .npz contains:
      - ev_loc: (N,3) int32  (x, y, t_bin) on EV-UAV grid (res=[346,260], whole_t=8000)
      - evs_norm: (N,6) float16 [x_norm, y_norm, t_norm, p01, seg_label, idx]
      - valid_mask: (N,) uint8 1=supervised, 0=ignore
    """

    def __init__(self, configs, mode="train"):
        super().__init__(configs)
        self.mode = mode
        self.root = os.path.join(self.root, mode)
        self.file_list = sorted([f for f in os.listdir(self.root) if f.endswith(".npz")])

    def __getitem__(self, idx):
        path = os.path.join(self.root, self.file_list[idx])
        with np.load(path, allow_pickle=False) as events:
            ev_loc = events["ev_loc"]
            evs_norm_all = events["evs_norm"]
            if "valid_mask" in events:
                valid_mask = events["valid_mask"]
            elif getattr(self, "require_valid_mask", False):
                raise ValueError(f"{path}: missing required valid_mask")
            else:
                valid_mask = np.ones(ev_loc.shape[0], dtype=np.uint8)
        if valid_mask.shape != (ev_loc.shape[0],):
            raise ValueError(f"{path}: valid_mask and event lengths differ")
        evs_norm = evs_norm_all[:, :4]
        seg_label = evs_norm_all[:, 4]
        idx_label = evs_norm_all[:, 5]

        if self.mode == "train":
            num_events = ev_loc.shape[0]
            if num_events > cfg.max_events_num:
                downsample_idx = np.random.choice(num_events, cfg.max_events_num, replace=False)
                ev_loc = ev_loc[downsample_idx]
                evs_norm = evs_norm[downsample_idx]
                seg_label = seg_label[downsample_idx]
                idx_label = idx_label[downsample_idx]
                valid_mask = valid_mask[downsample_idx]
                print("downsample")

        out = {
            "ev_loc": ev_loc,
            "evs_norm": evs_norm,
            "seg_label": seg_label,
            "idx": idx_label,
            "valid_mask": valid_mask,
        }
        return out

    def __len__(self):
        return len(self.file_list)

    @staticmethod
    def custom_collate(batch):
        """
        Same as BaseDataLoader.custom_collate, but keeps per-point valid_mask.
        This avoids touching EV-UAV's existing collate.
        """
        batch_size = len(batch)
        loc_batches = []
        feature_batches = []
        seg_label_batches = []
        idx_label_batches = []
        valid_mask_batches = []

        for i, ev in enumerate(batch):
            ev_loc = ev["ev_loc"]
            loc = np.hstack((i * np.ones((ev_loc.shape[0], 1)), ev_loc))
            loc_batches.append(loc)

            feature = ev["evs_norm"][:, 0:4]
            feature_batches.append(feature)

            seg_label_batches.append(ev["seg_label"])
            idx_label_batches.append(ev["idx"])
            valid_mask_batches.append(ev.get("valid_mask", np.ones((ev_loc.shape[0],), dtype=np.uint8)))

        locs_batches = np.concatenate(loc_batches, axis=0)
        seg_label_batches = np.concatenate(seg_label_batches, axis=0)
        idx_label_batches = np.concatenate(idx_label_batches, axis=0)
        valid_mask_batches = np.concatenate(valid_mask_batches, axis=0)

        locs_batches = torch.from_numpy(locs_batches).to(torch.int64).contiguous()
        voxel_locs, p2v_map, v2p_map = voxelization_idx(locs_batches, batch_size, 4)

        feature_np = np.concatenate(feature_batches, axis=0)
        p01_np = feature_np[:, 3].astype(np.float32, copy=False)

        feature_batches = torch.from_numpy(feature_np).contiguous()
        feature_batches = feature_batches.float()
        voxel_feats = voxelization(feature_batches.cuda(), v2p_map.cuda(), 4)
        voxel_feats = voxel_feats.cuda()

        spatial_shape = np.array([11 * 32, 9 * 32, 256 * 32])
        voxel_ev = spconv.SparseConvTensor(
            voxel_feats, voxel_locs.int().cuda(), spatial_shape, batch_size
        )

        output = {}
        output["voxel_ev"] = voxel_ev
        output["seg_label"] = torch.from_numpy(seg_label_batches)
        output["p2v_map"] = p2v_map
        output["locs"] = locs_batches
        output["idx_label"] = idx_label_batches
        output["valid_mask"] = torch.from_numpy(valid_mask_batches)
        output["p01"] = torch.from_numpy(p01_np)
        return output
