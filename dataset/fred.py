"""FRED event-only clips use the NeRDD NPZ layout, with a mandatory ignore mask."""
from dataset.nerdd import NeRDD


class FRED(NeRDD):
    require_valid_mask = True

    def __init__(self, configs, mode="train"):
        if mode not in ("train", "val", "test"):
            raise ValueError(f"unknown FRED split: {mode}")
        super().__init__(configs, mode=mode)
        if not self.file_list:
            raise FileNotFoundError(f"No converted FRED clips in {self.root}")
