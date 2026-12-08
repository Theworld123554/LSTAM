#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--expect-id2", action="store_true")
    ap.add_argument("--list-files", action="store_true", help="include per-clip details")
    args = ap.parse_args()

    files = sorted(p for split in ("train", "val", "test") for p in (args.root / split).glob("*.npz"))
    if not files:
        raise RuntimeError("no NPZ files")
    totals = {"files": 0, "events": 0, "valid": 0, "foreground": 0, "blank_files": 0}
    seen_ids = set()
    rows = []
    for path in files:
        with np.load(path, allow_pickle=False) as data:
            required = {"ev_loc", "evs_norm", "valid_mask", "sequence_id", "clip_start_us", "clip_end_us"}
            missing = sorted(required - set(data.files))
            if missing:
                raise RuntimeError(f"{path}: missing {missing}")
            loc = data["ev_loc"]
            ev = data["evs_norm"]
            valid = data["valid_mask"]
            assert loc.ndim == 2 and loc.shape[1] == 3 and loc.dtype == np.int32, (path, loc.shape, loc.dtype)
            assert ev.shape == (loc.shape[0], 6) and ev.dtype == np.float16, (path, ev.shape, ev.dtype)
            assert valid.shape == (loc.shape[0],) and valid.dtype == np.uint8, (path, valid.shape, valid.dtype)
            assert np.all((loc[:, 0] >= 0) & (loc[:, 0] < 346)), path
            assert np.all((loc[:, 1] >= 0) & (loc[:, 1] < 260)), path
            assert np.all((loc[:, 2] >= 0) & (loc[:, 2] < 8000)), path
            assert np.all(loc[1:, 2] >= loc[:-1, 2]), path
            assert set(np.unique(valid).tolist()) <= {0, 1}, path
            assert set(np.unique(ev[:, 3]).tolist()) <= {0.0, 1.0}, path
            assert set(np.unique(ev[:, 4]).tolist()) <= {0.0, 1.0}, path
            assert np.all(ev[ev[:, 4] == 0, 5] == 0), path
            assert np.all(ev[ev[:, 4] == 1, 5] > 0), path
            assert np.all(ev[valid == 0, 4] == 0), path
            ids = set(int(x) for x in np.unique(ev[:, 5]).tolist())
            seen_ids.update(ids)
            is_blank = "_blank_" in path.name
            if is_blank:
                assert int((ev[:, 4] > 0).sum()) == 0, path
                totals["blank_files"] += 1
            row = {
                "file": str(path.relative_to(args.root)),
                "events": int(loc.shape[0]),
                "valid": int(valid.sum()),
                "foreground": int((ev[:, 4] > 0).sum()),
                "ids": sorted(ids),
                "t_bin_minmax": [int(loc[:, 2].min()), int(loc[:, 2].max())],
            }
            if args.list_files:
                rows.append(row)
            totals["files"] += 1
            totals["events"] += int(loc.shape[0])
            totals["valid"] += int(valid.sum())
            totals["foreground"] += int((ev[:, 4] > 0).sum())
    if args.expect_id2 and 2 not in seen_ids:
        raise RuntimeError(f"expected object ID 2, observed {sorted(seen_ids)}")
    report = {"status": "ok", "totals": totals, "seen_ids": sorted(seen_ids)}
    if args.list_files:
        report["files"] = rows
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
