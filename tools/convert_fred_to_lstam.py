#!/usr/bin/env python3
"""Convert FRED event recordings into the NPZ layout consumed by LSTAM's NeRDD loader.

Protocol (v1):
  * Preserve FRED's official test set.  A deterministic sequence-level validation
    subset is carved out of the official training set (no clip leakage).
  * Use every event-frame timestamp as the supervision clock.  Event timestamps
    are assigned to the nearest frame by adjacent-frame midpoints.
  * A frame with one or more boxes supervises inside-box events as foreground and
    outside-box events as background.  A frame with no box is confirmed
    background.  Events outside the event-frame time coverage are ignored through
    ``valid_mask=0``.
  * All FRED drone categories are collapsed to one foreground class; official
    object IDs are kept in ``evs_norm[:, 5]``.
  * Clips are half-open [start, end), so boundary events are never duplicated.
  * Train keeps every target-containing clip plus a deterministic subset of
    purely negative clips.  Validation and test keep all full clips.

The ECF-compressed HDF5 chunks are decoded directly with a small C ABI wrapper
around Prophesee's Apache-2.0 ECF decoder.  No HDF5 plugin installation or conda
environment modification is required.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import re
import shutil
import sys
import time
import traceback
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Mapping, MutableMapping, Optional, Sequence, Tuple

import h5py
import numpy as np


PROTOCOL_NAME = "fred_lstam_frame_aligned_v1"
FRAME_RE = re.compile(r"(?:_frame)?_(\d+)\.png$")
ECF_FILTER_ID = 0x8ECF
EVENT_DTYPE = np.dtype(
    {
        "names": ["x", "y", "p", "t"],
        "formats": ["<u2", "<u2", "<i2", "<i8"],
        "offsets": [0, 2, 4, 8],
        "itemsize": 16,
    }
)


@dataclass(frozen=True)
class Box:
    x1: float
    y1: float
    x2: float
    y2: float
    object_id: int
    class_name: str


@dataclass(frozen=True)
class Task:
    source_split: str
    sequence: int
    output_split: str
    zip_path: Path


class ECFDecoder:
    def __init__(self, library: Path):
        self.library_path = library.resolve()
        self.lib = ctypes.CDLL(str(self.library_path))
        self.lib.ecf_event_struct_size.argtypes = []
        self.lib.ecf_event_struct_size.restype = ctypes.c_uint64
        self.lib.ecf_num_events.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        self.lib.ecf_num_events.restype = ctypes.c_uint64
        self.lib.ecf_decode_chunk.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_size_t,
        ]
        self.lib.ecf_decode_chunk.restype = ctypes.c_int64
        struct_size = int(self.lib.ecf_event_struct_size())
        if struct_size != EVENT_DTYPE.itemsize:
            raise RuntimeError(
                f"ECF EventCD ABI mismatch: library={struct_size}, numpy={EVENT_DTYPE.itemsize}"
            )

    def decode(self, blob: bytes, expected: int) -> np.ndarray:
        if not blob:
            raise RuntimeError("empty ECF chunk")
        src = ctypes.create_string_buffer(blob, len(blob))
        encoded_count = int(self.lib.ecf_num_events(src, len(blob)))
        if encoded_count != int(expected):
            raise RuntimeError(
                f"ECF chunk header count mismatch: header={encoded_count}, expected={expected}"
            )
        out = np.empty((encoded_count,), dtype=EVENT_DTYPE)
        result = int(
            self.lib.ecf_decode_chunk(
                src,
                len(blob),
                ctypes.c_void_p(out.ctypes.data),
                out.shape[0],
            )
        )
        if result != encoded_count:
            raise RuntimeError(f"ECF decode failed: code={result}, expected={encoded_count}")
        return out


def canonical_json(obj: object) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_file(path: Path, block_size: int = 8 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            block = f.read(block_size)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def atomic_write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def atomic_save_npz(path: Path, compressed: bool, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with tmp.open("wb") as f:
        if compressed:
            np.savez_compressed(f, **arrays)
        else:
            np.savez(f, **arrays)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def sequence_sort_key(path: Path) -> Tuple[int, str]:
    try:
        return int(path.stem), path.name
    except ValueError:
        return sys.maxsize, path.name


def discover_sequences(data_root: Path) -> Tuple[List[int], List[int]]:
    train = [int(p.stem) for p in sorted((data_root / "train").glob("*.zip"), key=sequence_sort_key)]
    test = [int(p.stem) for p in sorted((data_root / "test").glob("*.zip"), key=sequence_sort_key)]
    if not train or not test:
        raise RuntimeError(f"missing FRED train/test ZIPs under {data_root}")
    if len(set(train)) != len(train) or len(set(test)) != len(test):
        raise RuntimeError("duplicate sequence IDs in a source split")
    return train, test


def build_split_manifest(
    data_root: Path, split_seed: int, val_fraction: float
) -> Dict[str, object]:
    official_train, official_test = discover_sequences(data_root)
    n_val = int(round(len(official_train) * float(val_fraction)))
    n_val = max(1, min(len(official_train) - 1, n_val))
    rng = np.random.default_rng(int(split_seed))
    perm = rng.permutation(np.asarray(official_train, dtype=np.int64)).tolist()
    val_set = set(int(x) for x in perm[:n_val])
    train = sorted(x for x in official_train if x not in val_set)
    val = sorted(val_set)
    test = sorted(official_test)
    return {
        "protocol": PROTOCOL_NAME,
        "policy": (
            "preserve official FRED test; deterministic sequence-level validation split "
            "from official train"
        ),
        "split_seed": int(split_seed),
        "val_fraction_of_official_train": float(val_fraction),
        "official_train_count": len(official_train),
        "official_test_count": len(official_test),
        "train": train,
        "val": val,
        "test": test,
    }


def build_tasks(data_root: Path, manifest: Mapping[str, object]) -> List[Task]:
    val_set = set(int(x) for x in manifest["val"])
    tasks: List[Task] = []
    for seq in manifest["train"]:
        seq_i = int(seq)
        tasks.append(Task("train", seq_i, "train", data_root / "train" / f"{seq_i}.zip"))
    for seq in manifest["val"]:
        seq_i = int(seq)
        tasks.append(Task("train", seq_i, "val", data_root / "train" / f"{seq_i}.zip"))
    for seq in manifest["test"]:
        seq_i = int(seq)
        tasks.append(Task("test", seq_i, "test", data_root / "test" / f"{seq_i}.zip"))
    assert not val_set.intersection(int(x) for x in manifest["train"])
    return sorted(tasks, key=lambda t: ({"train": 0, "val": 1, "test": 2}[t.output_split], t.sequence))


def protocol_dict(args: argparse.Namespace, decoder_sha256: str) -> Dict[str, object]:
    return {
        "protocol": PROTOCOL_NAME,
        "source": "FRED coordinates.txt and Event/events.hdf5",
        "binary_labels": True,
        "all_drone_categories_are_foreground": True,
        "object_id": "official FRED object id",
        "frame_assignment": "nearest event frame by adjacent-frame midpoint",
        "frame_without_box": "valid background",
        "event_outside_frame_coverage": "ignored with valid_mask=0",
        "clip_interval": "half-open [start,end), no boundary duplication",
        "clip_s": float(args.clip_s),
        "stride_s": float(args.stride_s),
        "whole_t": int(args.whole_t),
        "source_resolution": [int(args.src_w), int(args.src_h)],
        "output_resolution": [int(args.res_w), int(args.res_h)],
        "max_events": int(args.max_events),
        "sampling": str(args.sample_mode),
        "train_negative_clip_policy": {
            "keep_all_target_clips": True,
            "ratio_to_target_clips": float(args.negative_keep_ratio),
            "minimum_per_sequence": int(args.negative_keep_min),
            "maximum_per_sequence": int(args.negative_keep_max),
            "selection": "uniform over time",
        },
        "val_test_negative_clips": "keep all",
        "split_seed": int(args.split_seed),
        "val_fraction": float(args.val_fraction),
        "save_compressed": bool(args.save_compressed),
        "ecf_decoder_sha256": decoder_sha256,
    }


def prepare_output(
    args: argparse.Namespace, decoder_sha256: str
) -> Tuple[Dict[str, object], Dict[str, object], str]:
    out_root = args.out_root.resolve()
    meta_root = out_root / "_meta"
    meta_root.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        (out_root / split).mkdir(parents=True, exist_ok=True)
    (meta_root / "done").mkdir(parents=True, exist_ok=True)
    (meta_root / "progress").mkdir(parents=True, exist_ok=True)

    split_manifest = build_split_manifest(args.data_root.resolve(), args.split_seed, args.val_fraction)
    protocol = protocol_dict(args, decoder_sha256)
    protocol_hash = hashlib.sha256(canonical_json(protocol).encode("utf-8")).hexdigest()
    protocol["protocol_sha256"] = protocol_hash

    protocol_path = meta_root / "protocol.json"
    split_path = meta_root / "split_manifest.json"
    if protocol_path.exists():
        existing = json.loads(protocol_path.read_text(encoding="utf-8"))
        if existing.get("protocol_sha256") != protocol_hash:
            raise RuntimeError(
                f"output root already belongs to another protocol: {protocol_path}; "
                "choose a new output root"
            )
    else:
        atomic_write_json(protocol_path, protocol)

    if split_path.exists():
        existing_split = json.loads(split_path.read_text(encoding="utf-8"))
        if canonical_json(existing_split) != canonical_json(split_manifest):
            raise RuntimeError(
                f"existing split manifest differs: {split_path}; choose a new output root"
            )
    else:
        atomic_write_json(split_path, split_manifest)
    return protocol, split_manifest, protocol_hash


def locate_members(zf: zipfile.ZipFile, sequence: int) -> Tuple[zipfile.ZipInfo, zipfile.ZipInfo, List[int]]:
    coord: Optional[zipfile.ZipInfo] = None
    h5: Optional[zipfile.ZipInfo] = None
    frame_times: List[int] = []
    for info in zf.infolist():
        name = info.filename
        if name.endswith("/coordinates.txt"):
            coord = info
        elif name.endswith("/Event/events.hdf5"):
            h5 = info
        elif "/Event/Frames/" in name and name.lower().endswith(".png"):
            match = FRAME_RE.search(name)
            if match is None:
                raise RuntimeError(f"unrecognized frame filename in sequence {sequence}: {name}")
            frame_times.append(int(match.group(1)))
    if coord is None or h5 is None or not frame_times:
        raise RuntimeError(
            f"sequence {sequence} misses coordinates.txt, events.hdf5, or event frames"
        )
    frame_times.sort()
    frames = np.asarray(frame_times, dtype=np.int64)
    if frames.size < 2 or np.any(np.diff(frames) <= 0):
        raise RuntimeError(f"invalid frame timeline in sequence {sequence}")
    return coord, h5, frame_times


def parse_coordinates(raw: bytes) -> Tuple[Dict[int, List[Box]], Dict[str, object]]:
    text = raw.decode("utf-8-sig", errors="strict")
    boxes_by_time: Dict[int, List[Box]] = {}
    malformed: List[Tuple[int, str]] = []
    class_counts: Dict[str, int] = {}
    id_to_classes: Dict[int, set] = {}
    for line_no, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            t_text, rest = line.split(":", 1)
            fields = [x.strip() for x in rest.split(",")]
            if len(fields) < 6:
                raise ValueError(f"expected >=6 fields, got {len(fields)}")
            x1, y1, x2, y2 = (float(x) for x in fields[:4])
            object_id = int(float(fields[4]))
            class_name = ",".join(fields[5:]).strip()
            t_us = int(round(float(t_text.strip()) * 1_000_000.0))
            if not all(np.isfinite(v) for v in (x1, y1, x2, y2)):
                raise ValueError("non-finite box coordinate")
            if object_id <= 0:
                raise ValueError(f"non-positive object id {object_id}")
            if x2 < x1:
                x1, x2 = x2, x1
            if y2 < y1:
                y1, y2 = y2, y1
        except Exception as exc:
            malformed.append((line_no, f"{type(exc).__name__}: {exc}"))
            continue
        box = Box(x1, y1, x2, y2, object_id, class_name)
        boxes_by_time.setdefault(t_us, []).append(box)
        class_counts[class_name] = class_counts.get(class_name, 0) + 1
        id_to_classes.setdefault(object_id, set()).add(class_name)

    if malformed:
        sample = malformed[:5]
        raise RuntimeError(f"malformed coordinates rows ({len(malformed)}), first={sample}")
    for t_us in boxes_by_time:
        boxes_by_time[t_us].sort(key=lambda b: (b.object_id, b.x1, b.y1, b.x2, b.y2))
    meta = {
        "label_rows": int(sum(len(v) for v in boxes_by_time.values())),
        "label_timestamps": len(boxes_by_time),
        "class_counts": dict(sorted(class_counts.items())),
        "object_id_to_classes": {
            str(k): sorted(v) for k, v in sorted(id_to_classes.items())
        },
    }
    return boxes_by_time, meta


def frame_boundaries(frame_us: np.ndarray) -> np.ndarray:
    if frame_us.ndim != 1 or frame_us.size < 2:
        raise ValueError("at least two frame timestamps are required")
    delta = np.diff(frame_us)
    if np.any(delta <= 0):
        raise ValueError("frame timestamps must be strictly increasing")
    boundaries = np.empty((frame_us.size + 1,), dtype=np.int64)
    boundaries[1:-1] = (frame_us[:-1] + frame_us[1:]) // 2
    boundaries[0] = max(0, int(frame_us[0]) - int(delta[0]) // 2)
    boundaries[-1] = int(frame_us[-1]) + int(delta[-1]) // 2
    if np.any(np.diff(boundaries) <= 0):
        raise RuntimeError("non-increasing frame midpoint boundaries")
    return boundaries


def align_boxes_to_frames(
    frame_us: np.ndarray, boxes_by_time: Mapping[int, List[Box]]
) -> Tuple[List[List[Box]], Dict[str, object]]:
    index_by_time = {int(t): i for i, t in enumerate(frame_us.tolist())}
    boxes_by_frame: List[List[Box]] = [[] for _ in range(frame_us.size)]
    unmatched_before: List[int] = []
    unmatched_after: List[int] = []
    unmatched_inside: List[int] = []
    for t_us, boxes in boxes_by_time.items():
        idx = index_by_time.get(int(t_us))
        if idx is not None:
            boxes_by_frame[idx] = list(boxes)
        elif t_us < int(frame_us[0]):
            unmatched_before.append(int(t_us))
        elif t_us > int(frame_us[-1]):
            unmatched_after.append(int(t_us))
        else:
            unmatched_inside.append(int(t_us))
    if unmatched_inside:
        raise RuntimeError(
            "label timestamps inside the event-frame coverage do not exactly match a frame: "
            f"{unmatched_inside[:10]}"
        )
    meta = {
        "event_frames": int(frame_us.size),
        "boxed_event_frames": int(sum(bool(x) for x in boxes_by_frame)),
        "empty_event_frames": int(sum(not x for x in boxes_by_frame)),
        "unmatched_label_timestamps_before_frames": unmatched_before,
        "unmatched_label_timestamps_after_frames_count": len(unmatched_after),
        "unmatched_label_timestamps_after_frames_first_last": (
            [min(unmatched_after), max(unmatched_after)] if unmatched_after else []
        ),
    }
    return boxes_by_frame, meta


def hdf5_filters(dataset: h5py.Dataset) -> List[Dict[str, object]]:
    plist = dataset.id.get_create_plist()
    result: List[Dict[str, object]] = []
    for i in range(plist.get_nfilters()):
        filter_id, flags, values, name = plist.get_filter(i)
        if isinstance(name, bytes):
            name = name.decode("utf-8", errors="replace")
        result.append(
            {
                "id": int(filter_id),
                "flags": int(flags),
                "values": [int(x) for x in values],
                "name": str(name),
            }
        )
    return result


def decode_chunk(
    dataset: h5py.Dataset, offset: int, decoder: ECFDecoder
) -> Tuple[np.ndarray, int]:
    if dataset.chunks is None or len(dataset.chunks) != 1:
        raise RuntimeError(f"expected 1D chunked event dataset, got chunks={dataset.chunks}")
    expected = min(int(dataset.chunks[0]), int(dataset.shape[0]) - int(offset))
    filter_mask, blob = dataset.id.read_direct_chunk((int(offset),))
    # Bit i set means filter i was skipped.  FRED uses ECF as its only filter.
    if int(filter_mask) & 1:
        needed = expected * EVENT_DTYPE.itemsize
        if len(blob) < needed:
            raise RuntimeError(
                f"unfiltered chunk too short at offset {offset}: {len(blob)} < {needed}"
            )
        arr = np.frombuffer(blob, dtype=EVENT_DTYPE, count=expected).copy()
    else:
        arr = decoder.decode(blob, expected)
    return arr, int(filter_mask)


def iter_event_chunks(dataset: h5py.Dataset, decoder: ECFDecoder) -> Iterator[Tuple[int, np.ndarray, int]]:
    if dataset.ndim != 1:
        raise RuntimeError(f"event dataset must be 1D, got {dataset.shape}")
    if dataset.dtype.itemsize != EVENT_DTYPE.itemsize:
        raise RuntimeError(
            f"event itemsize mismatch: HDF5={dataset.dtype.itemsize}, expected={EVENT_DTYPE.itemsize}"
        )
    chunk_size = int(dataset.chunks[0])
    previous_t: Optional[int] = None
    for offset in range(0, int(dataset.shape[0]), chunk_size):
        arr, mask = decode_chunk(dataset, offset, decoder)
        if arr.size == 0:
            raise RuntimeError(f"empty decoded chunk at offset {offset}")
        ts = arr["t"]
        if np.any(ts[1:] < ts[:-1]):
            raise RuntimeError(f"non-monotonic timestamps inside chunk at offset {offset}")
        if previous_t is not None and int(ts[0]) < previous_t:
            raise RuntimeError(f"non-monotonic timestamps across chunks at offset {offset}")
        previous_t = int(ts[-1])
        if int(arr["x"].max()) >= 1280 or int(arr["y"].max()) >= 720:
            raise RuntimeError(f"event coordinate outside FRED resolution at offset {offset}")
        yield offset, arr, mask


def last_event_time(dataset: h5py.Dataset, decoder: ECFDecoder) -> int:
    if int(dataset.shape[0]) <= 0:
        return -1
    chunk_size = int(dataset.chunks[0])
    offset = ((int(dataset.shape[0]) - 1) // chunk_size) * chunk_size
    arr, _ = decode_chunk(dataset, offset, decoder)
    return int(arr["t"][-1])


def map_xy(
    x: np.ndarray,
    y: np.ndarray,
    dst_w: int,
    dst_h: int,
    src_w: int,
    src_h: int,
) -> Tuple[np.ndarray, np.ndarray]:
    scale = float(dst_w) / float(src_w)
    pad_y = (float(dst_h) - float(src_h) * scale) / 2.0
    x_m = np.floor(x.astype(np.float64) * scale).astype(np.int32)
    y_m = np.floor(y.astype(np.float64) * scale + pad_y).astype(np.int32)
    return np.clip(x_m, 0, dst_w - 1), np.clip(y_m, 0, dst_h - 1)


def sample_events(events: np.ndarray, maximum: int, mode: str, seed: int) -> np.ndarray:
    n = int(events.shape[0])
    if n <= int(maximum):
        return events
    if mode == "random":
        rng = np.random.default_rng(int(seed))
        indices = np.sort(rng.choice(n, size=int(maximum), replace=False).astype(np.int64))
    else:
        indices = np.linspace(0, n - 1, num=int(maximum), dtype=np.int64)
    return events[indices]


def label_events(
    events: np.ndarray,
    frame_us: np.ndarray,
    boundaries: np.ndarray,
    boxes_by_frame: Sequence[Sequence[Box]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, int]]:
    n = int(events.shape[0])
    seg = np.zeros((n,), dtype=np.float16)
    object_id = np.zeros((n,), dtype=np.float16)
    valid = np.zeros((n,), dtype=np.uint8)
    if n == 0:
        return seg, object_id, valid, {
            "ignored": 0,
            "foreground": 0,
            "background_empty_frame": 0,
            "background_box_frame": 0,
        }

    t = events["t"]
    supervised = (t >= int(boundaries[0])) & (t < int(boundaries[-1]))
    valid[supervised] = 1
    frame_idx = np.searchsorted(boundaries[1:-1], t, side="right").astype(np.int64)
    if np.any(supervised & ((frame_idx < 0) | (frame_idx >= frame_us.size))):
        raise RuntimeError("valid event mapped outside frame index range")

    empty_bg = 0
    box_bg = 0
    fg = 0
    supervised_indices = np.flatnonzero(supervised)
    if supervised_indices.size:
        # Events are timestamp-sorted, hence frame_values are already sorted.
        # Group boundaries avoid a Python iteration for every event.
        frame_values = frame_idx[supervised_indices]
        changes = np.flatnonzero(frame_values[1:] != frame_values[:-1]) + 1
        starts = np.concatenate((np.asarray([0], dtype=np.int64), changes))
        ends = np.concatenate((changes, np.asarray([frame_values.size], dtype=np.int64)))
        for start, end in zip(starts.tolist(), ends.tolist()):
            fi = int(frame_values[start])
            inds = supervised_indices[start:end]
            boxes = boxes_by_frame[fi]
            if not boxes:
                empty_bg += int(inds.size)
                continue
            xs = events["x"][inds].astype(np.float64, copy=False)
            ys = events["y"][inds].astype(np.float64, copy=False)
            inside_any = np.zeros((inds.size,), dtype=bool)
            id_assign = np.zeros((inds.size,), dtype=np.float16)
            for box in boxes:
                inside = (
                    (xs >= box.x1)
                    & (xs <= box.x2)
                    & (ys >= box.y1)
                    & (ys <= box.y2)
                )
                new = inside & ~inside_any
                if np.any(new):
                    id_assign[new] = np.float16(box.object_id)
                inside_any |= inside
            seg[inds] = inside_any.astype(np.float16)
            object_id[inds] = id_assign
            fg += int(inside_any.sum())
            box_bg += int(inds.size - int(inside_any.sum()))

    counts = {
        "ignored": int(n - int(supervised.sum())),
        "foreground": int(fg),
        "background_empty_frame": int(empty_bg),
        "background_box_frame": int(box_bg),
    }
    if sum(counts.values()) != n:
        raise RuntimeError(f"label accounting mismatch: {counts} != {n}")
    return seg, object_id, valid, counts


def target_clip_mask(
    n_clips: int,
    clip_us: int,
    boundaries: np.ndarray,
    boxes_by_frame: Sequence[Sequence[Box]],
) -> np.ndarray:
    target = np.zeros((n_clips,), dtype=bool)
    for frame_idx, boxes in enumerate(boxes_by_frame):
        if not boxes:
            continue
        left = max(0, int(boundaries[frame_idx]))
        right = max(left, int(boundaries[frame_idx + 1]))
        if right <= 0:
            continue
        first = max(0, left // clip_us)
        last = min(n_clips - 1, (right - 1) // clip_us)
        if last >= first:
            target[first : last + 1] = True
    return target


def choose_kept_clips(
    target: np.ndarray,
    split: str,
    ratio: float,
    minimum: int,
    maximum: int,
) -> Tuple[np.ndarray, Dict[str, int]]:
    keep = np.ones_like(target, dtype=bool)
    negative = np.flatnonzero(~target)
    target_indices = np.flatnonzero(target)
    negative_kept = int(negative.size)
    if split == "train" and negative.size:
        desired = int(round(int(target_indices.size) * float(ratio)))
        desired = max(int(minimum), desired)
        desired = min(int(maximum), desired, int(negative.size))
        keep[negative] = False
        if desired:
            pick = np.linspace(0, negative.size - 1, num=desired, dtype=np.int64)
            keep[negative[pick]] = True
        negative_kept = desired
    return keep, {
        "target_clips": int(target_indices.size),
        "negative_clips": int(negative.size),
        "negative_clips_kept": int(negative_kept),
        "clips_kept": int(keep.sum()),
    }


def clip_filename(sequence: int, clip_idx: int, clip_us: int, target: bool) -> str:
    start_s = (clip_idx * clip_us) / 1_000_000.0
    end_s = ((clip_idx + 1) * clip_us) / 1_000_000.0
    start = f"{start_s:.3f}".replace(".", "p")
    end = f"{end_s:.3f}".replace(".", "p")
    kind = "clip" if target else "blank"
    return f"FRED_{sequence:03d}_{kind}_{start}_{end}.npz"


def done_marker_valid(marker_path: Path, out_dir: Path, protocol_hash: str) -> bool:
    if not marker_path.exists():
        return False
    try:
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
        if marker.get("status") != "complete" or marker.get("protocol_sha256") != protocol_hash:
            return False
        for item in marker.get("files", []):
            path = out_dir / item["name"]
            if not path.is_file() or path.stat().st_size != int(item["bytes"]):
                return False
        return True
    except Exception:
        return False


def remove_partial_sequence_files(out_dir: Path, sequence: int) -> None:
    prefix = f"FRED_{sequence:03d}_"
    for path in out_dir.glob(prefix + "*.npz"):
        path.unlink()
    for path in out_dir.glob("." + prefix + "*.tmp.*"):
        path.unlink()


def make_npz_arrays(
    events: np.ndarray,
    clip_idx: int,
    clip_us: int,
    args: argparse.Namespace,
    frame_us: np.ndarray,
    boundaries: np.ndarray,
    boxes_by_frame: Sequence[Sequence[Box]],
    sequence: int,
) -> Tuple[Dict[str, np.ndarray], Dict[str, int]]:
    seed_material = f"{args.split_seed}|{sequence}|{clip_idx}|{args.sample_mode}".encode("ascii")
    sample_seed = int.from_bytes(hashlib.sha256(seed_material).digest()[:8], "little")
    events = sample_events(events, args.max_events, args.sample_mode, sample_seed)
    seg, ids, valid, label_counts = label_events(
        events, frame_us, boundaries, boxes_by_frame
    )

    x_m, y_m = map_xy(
        events["x"],
        events["y"],
        args.res_w,
        args.res_h,
        args.src_w,
        args.src_h,
    )
    start_us = int(clip_idx * clip_us)
    t_rel = events["t"].astype(np.float64) - float(start_us)
    t_norm = np.clip(t_rel / float(clip_us), 0.0, np.nextafter(1.0, 0.0))
    # Match the established NeRDD converter's temporal quantization exactly.
    t_bin = np.floor(t_norm * float(args.whole_t - 1)).astype(np.int32)
    t_bin = np.clip(t_bin, 0, int(args.whole_t) - 1)
    ev_loc = np.stack((x_m, y_m, t_bin), axis=1).astype(np.int32, copy=False)
    evs_norm = np.stack(
        (
            (x_m.astype(np.float32) / float(args.res_w)).astype(np.float16),
            (y_m.astype(np.float32) / float(args.res_h)).astype(np.float16),
            t_norm.astype(np.float16),
            (events["p"] > 0).astype(np.float16),
            seg,
            ids,
        ),
        axis=1,
    ).astype(np.float16, copy=False)
    arrays = {
        "ev_loc": ev_loc,
        "evs_norm": evs_norm,
        "valid_mask": valid,
        "sequence_id": np.asarray(sequence, dtype=np.int32),
        "clip_start_us": np.asarray(start_us, dtype=np.int64),
        "clip_end_us": np.asarray(start_us + clip_us, dtype=np.int64),
    }
    label_counts["events_after_sampling"] = int(events.shape[0])
    return arrays, label_counts


def extract_hdf5(zf: zipfile.ZipFile, info: zipfile.ZipInfo, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.tmp.{os.getpid()}")
    with zf.open(info, "r") as src, tmp.open("wb") as dst:
        shutil.copyfileobj(src, dst, length=16 << 20)
        dst.flush()
        os.fsync(dst.fileno())
    actual_size = int(tmp.stat().st_size)
    if actual_size != int(info.file_size):
        tmp.unlink(missing_ok=True)
        raise RuntimeError(
            f"extracted HDF5 size mismatch: {actual_size} != {info.file_size}"
        )
    os.replace(tmp, target)


def convert_task(
    task: Task,
    args: argparse.Namespace,
    decoder: ECFDecoder,
    protocol_hash: str,
) -> Dict[str, object]:
    started = time.time()
    out_dir = args.out_root / task.output_split
    marker_path = args.out_root / "_meta" / "done" / f"{task.output_split}_{task.sequence:03d}.json"
    if args.resume and done_marker_valid(marker_path, out_dir, protocol_hash):
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
        marker["skipped_existing"] = True
        return marker

    remove_partial_sequence_files(out_dir, task.sequence)
    temp_h5 = (
        args.temp_root
        / f"worker_{args.shard_index:02d}"
        / f"{task.source_split}_{task.sequence:03d}.events.hdf5"
    )
    temp_h5.parent.mkdir(parents=True, exist_ok=True)
    temp_h5.unlink(missing_ok=True)

    try:
        with zipfile.ZipFile(task.zip_path, "r") as zf:
            coord_info, h5_info, frame_times = locate_members(zf, task.sequence)
            frame_us = np.asarray(frame_times, dtype=np.int64)
            boxes_by_time, coord_meta = parse_coordinates(zf.read(coord_info))
            boxes_by_frame, alignment_meta = align_boxes_to_frames(frame_us, boxes_by_time)
            boundaries = frame_boundaries(frame_us)
            extract_hdf5(zf, h5_info, temp_h5)

        with h5py.File(temp_h5, "r") as h5:
            if "CD/events" not in h5:
                raise RuntimeError("CD/events dataset missing")
            dataset = h5["CD/events"]
            filters = hdf5_filters(dataset)
            filter_ids = [int(x["id"]) for x in filters]
            if filter_ids != [ECF_FILTER_ID]:
                raise RuntimeError(f"unexpected HDF5 filters: {filters}")
            source_events = int(dataset.shape[0])
            last_t = last_event_time(dataset, decoder)
            if source_events <= 0 or last_t < 0:
                raise RuntimeError("empty event recording")

            clip_us = int(round(float(args.clip_s) * 1_000_000.0))
            stride_us = int(round(float(args.stride_s) * 1_000_000.0))
            if stride_us != clip_us:
                raise RuntimeError("v1 streaming converter requires stride_s == clip_s")
            n_clips = int(last_t // clip_us)
            if n_clips <= 0:
                raise RuntimeError(f"recording shorter than one full clip: last_t={last_t}")
            target_mask = target_clip_mask(n_clips, clip_us, boundaries, boxes_by_frame)
            keep_mask, keep_meta = choose_kept_clips(
                target_mask,
                task.output_split,
                args.negative_keep_ratio,
                args.negative_keep_min,
                args.negative_keep_max,
            )
            if args.clip_index:
                selected = np.zeros_like(keep_mask)
                for clip_idx in args.clip_index:
                    if clip_idx < 0 or clip_idx >= n_clips:
                        raise RuntimeError(
                            f"requested clip index {clip_idx} outside [0,{n_clips - 1}]"
                        )
                    selected[int(clip_idx)] = True
                keep_mask &= selected

            files: List[Dict[str, object]] = []
            label_totals = {
                "ignored": 0,
                "foreground": 0,
                "background_empty_frame": 0,
                "background_box_frame": 0,
                "events_after_sampling": 0,
            }
            source_events_in_full_clips = 0
            raw_events_in_kept_clips = 0
            chunks_seen = 0
            filter_masks: Dict[str, int] = {}

            current_clip = 0
            parts: List[np.ndarray] = []

            def finish_clip(clip_idx: int, pieces: List[np.ndarray]) -> None:
                nonlocal raw_events_in_kept_clips
                if clip_idx < 0 or clip_idx >= n_clips or not bool(keep_mask[clip_idx]):
                    return
                if not pieces:
                    return
                events = pieces[0] if len(pieces) == 1 else np.concatenate(pieces)
                raw_events_in_kept_clips += int(events.shape[0])
                arrays, counts = make_npz_arrays(
                    events,
                    clip_idx,
                    clip_us,
                    args,
                    frame_us,
                    boundaries,
                    boxes_by_frame,
                    task.sequence,
                )
                for key in label_totals:
                    label_totals[key] += int(counts[key])
                name = clip_filename(
                    task.sequence, clip_idx, clip_us, bool(target_mask[clip_idx])
                )
                path = out_dir / name
                atomic_save_npz(path, bool(args.save_compressed), **arrays)
                files.append(
                    {
                        "name": name,
                        "bytes": int(path.stat().st_size),
                        "clip_index": int(clip_idx),
                        "target_clip": bool(target_mask[clip_idx]),
                        "events": int(arrays["ev_loc"].shape[0]),
                        "valid_events": int(arrays["valid_mask"].sum()),
                        "foreground_events": int((arrays["evs_norm"][:, 4] > 0).sum()),
                    }
                )

            previous_global_t: Optional[int] = None
            for _, events, filter_mask in iter_event_chunks(dataset, decoder):
                chunks_seen += 1
                filter_masks[str(int(filter_mask))] = filter_masks.get(str(int(filter_mask)), 0) + 1
                if previous_global_t is not None and int(events["t"][0]) < previous_global_t:
                    raise RuntimeError("global event order violation")
                previous_global_t = int(events["t"][-1])

                cids = events["t"] // clip_us
                full = (cids >= 0) & (cids < n_clips)
                source_events_in_full_clips += int(full.sum())
                if not np.any(full):
                    continue
                valid_events = events[full]
                valid_cids = cids[full]
                changes = np.flatnonzero(valid_cids[1:] != valid_cids[:-1]) + 1
                starts = np.concatenate((np.asarray([0], dtype=np.int64), changes))
                ends = np.concatenate((changes, np.asarray([valid_events.size], dtype=np.int64)))
                for run_start, run_end in zip(starts.tolist(), ends.tolist()):
                    cid = int(valid_cids[run_start])
                    while current_clip < cid:
                        finish_clip(current_clip, parts)
                        parts = []
                        current_clip += 1
                    if current_clip != cid:
                        raise RuntimeError(f"clip routing order violation: current={current_clip}, got={cid}")
                    if bool(keep_mask[cid]):
                        parts.append(valid_events[run_start:run_end].copy())

            while current_clip < n_clips:
                finish_clip(current_clip, parts)
                parts = []
                current_clip += 1

            if chunks_seen == 0:
                raise RuntimeError("no HDF5 chunks decoded")
            expected_files = int(keep_mask.sum())
            # An eventless full interval is intentionally omitted, but this should not occur in FRED.
            if len(files) != expected_files:
                raise RuntimeError(
                    f"kept clip/file mismatch: files={len(files)}, keep_mask={expected_files}"
                )

        marker = {
            "status": "complete",
            "protocol_sha256": protocol_hash,
            "source_split": task.source_split,
            "output_split": task.output_split,
            "sequence": int(task.sequence),
            "source_zip": str(task.zip_path),
            "source_zip_bytes": int(task.zip_path.stat().st_size),
            "source_events": int(source_events),
            "last_event_us": int(last_t),
            "full_clips": int(n_clips),
            **keep_meta,
            "clips_selected_this_run": int(keep_mask.sum()),
            "source_events_in_full_clips": int(source_events_in_full_clips),
            "raw_events_in_kept_clips": int(raw_events_in_kept_clips),
            "events_written": int(sum(int(x["events"]) for x in files)),
            "bytes_written": int(sum(int(x["bytes"]) for x in files)),
            "label_counts_after_sampling": label_totals,
            "frame_coverage_us": [int(boundaries[0]), int(boundaries[-1])],
            "hdf5_filters": filters,
            "hdf5_chunks_decoded": int(chunks_seen),
            "hdf5_filter_masks": filter_masks,
            "coordinate_metadata": coord_meta,
            "frame_alignment_metadata": alignment_meta,
            "files": files,
            "elapsed_seconds": round(time.time() - started, 3),
            "completed_at_unix": time.time(),
        }
        atomic_write_json(marker_path, marker)
        return marker
    finally:
        temp_h5.unlink(missing_ok=True)


def aggregate_completed(out_root: Path, protocol_hash: str) -> Dict[str, object]:
    rows: List[Dict[str, object]] = []
    for path in sorted((out_root / "_meta" / "done").glob("*.json")):
        try:
            row = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if row.get("status") == "complete" and row.get("protocol_sha256") == protocol_hash:
            rows.append(row)
    totals: Dict[str, object] = {
        "protocol_sha256": protocol_hash,
        "sequences_complete": len(rows),
        "by_split": {},
        "updated_at_unix": time.time(),
    }
    for split in ("train", "val", "test"):
        selected = [x for x in rows if x.get("output_split") == split]
        totals["by_split"][split] = {
            "sequences": len(selected),
            "clips": sum(len(x.get("files", [])) for x in selected),
            "events_written": sum(int(x.get("events_written", 0)) for x in selected),
            "bytes_written": sum(int(x.get("bytes_written", 0)) for x in selected),
            "foreground_events": sum(
                int(x.get("label_counts_after_sampling", {}).get("foreground", 0))
                for x in selected
            ),
            "ignored_events": sum(
                int(x.get("label_counts_after_sampling", {}).get("ignored", 0))
                for x in selected
            ),
        }
    atomic_write_json(out_root / "_meta" / "aggregate_progress.json", totals)
    return totals


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--temp-root", type=Path, default=None, help="Temporary HDF5 files (default: OUT_ROOT/_tmp)")
    ap.add_argument(
        "--ecf-library",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "lib" / "ecf" / "libecf_decode.so",
    )
    ap.add_argument("--clip-s", type=float, default=4.0)
    ap.add_argument("--stride-s", type=float, default=4.0)
    ap.add_argument("--whole-t", type=int, default=8000)
    ap.add_argument("--src-w", type=int, default=1280)
    ap.add_argument("--src-h", type=int, default=720)
    ap.add_argument("--res-w", type=int, default=346)
    ap.add_argument("--res-h", type=int, default=260)
    ap.add_argument("--max-events", type=int, default=700000)
    ap.add_argument("--sample-mode", choices=("uniform", "random"), default="uniform")
    ap.add_argument("--negative-keep-ratio", type=float, default=0.5)
    ap.add_argument("--negative-keep-min", type=int, default=4)
    ap.add_argument("--negative-keep-max", type=int, default=24)
    ap.add_argument("--split-seed", type=int, default=37)
    ap.add_argument("--val-fraction", type=float, default=0.1)
    ap.add_argument("--save-compressed", action="store_true")
    ap.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--shard-count", type=int, default=1)
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--source-split", choices=("train", "test"), default=None)
    ap.add_argument("--sequence", type=int, default=None)
    ap.add_argument("--clip-index", type=int, action="append", default=[])
    ap.add_argument("--prepare-only", action="store_true")
    ap.add_argument("--aggregate-only", action="store_true")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    args.data_root = args.data_root.resolve()
    args.out_root = args.out_root.resolve()
    args.temp_root = (args.temp_root or args.out_root / "_tmp").resolve()
    args.ecf_library = args.ecf_library.resolve()
    if args.clip_s <= 0 or args.stride_s <= 0:
        raise ValueError("clip and stride must be positive")
    if args.max_events <= 0 or args.whole_t <= 0:
        raise ValueError("max_events and whole_t must be positive")
    if not 0.0 < args.val_fraction < 1.0:
        raise ValueError("val_fraction must be in (0,1)")
    if args.shard_count <= 0 or not 0 <= args.shard_index < args.shard_count:
        raise ValueError("invalid shard index/count")
    if args.sequence is not None and args.source_split is None:
        raise ValueError("--sequence requires --source-split")
    if not args.ecf_library.is_file():
        raise FileNotFoundError(
            f"ECF reader not found: {args.ecf_library}. "
            "Build lib/ecf as shown in the README or pass --ecf-library."
        )

    if args.data_root == args.out_root or args.data_root in args.out_root.parents or args.out_root in args.data_root.parents:
        raise ValueError("--data-root and --out-root must be separate, non-nested directories")
    if args.temp_root == args.data_root or args.data_root in args.temp_root.parents:
        raise ValueError("temporary files must not be written into the source dataset")
    # Only resume a directory already initialized by this converter. Never take
    # ownership of existing user clips while removing an incomplete sequence.
    if args.out_root.is_dir() and any(args.out_root.iterdir()) and not (args.out_root / "_meta" / "protocol.json").is_file():
        raise ValueError("--out-root is nonempty and has no FRED protocol marker")
    decoder_sha256 = sha256_file(args.ecf_library)
    protocol, manifest, protocol_hash = prepare_output(args, decoder_sha256)
    if args.prepare_only:
        print(
            canonical_json(
                {
                    "status": "prepared",
                    "out_root": str(args.out_root),
                    "protocol_sha256": protocol_hash,
                    "split_counts": {k: len(manifest[k]) for k in ("train", "val", "test")},
                }
            ),
            flush=True,
        )
        return 0
    if args.aggregate_only:
        print(canonical_json(aggregate_completed(args.out_root, protocol_hash)), flush=True)
        return 0

    decoder = ECFDecoder(args.ecf_library)
    tasks = build_tasks(args.data_root, manifest)
    if args.sequence is not None:
        tasks = [
            t
            for t in tasks
            if t.source_split == args.source_split and t.sequence == int(args.sequence)
        ]
        if len(tasks) != 1:
            raise RuntimeError(
                f"sequence not found in official source split: {args.source_split}/{args.sequence}"
            )
    tasks = tasks[args.shard_index :: args.shard_count]
    progress_path = (
        args.out_root
        / "_meta"
        / "progress"
        / f"worker_{args.shard_index:02d}_of_{args.shard_count:02d}.json"
    )
    worker_started = time.time()
    completed = 0
    failures: List[Dict[str, object]] = []
    print(
        canonical_json(
            {
                "status": "worker_start",
                "pid": os.getpid(),
                "shard": [args.shard_index, args.shard_count],
                "tasks": len(tasks),
                "out_root": str(args.out_root),
            }
        ),
        flush=True,
    )
    for task_idx, task in enumerate(tasks, 1):
        try:
            row = convert_task(task, args, decoder, protocol_hash)
            completed += 1
            elapsed = time.time() - worker_started
            rate = completed / elapsed if elapsed > 0 else 0.0
            eta = (len(tasks) - completed) / rate if rate > 0 else None
            progress = {
                "status": "running" if completed < len(tasks) else "complete",
                "pid": os.getpid(),
                "shard_index": args.shard_index,
                "shard_count": args.shard_count,
                "tasks_total": len(tasks),
                "tasks_complete": completed,
                "failures": failures,
                "last_sequence": task.sequence,
                "last_output_split": task.output_split,
                "last_elapsed_seconds": row.get("elapsed_seconds"),
                "last_files": len(row.get("files", [])),
                "worker_elapsed_seconds": round(elapsed, 3),
                "eta_seconds": round(eta, 3) if eta is not None else None,
                "updated_at_unix": time.time(),
            }
            atomic_write_json(progress_path, progress)
            aggregate_completed(args.out_root, protocol_hash)
            print(canonical_json(progress), flush=True)
        except Exception as exc:
            failure = {
                "source_split": task.source_split,
                "output_split": task.output_split,
                "sequence": task.sequence,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
            failures.append(failure)
            atomic_write_json(
                progress_path,
                {
                    "status": "failed",
                    "pid": os.getpid(),
                    "shard_index": args.shard_index,
                    "shard_count": args.shard_count,
                    "tasks_total": len(tasks),
                    "tasks_complete": completed,
                    "failures": failures,
                    "updated_at_unix": time.time(),
                },
            )
            print(canonical_json(failure), file=sys.stderr, flush=True)
            return 1
    print(
        canonical_json(
            {
                "status": "worker_complete",
                "tasks": len(tasks),
                "elapsed_seconds": round(time.time() - worker_started, 3),
                "aggregate": aggregate_completed(args.out_root, protocol_hash),
            }
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
