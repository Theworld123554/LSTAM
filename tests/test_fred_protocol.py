"""CPU-only checks for split assignment, event annotations and fixed-threshold scoring."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from tools.convert_fred_to_lstam import (
    Box, EVENT_DTYPE, build_split_manifest, choose_kept_clips, frame_boundaries, label_events, parse_coordinates,
)
from utils.fred_metrics import FastRoc


class FredProtocolTests(unittest.TestCase):
    def test_published_sequence_split(self):
        reference = json.loads((Path(__file__).resolve().parents[1] /
                                "docs/fred_split_manifest.json").read_text())
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, ids in (("train", reference["train"] + reference["val"]), ("test", reference["test"])):
                (root / name).mkdir()
                for seq in ids:
                    (root / name / f"{seq}.zip").touch()
            self.assertEqual(build_split_manifest(root, 37, 0.1), reference)
        self.assertEqual([len(reference[k]) for k in ("train", "val", "test")], [166, 18, 47])

    def test_midpoints_and_ignore_mask(self):
        frames = np.array([100, 200], dtype=np.int64)
        bounds = frame_boundaries(frames)
        np.testing.assert_array_equal(bounds, [50, 150, 250])
        events = np.zeros(6, dtype=EVENT_DTYPE)
        events["x"] = [2, 2, 9, 2, 2, 2]
        events["y"] = 2
        events["t"] = [49, 50, 149, 150, 249, 250]
        seg, ids, valid, _ = label_events(events, frames, bounds, [[Box(1, 1, 4, 4, 2, "object")], []])
        np.testing.assert_array_equal(valid, [0, 1, 1, 1, 1, 0])
        np.testing.assert_array_equal(seg, [0, 1, 0, 0, 0, 0])
        np.testing.assert_array_equal(ids, [0, 2, 0, 0, 0, 0])

    def test_annotation_clock(self):
        boxes, _ = parse_coordinates(b"0.1: 1,1,4,4,2,object\n")
        self.assertEqual(list(boxes), [100000])
        self.assertEqual(boxes[100000][0].object_id, 2)

    def test_eval_keeps_negatives(self):
        target = np.array([False, True, False, False, False, False])
        for split in ("val", "test"):
            keep, _ = choose_kept_clips(target, split, 0.5, 1, 2)
            self.assertTrue(keep.all())
        keep, _ = choose_kept_clips(target, "train", 0.5, 1, 2)
        self.assertEqual(int(keep.sum()), 2)
        self.assertTrue(keep[1])

    def test_fixed_threshold_units(self):
        metric = FastRoc(SimpleNamespace(pd_detT=50, correct_thresh=0.0001, res=[10, 10]))
        times = np.array([1, 10, 25, 51, 90, 101])
        xy = np.array([[1,1], [3,3], [3,3], [2,2], [2,2], [5,5]])
        loc = np.column_stack((np.zeros(6), xy, times))
        metric.update(times, np.array([.99,.95,.1,.1,.1,.1]), np.array([1,0,0,1,0,0]),
                      np.array([1,0,0,1,0,0]), loc, .9)
        self.assertEqual((metric.obj_num, metric.correct_num, metric.false_num, metric.frame_num), (2,1,1,2))
        self.assertEqual(metric.result(), (0.5, 1/200))


if __name__ == "__main__":
    unittest.main()
