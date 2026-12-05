"""Kiểm thử logic webcam không cần camera / tải ArcFace weights."""
from collections import deque
from unittest.mock import patch

import numpy as np

from main_webcam_arcface import associate_tracks, parse_args, propagate_to_current


class DummyTracker:
    def __init__(self, box):
        self.box = box


class DummyFace:
    def __init__(self, box):
        self.tracker = DummyTracker(box)


def test_default_arcface_threshold_is_experimental():
    args = parse_args([])
    assert args.threshold == 0.2584
    assert args.recognition_interval > 0


def test_threshold_override():
    assert parse_args(["--threshold", "0.45"]).threshold == 0.45


def test_associate_tracks_one_to_one():
    tracks = {3: DummyFace((20, 20, 50, 50)), 5: DummyFace((150, 20, 50, 50))}
    matches = associate_tracks(tracks, [(22, 22, 50, 50), (148, 22, 50, 50)])
    assert matches == {0: 3, 1: 5}


def test_no_wrong_association_for_distant_box():
    tracks = {3: DummyFace((20, 20, 50, 50))}
    assert associate_tracks(tracks, [(150, 150, 50, 50)]) == {}


def test_propagation_rejects_missing_source():
    history = deque([(2, np.zeros((64, 64, 3), np.uint8))])
    assert propagate_to_current(history, 1, (5, 5, 30, 30)) is None


def test_propagation_rejects_untrackable_face():
    history = deque([(1, np.zeros((64, 64, 3), np.uint8))])
    assert propagate_to_current(history, 1, (5, 5, 30, 30)) is None
