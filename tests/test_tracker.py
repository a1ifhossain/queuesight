import numpy as np
import pytest

from queuesight.detector import without_repeats
from queuesight.tracker import Kalman, Settings, Tracker, iou, match


def box(x, y=100.0, w=40.0, h=100.0):
    return [x, y, x + w, y + h]


def run(tracker, frames, step=0.1):
    """frames is a list of [(box, score), ...]; returns the track ids seen in each."""
    seen = []
    for n, frame in enumerate(frames):
        boxes = np.array([b for b, _ in frame], dtype=float).reshape(-1, 4)
        scores = np.array([s for _, s in frame], dtype=float)
        seen.append({t.id: t.box for t in tracker.update(boxes, scores, n * step)})
    return seen


def test_iou():
    a = np.array([[0, 0, 10, 10]], dtype=float)
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]], dtype=float)
    assert iou(a, b)[0] == pytest.approx([1, 1 / 3, 0])
    assert iou(a, np.empty((0, 4))).shape == (1, 0)


def test_matching_prefers_the_best_total_and_not_the_first_best():
    overlap = np.array([[0.9, 0.8], [0.85, 0.1]])
    assert match(overlap, 0.2) == [(0, 1), (1, 0)]


def test_filter_learns_speed():
    kalman = Kalman(np.array(box(0)))
    for n in range(1, 30):
        kalman.predict(0.1)
        kalman.update(np.array(box(5.0 * n)), 0.9)
    kalman.predict(0.1)
    assert kalman.box[0] == pytest.approx(150, abs=3)


def test_a_walking_person_keeps_one_id():
    seen = run(Tracker(), [[(box(6 * n), 0.9)] for n in range(30)])
    assert {i for frame in seen for i in frame} == {1}


def test_single_flash_is_never_reported():
    seen = run(Tracker(), [[(box(0), 0.9)], [], [], []])
    assert all(not frame for frame in seen)


def test_id_survives_a_short_gap_but_not_a_long_one():
    walk = [[(box(4 * n), 0.9)] for n in range(40)]
    short = walk[:10] + [[]] * 5 + walk[15:25]
    long = walk[:10] + [[]] * 20 + walk[30:]
    assert len({i for f in run(Tracker(), short) for i in f}) == 1
    assert len({i for f in run(Tracker(), long) for i in f}) == 2


def test_weak_boxes_continue_a_track_but_never_start_one():
    hidden = [[(box(4 * n), 0.9 if n < 10 or n > 20 else 0.2)] for n in range(30)]
    seen = run(Tracker(), hidden)
    assert all(set(frame) == {1} for frame in seen[1:])
    assert all(not f for f in run(Tracker(), [[(box(4 * n), 0.3)] for n in range(10)]))


def test_people_who_cross_do_not_swap():
    frames = [[(box(10 * n), 0.9), (box(400 - 10 * n, y=130), 0.9)] for n in range(41)]
    seen = run(Tracker(), frames)
    first, last = seen[1], seen[-1]
    right_mover = min(first, key=lambda i: first[i][0])
    assert last[right_mover][0] > 300
    assert len({i for f in seen for i in f}) == 2


def test_skipping_frames_does_not_lose_people():
    every_third = [[(box(4 * 3 * n), 0.9)] for n in range(12)]
    seen = run(Tracker(Settings()), every_third, step=0.3)
    assert {i for f in seen for i in f} == {1}


def test_repeated_box_is_dropped_but_a_neighbour_is_kept():
    boxes = np.array([box(0), box(2), box(25)])
    kept, scores = without_repeats(boxes, np.array([0.6, 0.9, 0.5]))
    assert kept[:, 0].tolist() == [2, 25]
    assert scores.tolist() == [0.9, 0.5]
    assert len(without_repeats(np.empty((0, 4)), np.empty(0))[0]) == 0
