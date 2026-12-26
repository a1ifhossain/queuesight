import time

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from queuesight.api import create_app
from queuesight.draw import blur_heads
from queuesight.monitor import Monitor
from queuesight.tracker import Kalman, Track
from queuesight.video import Video

ZONES = [
    {"name": "Line", "kind": "queue", "points": [[0, 0], [0.5, 0], [0.5, 1], [0, 1]]},
    {"name": "Cash", "kind": "counter", "points": [[0.55, 0], [1, 0], [1, 1], [0.55, 1]]},
]


@pytest.fixture
def clip(tmp_path):
    """Four seconds: a white figure waits on the left, then stands on the right."""
    path = str(tmp_path / "clip.avi")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 20, (320, 240))
    for n in range(80):
        image = np.zeros((240, 320, 3), np.uint8)
        x = int(np.interp(n, [0, 35, 45, 80], [60, 60, 220, 220]))
        cv2.rectangle(image, (x, 80), (x + 40, 200), (255, 255, 255), -1)
        writer.write(image)
    writer.release()
    return path


def find_white(image):
    ys, xs = np.nonzero(image[:, :, 0] > 128)
    if len(xs) == 0:
        return np.empty((0, 4)), np.empty(0)
    return np.array([[xs.min(), ys.min(), xs.max(), ys.max()]], float), np.array([0.9])


def test_from_video_to_stored_events(tmp_path, clip):
    monitor = Monitor(clip, find_white, tmp_path / "q.db")
    monitor._video._loop = False
    with TestClient(create_app(monitor)) as client:
        assert client.put("/api/zones", json=ZONES).status_code == 200
        deadline = time.monotonic() + 12
        while time.monotonic() < deadline:
            if any(e["kind"] == "served" for e in client.get("/api/events").json()):
                break
            time.sleep(0.1)
        event = next(e for e in client.get("/api/events").json() if e["kind"] == "served")
        assert event["zone"] == "Line"
        assert 1 <= event["seconds"] <= 3
        assert monitor.next_picture(b"").startswith(b"\xff\xd8")


def test_zones_survive_a_restart(tmp_path, clip):
    first = Monitor(clip, find_white, tmp_path / "q.db")
    with TestClient(create_app(first)) as client:
        client.put("/api/zones", json=ZONES)
    second = Monitor(clip, find_white, tmp_path / "q.db")
    assert [z.name for z in second.zones] == ["Line", "Cash"]


@pytest.mark.parametrize(
    "zones",
    [
        [{**ZONES[0], "points": [[0, 0], [1, 1]]}],
        [{**ZONES[0], "points": [[0, 0], [2, 0], [1, 1]]}],
        [{**ZONES[0], "kind": "door"}],
        [ZONES[0], ZONES[0]],
    ],
)
def test_bad_zones_are_refused(tmp_path, clip, zones):
    with TestClient(create_app(Monitor(clip, find_white, tmp_path / "q.db"))) as client:
        assert client.put("/api/zones", json=zones).status_code == 422


def test_missing_file_is_reported_and_ends(tmp_path):
    video = Video(str(tmp_path / "nothing.mp4"))
    assert list(video.frames()) == []
    assert "cannot be opened" in video.error


def test_slow_consumer_gets_the_newest_picture(clip):
    video, times = Video(clip, loop=False), []
    for now, _ in video.frames():
        times.append(now)
        time.sleep(0.25)
    assert len(times) < 25  # 80 pictures were played
    assert times == sorted(times)


def test_a_repeated_file_does_not_join_its_end_to_its_start(clip):
    video, times = Video(clip), []
    for now, _ in video.frames():
        times.append(now)
        if len(times) > 1 and now - times[-2] > 10:
            video.stop()
            break
    assert times[-1] - times[-2] >= 15


def test_heads_lose_their_detail():
    image = np.random.default_rng(0).integers(0, 255, (200, 100, 3), np.uint8)
    before = image.copy()
    blur_heads(image, [Track(1, Kalman(np.array([20.0, 20, 80, 180])), 0.9, 0.0)])
    assert image[22:52, 25:75].std() < before[22:52, 25:75].std() / 2
    assert (image[70:] == before[70:]).all()


def test_blur_ignores_boxes_outside_the_picture():
    image = np.zeros((50, 50, 3), np.uint8)
    blur_heads(image, [Track(1, Kalman(np.array([-90.0, -90, -20, -10])), 0.9, 0.0)])
