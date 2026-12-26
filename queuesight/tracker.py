"""Follow people from frame to frame (ByteTrack, written from the paper).

The detector answers "where are people in this frame"; it does not know that a person is
the same one as before. The tracker predicts where each known person should be now and
matches those predictions to the new boxes.

Its key idea is what to do with weak detections. A person half hidden behind another gets a
low score, and dropping that box breaks the track. So strong boxes are matched first, and
weak boxes are then used only to continue tracks that are still unmatched, never to start
new ones.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Overlap of every box in a with every box in b. Boxes are x1, y1, x2, y2."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    corner1 = np.maximum(a[:, None, :2], b[None, :, :2])
    corner2 = np.minimum(a[:, None, 2:], b[None, :, 2:])
    shared = np.clip(corner2 - corner1, 0, None).prod(axis=2)
    area_a = (a[:, 2:] - a[:, :2]).prod(axis=1)
    area_b = (b[:, 2:] - b[:, :2]).prod(axis=1)
    return shared / np.maximum(area_a[:, None] + area_b[None] - shared, 1e-9)


def match(overlap: np.ndarray, minimum: float) -> list[tuple[int, int]]:
    """The pairing with the highest total overlap, without pairs below the minimum."""
    rows, columns = linear_sum_assignment(-overlap)
    return [(r, c) for r, c in zip(rows, columns, strict=True) if overlap[r, c] >= minimum]


class Kalman:
    """Constant-velocity filter over box centre x, centre y, width and height.

    The state is those four values and their speeds per second. Working in seconds instead
    of frames keeps it correct when frames are skipped to save CPU.
    """

    # Uncertainty grows with the person's size on screen: a near person moves more pixels.
    POSITION = 1 / 20
    SPEED = 1 / 5

    def __init__(self, box: np.ndarray):
        measured = _to_centre(box)
        size = measured[3]
        self.mean = np.r_[measured, np.zeros(4)]
        self.covariance = np.diag(
            np.r_[np.full(4, 2 * self.POSITION * size), np.full(4, size)] ** 2
        )

    def predict(self, seconds: float) -> None:
        move = np.eye(8)
        move[:4, 4:] = np.eye(4) * seconds
        size = self.mean[3]
        noise = np.r_[np.full(4, self.POSITION * size), np.full(4, self.SPEED * size)]
        self.mean = move @ self.mean
        self.covariance = move @ self.covariance @ move.T + np.diag(noise**2) * seconds * 10
        self.mean[2:4] = np.maximum(self.mean[2:4], 1.0)

    def update(self, box: np.ndarray, score: float) -> None:
        size = self.mean[3]
        # A weak box is usually partly hidden, so its edges deserve less trust.
        noise = np.full(4, self.POSITION * size) * (2 - score)
        gain = self.covariance[:, :4] @ np.linalg.inv(self.covariance[:4, :4] + np.diag(noise**2))
        self.mean = self.mean + gain @ (_to_centre(box) - self.mean[:4])
        self.covariance = self.covariance - gain @ self.covariance[:4]

    @property
    def box(self) -> np.ndarray:
        x, y, w, h = self.mean[:4]
        return np.array([x - w / 2, y - h / 2, x + w / 2, y + h / 2])


def _to_centre(box: np.ndarray) -> np.ndarray:
    x1, y1, x2, y2 = box
    return np.array([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], dtype=float)


@dataclass
class Track:
    id: int
    filter: Kalman
    score: float
    last_seen: float
    hits: int = 1

    @property
    def box(self) -> np.ndarray:
        return self.filter.box


@dataclass(frozen=True)
class Settings:
    strong: float = 0.4  # boxes above this can start and continue tracks
    weak: float = 0.1  # boxes above this can only continue them
    strong_overlap: float = 0.2
    weak_overlap: float = 0.5
    confirm: int = 2  # sightings before a new track is reported
    patience: float = 1.0  # seconds a lost track is remembered


class Tracker:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or Settings()
        self.tracks: list[Track] = []
        self._time: float | None = None
        self._next_id = 1

    def update(self, boxes: np.ndarray, scores: np.ndarray, time: float) -> list[Track]:
        """Take the detections of one frame and return the people visible in it."""
        s = self.settings
        if self._time is not None:
            for track in self.tracks:
                track.filter.predict(time - self._time)
        self._time = time

        strong = np.flatnonzero(scores >= s.strong)
        weak = np.flatnonzero((scores >= s.weak) & (scores < s.strong))

        unmatched, new = self._continue(self.tracks, boxes, scores, strong, s.strong_overlap, time)
        # Only tracks seen in the previous frame may use a weak box. An older one has a
        # vague position and would latch on to noise.
        recent = [t for t in unmatched if t.hits > 1]
        self._continue(recent, boxes, scores, weak, s.weak_overlap, time)

        for i in new:
            self.tracks.append(Track(self._next_id, Kalman(boxes[i]), float(scores[i]), time))
            self._next_id += 1

        self.tracks = [
            t
            for t in self.tracks
            if time - t.last_seen <= s.patience and (t.last_seen == time or t.hits >= s.confirm)
        ]
        return [t for t in self.tracks if t.last_seen == time and t.hits >= s.confirm]

    def _continue(self, tracks, boxes, scores, chosen, minimum, time):
        """Match tracks to the chosen boxes; return the unmatched tracks and boxes."""
        predicted = np.array([t.box for t in tracks]).reshape(-1, 4)
        pairs = match(iou(predicted, boxes[chosen]), minimum)
        for row, column in pairs:
            track, i = tracks[row], chosen[column]
            track.filter.update(boxes[i], float(scores[i]))
            track.score, track.last_seen = float(scores[i]), time
            track.hits += 1
        used_tracks = {r for r, _ in pairs}
        used_boxes = {c for _, c in pairs}
        return (
            [t for r, t in enumerate(tracks) if r not in used_tracks],
            [int(i) for c, i in enumerate(chosen) if c not in used_boxes],
        )
