"""Draw zones and people on a picture, with heads blurred."""

from collections.abc import Sequence

import cv2
import numpy as np

from .analytics import Visit, Zone
from .tracker import Track

QUEUE = (60, 160, 240)  # BGR
COUNTER = (120, 180, 60)
OTHER = (170, 170, 170)


def blur_heads(image: np.ndarray, tracks: Sequence[Track]) -> None:
    """Hide faces before a picture leaves this process. Counting does not need them."""
    height, width = image.shape[:2]
    for track in tracks:
        x1, y1, x2, y2 = track.box
        top, bottom = int(max(y1, 0)), int(min(y1 + (y2 - y1) * 0.22, height))
        left, right = int(max(x1, 0)), int(min(x2, width))
        if bottom - top < 2 or right - left < 2:
            continue
        head = image[top:bottom, left:right]
        # Shrinking to a few pixels cannot be undone; a light blur sometimes can.
        small = cv2.resize(head, (4, 4), interpolation=cv2.INTER_AREA)
        image[top:bottom, left:right] = cv2.resize(small, (right - left, bottom - top))


def draw(
    image: np.ndarray,
    zones: Sequence[Zone],
    tracks: Sequence[Track],
    visits: dict[int, Visit],
    time: float,
) -> None:
    height, width = image.shape[:2]
    thick = max(1, round(width / 640))
    shade = image.copy()
    for zone in zones:
        corners = (np.array(zone.points) * [width, height]).astype(np.int32)
        colour = QUEUE if zone.kind == "queue" else COUNTER
        cv2.fillPoly(shade, [corners], colour)
        cv2.polylines(image, [corners], True, colour, thick, cv2.LINE_AA)
    cv2.addWeighted(shade, 0.18, image, 0.82, 0, dst=image)
    for track in tracks:
        x1, y1, x2, y2 = track.box.astype(int)
        visit = visits.get(track.id)
        colour = OTHER
        if visit:
            colour = QUEUE if visit.zone.kind == "queue" else COUNTER
            seconds = int(time - visit.start)
            label = f"{seconds // 60}:{seconds % 60:02d}"
            scale = width / 1600
            (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
            cv2.rectangle(image, (x1, y1 - h - 8), (x1 + w + 8, y1), colour, -1)
            cv2.putText(image, label, (x1 + 4, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, scale,
                        (255, 255, 255), thick, cv2.LINE_AA)  # fmt: skip
        cv2.rectangle(image, (x1, y1), (x2, y2), colour, thick, cv2.LINE_AA)
