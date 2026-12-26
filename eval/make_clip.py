"""Join MOT17 pictures into a video to try the dashboard: python -m eval.make_clip MOT17-04

The clip is for local use. MOT17 is CC BY-NC-SA 3.0.
"""

import sys
from pathlib import Path

import cv2

from .mot17 import FPS, frames

if __name__ == "__main__":
    sequence = sys.argv[1] if len(sys.argv) > 1 else "MOT17-04"
    target = Path("data/demo.mp4")
    target.parent.mkdir(exist_ok=True)
    writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"mp4v"), FPS / 2, (1280, 720))
    for _, image in frames(sequence, 2):
        writer.write(cv2.resize(image, (1280, 720), interpolation=cv2.INTER_AREA))
    writer.release()
    print(target)
