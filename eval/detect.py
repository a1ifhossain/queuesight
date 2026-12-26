"""Save detections once: python -m eval.detect <model> <sequence> ...

Every third picture is used, 10 per second, which is about what a CPU can follow.
"""

import sys
import time

import numpy as np

from queuesight.detector import Detector

from .mot17 import CACHE, frames

STEP = 3


def run(detector: Detector, model: str, sequence: str) -> None:
    numbers, boxes, scores, spent = [], [], [], 0.0
    for number, image in frames(sequence, STEP):
        start = time.perf_counter()
        b, s = detector(image)
        spent += time.perf_counter() - start
        numbers.append(number)
        boxes.append(b)
        scores.append(s)
    CACHE.mkdir(exist_ok=True)
    np.savez(
        CACHE / f"{sequence}-{model}.npz",
        frames=numbers,
        counts=[len(b) for b in boxes],
        boxes=np.concatenate(boxes),
        scores=np.concatenate(scores),
    )
    print(f"{sequence} {model}: {len(numbers)} frames, {spent / len(numbers) * 1000:.0f} ms each")


if __name__ == "__main__":
    model = sys.argv[1]
    detector = Detector(model, threads=4)
    for sequence in sys.argv[2:]:
        run(detector, model, sequence)
