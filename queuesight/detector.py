"""Find people in a picture with D-FINE, run by ONNX Runtime on the CPU."""

import os
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from .tracker import iou

MODEL_DIR = Path(os.environ.get("QUEUESIGHT_MODELS", Path(__file__).parents[1] / ".models"))
PERSON = 0  # COCO class
# Physical cores: the second thread of a core adds nothing here.
THREADS = max(1, (os.cpu_count() or 2) // 2)


class Detector:
    def __init__(self, model: str = "dfine-s", threads: int = THREADS, size: int = 640):
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self._size = size
        self._session = ort.InferenceSession(
            MODEL_DIR / model / "model.onnx", options, providers=["CPUExecutionProvider"]
        )
        self._input = self._session.get_inputs()[0].name
        self._outputs = [o.name for o in self._session.get_outputs()]

    def __call__(self, image: np.ndarray, minimum: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
        """Return (boxes, scores) for a BGR picture. Boxes are x1, y1, x2, y2 in pixels."""
        height, width = image.shape[:2]
        # The model was trained on squashed squares, so the shape is not kept on purpose.
        small = cv2.resize(image, (self._size, self._size), interpolation=cv2.INTER_LINEAR)
        pixels = small[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255
        output = dict(
            zip(self._outputs, self._session.run(None, {self._input: pixels}), strict=True)
        )
        scores = 1 / (1 + np.exp(-output["logits"][0, :, PERSON]))
        keep = scores >= minimum
        x, y, w, h = output["pred_boxes"][0][keep].T
        boxes = np.stack([x - w / 2, y - h / 2, x + w / 2, y + h / 2], axis=1)
        return without_repeats(boxes * [width, height, width, height], scores[keep])


def without_repeats(
    boxes: np.ndarray, scores: np.ndarray, overlap: float = 0.7
) -> tuple[np.ndarray, np.ndarray]:
    """Drop a box that nearly covers a better one.

    D-FINE is trained to give one box per person, yet about one picture in two of the test
    videos had a pair of near-identical boxes. Two people rarely overlap this much.
    """
    shared = iou(boxes, boxes)
    kept: list[int] = []
    for i in np.argsort(-scores):
        if all(shared[i, j] < overlap for j in kept):
            kept.append(i)
    rows = np.sort(np.array(kept, dtype=int))
    return boxes[rows], scores[rows]
