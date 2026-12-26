"""Read MOT17 without unpacking it. Only the three sequences with a fixed camera are used."""

import os
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

from queuesight.detector import MODEL_DIR, without_repeats

DATA = Path(os.environ.get("QUEUESIGHT_MOT17", MODEL_DIR / "mot17"))
CACHE = Path(__file__).parents[1] / ".cache"
SEQUENCES = ("MOT17-02", "MOT17-04", "MOT17-09")
FPS = 30.0
SIZE = (1920, 1080)


def frames(sequence: str, step: int = 1):
    """Yield (frame number, picture), reading straight from the tar file."""
    table = pq.read_table(DATA / "index_full.parquet")
    rows = table.filter(pc.equal(table["sequence"], sequence)).to_pylist()
    rows.sort(key=lambda r: r["frame"])
    with (DATA / f"{sequence}.tar").open("rb") as file:
        for row in rows[::step]:
            file.seek(row["offset"])
            data = np.frombuffer(file.read(row["size"]), dtype=np.uint8)
            yield row["frame"], cv2.imdecode(data, cv2.IMREAD_COLOR)


def truth(sequence: str) -> tuple[dict[int, tuple], dict[int, np.ndarray]]:
    """Return ({frame: (ids, boxes)}, {frame: boxes to ignore})."""
    table = pq.read_table(DATA / "boxes.parquet")
    rows = table.filter(pc.equal(table["sequence"], sequence)).to_pylist()
    people, ignored = defaultdict(list), defaultdict(list)
    for r in rows:
        box = [r["x"], r["y"], r["x"] + r["w"], r["y"] + r["h"]]
        if not r["ignore"]:
            people[r["frame"]].append((r["track_id"], box))
        elif r["category"] == "person" or r["class_name"] in ("distractor", "reflection"):
            ignored[r["frame"]].append(box)
    return (
        {f: (np.array([i for i, _ in v]), np.array([b for _, b in v])) for f, v in people.items()},
        {f: np.array(v) for f, v in ignored.items()},
    )


def detections(sequence: str, model: str) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    saved = np.load(CACHE / f"{sequence}-{model}.npz")
    cuts = np.cumsum(saved["counts"])[:-1]
    frames = zip(np.split(saved["boxes"], cuts), np.split(saved["scores"], cuts), strict=True)
    return {
        int(number): without_repeats(*found)
        for number, found in zip(saved["frames"], frames, strict=True)
    }
