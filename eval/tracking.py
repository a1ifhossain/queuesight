"""Tracking and waiting-time accuracy on MOT17: python -m eval.tracking [model]

Run eval.detect for each sequence first.
"""

import contextlib
import io
import sys

import numpy as np
from trackeval.metrics import CLEAR, HOTA, Identity

from queuesight.analytics import Analyzer, Person, Rules, Zone
from queuesight.tracker import Settings, Tracker, iou, match

from .detect import STEP
from .mot17 import FPS, SEQUENCES, SIZE, detections, truth

NOBODY = (np.empty(0, dtype=int), np.empty((0, 4)))
NO_WEAK = Settings(weak=Settings.strong)  # throw weak boxes away, as SORT does
# Middle of the picture: people enter, stay and leave, like a waiting area.
AREA = Zone("Area", "queue", ((0.25, 0.3), (0.75, 0.3), (0.75, 1.0), (0.25, 1.0)))


def track(found: dict, step: int, settings: Settings) -> dict[int, tuple]:
    tracker, result = Tracker(settings), {}
    for frame in sorted(found)[::step]:
        tracks = tracker.update(*found[frame], frame / FPS)
        result[frame] = (
            np.array([t.id for t in tracks], dtype=int),
            np.array([t.box for t in tracks]).reshape(-1, 4),
        )
    return result


def without_ignored(real: dict, ignored: dict, tracked: dict) -> dict[int, tuple]:
    """MOT17 marks people who must not be scored, such as those sitting; drop boxes on them."""
    result = {}
    for frame, (ids, boxes) in tracked.items():
        counted = real.get(frame, NOBODY)[1]
        everyone = np.concatenate([counted, ignored.get(frame, NOBODY[1])])
        skip = {c for r, c in match(iou(everyone, boxes), 0.5) if r >= len(counted)}
        keep = [c for c in range(len(boxes)) if c not in skip]
        result[frame] = ids[keep], boxes[keep]
    return result


def score(real: dict, tracked: dict) -> dict:
    """Input for the official metrics."""
    data = {k: [] for k in ("gt_ids", "tracker_ids", "similarity_scores")}
    for frame, (ids, boxes) in tracked.items():
        true_ids, true_boxes = real.get(frame, NOBODY)
        data["gt_ids"].append(true_ids)
        data["tracker_ids"].append(ids)
        data["similarity_scores"].append(iou(true_boxes, boxes))
    for key in ("gt_ids", "tracker_ids"):
        names = np.unique(np.concatenate(data[key]))
        data[key] = [np.searchsorted(names, ids) for ids in data[key]]
        data[f"num_{key}"] = len(names)
        data[f"num_{key.replace('ids', 'dets')}"] = sum(map(len, data[key]))
    data["num_timesteps"] = len(tracked)
    return data


def combine(sequences: list[dict]) -> dict[str, float]:
    with contextlib.redirect_stdout(io.StringIO()):
        metrics = [HOTA(), CLEAR(), Identity()]
    values = {}
    for metric in metrics:
        each = {str(i): metric.eval_sequence(d) for i, d in enumerate(sequences)}
        values |= metric.combine_sequences(each)
    return {
        "HOTA": float(np.mean(values["HOTA"])),
        "IDF1": float(values["IDF1"]),
        "MOTA": float(values["MOTA"]),
        "switches": int(values["IDSW"]),
    }


def stays(tracked: dict, rules: Rules) -> tuple[list[float], list[int]]:
    """Every confirmed stay in the area in seconds, and the head count per frame."""
    analyzer = Analyzer([AREA], rules)
    lengths, counts, end = [], [], 0.0
    for frame in sorted(tracked):
        ids, boxes = tracked[frame]
        people = [
            Person(int(i), (b[0] + b[2]) / 2 / SIZE[0], b[3] / SIZE[1], (b[3] - b[1]) / SIZE[1])
            for i, b in zip(ids, boxes, strict=True)
        ]
        end = frame / FPS
        lengths += [e.seconds for e in analyzer.update(people, end) if e.kind == "left"]
        counts.append(len(analyzer.waiting(AREA.name)))
    for extra in range(1, 30):
        lengths += [e.seconds for e in analyzer.update([], end + extra) if e.kind == "left"]
    return lengths, counts


if __name__ == "__main__":
    model = sys.argv[1] if len(sys.argv) > 1 else "dfine-s"
    found = {s: detections(s, model) for s in SEQUENCES}
    real = {s: truth(s) for s in SEQUENCES}

    def follow(sequence: str, step: int, settings: Settings) -> dict[int, tuple]:
        return without_ignored(*real[sequence], track(found[sequence], step, settings))

    print(f"{model}, {len(SEQUENCES)} videos from fixed cameras\n")
    print("| Tracker | Pictures per second | HOTA | IDF1 | MOTA | Id switches |")
    print("| --- | --- | --- | --- | --- | --- |")
    for name, settings in (("Strong boxes only", NO_WEAK), ("With weak boxes", Settings())):
        for step in (1, 2, 4):
            m = combine([score(real[s][0], follow(s, step, settings)) for s in SEQUENCES])
            print(
                f"| {name} | {FPS / STEP / step:.1f} | {m['HOTA']:.3f} | {m['IDF1']:.3f} "
                f"| {m['MOTA']:.3f} | {m['switches']} |"
            )

    print("\nAt 5 pictures per second, by video:\n")
    print(
        "| Video | Person height | IDF1 | People in area | Count error "
        "| True mean stay | Without hand-over | With hand-over |"
    )
    print("| --- " * 8 + "|")
    for s in SEQUENCES:
        tracked = follow(s, 2, Settings())
        true = {f: real[s][0].get(f, NOBODY) for f in tracked}
        heights = np.concatenate([b[:, 3] - b[:, 1] for _, b in true.values()])
        want, true_counts = stays(true, Rules(handover_distance=0))
        without, _ = stays(tracked, Rules(handover_distance=0))
        got, counts = stays(tracked, Rules())
        error = np.abs(np.subtract(counts, true_counts)).mean()
        m = combine([score(real[s][0], tracked)])
        print(
            f"| {s} | {np.median(heights):.0f} px | {m['IDF1']:.3f} | {np.mean(true_counts):.1f} "
            f"| {error:.1f} | {np.mean(want):.1f} s | {np.mean(without):.1f} s "
            f"| {np.mean(got):.1f} s |"
        )
