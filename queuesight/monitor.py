"""The running application: video in, live numbers and stored events out."""

import json
import sqlite3
import threading
import time
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

import cv2

from .analytics import Analyzer, Event, Person, Rules, Zone
from .draw import blur_heads, draw
from .tracker import Tracker
from .video import Video

_SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY, at REAL NOT NULL, kind TEXT NOT NULL,
    zone TEXT NOT NULL, seconds REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS settings (name TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


class Monitor:
    """Stores what happened (a wait of 4 minutes ended), never pictures or identities."""

    def __init__(self, source: str, detector, path: str | Path, rules: Rules | None = None):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.executescript(_SCHEMA)
        self._lock = threading.Lock()
        self._detector = detector
        self._rules = rules or Rules()
        self._analyzer = Analyzer(self._load_zones(), self._rules)
        self._video = Video(source)
        self._picture = b""
        self._speed = 0.0
        self._changed = threading.Condition()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._video.stop()
        self._thread.join(timeout=5)

    @property
    def zones(self) -> Sequence[Zone]:
        return self._analyzer.zones

    def set_zones(self, zones: Sequence[Zone]) -> None:
        """Replace the zones. Running waits belong to the old shapes, so they start again."""
        with self._lock, self._db:
            self._db.execute(
                "INSERT OR REPLACE INTO settings VALUES ('zones', ?)",
                (json.dumps([asdict(z) for z in zones]),),
            )
            self._analyzer = Analyzer(tuple(zones), self._rules)

    def state(self) -> dict:
        with self._lock:
            return {
                **self._analyzer.summary(),
                "pictures_per_second": round(self._speed, 1),
                "error": self._video.error,
            }

    def events(self, count: int = 30) -> list[dict]:
        with self._lock:
            rows = self._db.execute(
                "SELECT at, kind, zone, seconds FROM events ORDER BY id DESC LIMIT ?", (count,)
            ).fetchall()
        return [dict(zip(("at", "kind", "zone", "seconds"), r, strict=True)) for r in rows]

    def next_picture(self, after: bytes, timeout: float = 5.0) -> bytes:
        """Wait for a picture other than `after`."""
        with self._changed:
            self._changed.wait_for(lambda: self._picture is not after, timeout)
            return self._picture

    def _run(self) -> None:
        tracker, before = Tracker(), time.monotonic()
        for now, image in self._video.frames():
            tracks = tracker.update(*self._detector(image), now)
            height, width = image.shape[:2]
            people = [
                Person(t.id, (t.box[0] + t.box[2]) / 2 / width, t.box[3] / height,
                       (t.box[3] - t.box[1]) / height)
                for t in tracks
            ]  # fmt: skip
            with self._lock:
                analyzer = self._analyzer
                self._save(analyzer.update(people, now))
                visits = {v.person: v for z in analyzer.zones for v in analyzer.waiting(z.name)}
            blur_heads(image, tracks)
            draw(image, analyzer.zones, tracks, visits, now)
            if width > 1280:
                image = cv2.resize(image, (1280, round(height * 1280 / width)))
            _, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 80])
            with self._changed:
                self._picture = encoded.tobytes()
                self._changed.notify_all()
            elapsed, before = time.monotonic() - before, time.monotonic()
            self._speed = (
                0.9 * self._speed + 0.1 / max(elapsed, 1e-3) if self._speed else 1 / elapsed
            )

    def _save(self, events: Sequence[Event]) -> None:
        if events:
            with self._db:
                self._db.executemany(
                    "INSERT INTO events (at, kind, zone, seconds) VALUES (?, ?, ?, ?)",
                    [(time.time(), e.kind, e.zone, e.seconds) for e in events],
                )

    def _load_zones(self) -> tuple[Zone, ...]:
        row = self._db.execute("SELECT value FROM settings WHERE name = 'zones'").fetchone()
        return tuple(zones_from(json.loads(row[0]))) if row else ()


def zones_from(items: Sequence[dict]) -> list[Zone]:
    return [
        Zone(z["name"], z["kind"], tuple((float(x), float(y)) for x, y in z["points"]))
        for z in items
    ]
