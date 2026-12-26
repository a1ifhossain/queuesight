"""Read a camera or a file at the pace of real time."""

import threading
import time
from collections.abc import Iterator

import cv2
import numpy as np

RESTART_GAP = 15.0  # seconds; longer than any rule keeps a lost person


class Video:
    """Always hands out the newest picture.

    Detection is slower than a camera. If every picture were queued, the dashboard would
    fall further behind each minute, so pictures nobody had time for are dropped.
    """

    def __init__(self, source: str, loop: bool = True):
        self._source = int(source) if source.isdigit() else source
        self._is_file = isinstance(self._source, str) and "://" not in self._source
        self._loop = loop and self._is_file
        self._ready = threading.Condition()
        self._latest: tuple[float, np.ndarray] | None = None
        self._stopped = False
        self.error = ""

    def frames(self) -> Iterator[tuple[float, np.ndarray]]:
        """Yield (seconds since the start, picture) until stopped or a file ends."""
        reader = threading.Thread(target=self._read, daemon=True)
        reader.start()
        while True:
            with self._ready:
                self._ready.wait_for(lambda: self._latest is not None or self._stopped, timeout=1)
                if self._latest is None:
                    if self._stopped:
                        return
                    continue
                item, self._latest = self._latest, None
            yield item

    def stop(self) -> None:
        with self._ready:
            self._stopped = True
            self._ready.notify_all()

    def _read(self) -> None:
        start, wait = time.monotonic(), 1.0
        while not self._stopped:
            capture = cv2.VideoCapture(self._source)
            if capture.isOpened():
                self.error, wait = "", 1.0
                self._play(capture, start)
                # A file that starts again shows other people. Moving the clock ahead ends
                # every open visit, so nobody "waits" across the cut.
                start -= RESTART_GAP
            else:
                self.error = "The video source cannot be opened."
            capture.release()
            if self._is_file and not self._loop:
                self.stop()
            elif not self._is_file and not self._stopped:
                # Cameras drop out; try again, more slowly each time.
                self.error = self.error or "The camera stopped sending pictures."
                time.sleep(wait)
                wait = min(wait * 2, 30.0)
            elif self.error:
                self.stop()

    def _play(self, capture: cv2.VideoCapture, start: float) -> None:
        fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
        opened, number = time.monotonic(), 0
        while not self._stopped:
            ok, image = capture.read()
            if not ok:
                return
            if self._is_file:
                delay = opened + number / fps - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
            number += 1
            with self._ready:
                self._latest = (time.monotonic() - start, image)
                self._ready.notify_all()
