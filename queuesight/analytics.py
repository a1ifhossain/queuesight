"""Turn moving boxes into waiting times.

A tracker loses people: someone walks in front, the id changes, and one ten-minute wait
becomes three short ones. Everything here works with visits, which survive short losses and
can be handed from a lost track to the new track that appears in the same place.
"""

from collections import deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Zone:
    name: str
    kind: str  # "queue" or "counter"
    points: tuple[tuple[float, float], ...]  # corners as fractions of width and height

    def __post_init__(self):
        if self.kind not in ("queue", "counter"):
            raise ValueError(f"unknown kind of zone: {self.kind}")
        if len(self.points) < 3:
            raise ValueError("a zone needs at least three corners")

    def contains(self, x: float, y: float) -> bool:
        """Ray casting: a point is inside if a line to the right crosses the edge oddly."""
        inside = False
        for (x1, y1), (x2, y2) in zip(self.points, (*self.points[1:], self.points[0]), strict=True):
            if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
                inside = not inside
        return inside


@dataclass(frozen=True)
class Person:
    """One tracked person in one frame. The position is where the feet touch the floor."""

    id: int
    x: float
    y: float
    height: float  # as a fraction of the frame, used to judge distance on the floor


@dataclass(frozen=True)
class Rules:
    enter_after: float = 1.0  # seconds inside before a visit counts; ignores passers-by
    leave_after: float = 2.0  # seconds outside or unseen before a visit ends
    handover: float = 3.0  # how long a lost person's visit waits for a new track
    handover_distance: float = 0.6  # in body heights
    min_service: float = 5.0  # shorter stays at a counter are people walking past
    served_within: float = 8.0  # seconds from queue to counter that still count as served
    long_queue: int = 6
    long_queue_for: float = 10.0  # seconds before the alert, so that it does not flicker


@dataclass
class Visit:
    zone: Zone
    person: int
    start: float
    last_inside: float
    x: float
    y: float
    height: float
    confirmed: bool = False


@dataclass(frozen=True)
class Event:
    time: float
    kind: str  # "served", "left", "finished", "queue_long" or "queue_ok"
    zone: str
    seconds: float = 0.0
    person: int = 0


@dataclass
class _Waited:
    visit: Visit
    ended: float


@dataclass
class Analyzer:
    zones: Sequence[Zone]
    rules: Rules = field(default_factory=Rules)

    def __post_init__(self):
        self._visits: list[Visit] = []
        self._waited: list[_Waited] = []  # left the queue, not yet seen at a counter
        self._waits: deque[tuple[float, float]] = deque(maxlen=500)
        self._services: deque[tuple[float, float]] = deque(maxlen=500)
        self._left = 0
        self._long_since: dict[str, float] = {}
        self._alerts: set[str] = set()
        self._time = 0.0
        self._first_seen: dict[int, float] = {}

    def update(self, people: Iterable[Person], time: float) -> list[Event]:
        self._time = time
        people = list(people)
        seen = {p.id for p in people}
        for person in people:
            self._first_seen.setdefault(person.id, time)
        for zone in self.zones:
            for person in people:
                if zone.contains(person.x, person.y):
                    self._stand(zone, person, seen, time)
        events = [*self._close(seen, time), *self._watch(time)]
        # Forget people who are gone, or a camera running for weeks would fill the memory.
        known = seen | {v.person for v in self._visits}
        self._first_seen = {i: t for i, t in self._first_seen.items() if i in known}
        return events

    def waiting(self, zone: str) -> list[Visit]:
        return [v for v in self._visits if v.zone.name == zone and v.confirmed]

    def summary(self) -> dict:
        queues = [z for z in self.zones if z.kind == "queue"]
        counters = [z for z in self.zones if z.kind == "counter"]
        busy = [z.name for z in counters if self.waiting(z.name)]
        in_queue = [v for z in queues for v in self.waiting(z.name)]
        service = _mean(s for _, s in self._services)
        return {
            "time": self._time,
            "in_queue": len(in_queue),
            "longest_wait": max((self._time - v.start for v in in_queue), default=0.0),
            "average_wait": _mean(s for _, s in self._waits),
            "average_service": service,
            "served": len(self._services),
            "left_without_service": self._left,
            "counters": {z.name: z.name in busy for z in counters},
            # What the next customer can expect: people ahead, shared between busy counters.
            "expected_wait": service * (len(in_queue) + 1) / max(len(busy), 1) if service else None,
            "alerts": sorted(self._alerts),
        }

    def _stand(self, zone: Zone, person: Person, seen: set[int], time: float) -> None:
        visit = next(
            (v for v in self._visits if v.zone is zone and v.person == person.id), None
        ) or self._inherit(zone, person, seen, time)
        if visit is None:
            visit = Visit(zone, person.id, time, time, person.x, person.y, person.height)
            self._visits.append(visit)
        visit.last_inside = time
        visit.x, visit.y, visit.height = person.x, person.y, person.height
        if time - visit.start >= self.rules.enter_after:
            visit.confirmed = True

    def _inherit(self, zone: Zone, person: Person, seen: set[int], time: float) -> Visit | None:
        """Give a lost person's visit to a new track that starts where they stood.

        The next customer also steps into the place of the last one. They were already seen
        in the queue, so only a track that has just appeared may inherit.
        """
        if time - self._first_seen[person.id] > self.rules.enter_after:
            return None

        def distance(v: Visit) -> float:
            return float(np.hypot(v.x - person.x, v.y - person.y)) / max(v.height, 1e-6)

        lost = [
            v
            for v in self._visits
            if v.zone is zone
            and v.person not in seen
            and time - v.last_inside <= self.rules.handover
            and distance(v) <= self.rules.handover_distance
        ]
        if not lost:
            return None
        visit = min(lost, key=distance)
        visit.person = person.id
        return visit

    def _close(self, seen: set[int], time: float) -> list[Event]:
        events, open_visits = [], []
        for visit in self._visits:
            # Someone who walked out is gone; someone unseen may only be hidden.
            limit = self.rules.leave_after if visit.person in seen else self.rules.handover
            if time - visit.last_inside <= limit:
                open_visits.append(visit)
            elif visit.confirmed and visit.zone.kind == "queue":
                self._waited.append(_Waited(visit, visit.last_inside))
            elif visit.confirmed:
                seconds = visit.last_inside - visit.start
                if seconds >= self.rules.min_service:
                    self._services.append((visit.last_inside, seconds))
                    events.append(Event(time, "finished", visit.zone.name, seconds, visit.person))
        self._visits = open_visits

        # A wait ends when the same person is confirmed at a counter.
        at_counter = {v.person: v for v in open_visits if v.zone.kind == "counter" and v.confirmed}
        for visit in [v for v in self._visits if v.zone.kind == "queue" and v.confirmed]:
            counter = at_counter.get(visit.person)
            if counter and counter.start >= visit.start and time > visit.last_inside:
                self._visits.remove(visit)
                events.append(self._served(visit, counter.start, time))
        still = []
        for waited in self._waited:
            counter = at_counter.get(waited.visit.person)
            if counter and counter.start >= waited.visit.start:
                events.append(self._served(waited.visit, counter.start, time))
            elif time - waited.ended > self.rules.served_within:
                self._left += 1
                seconds = waited.ended - waited.visit.start
                name = waited.visit.zone.name
                events.append(Event(time, "left", name, seconds, waited.visit.person))
            else:
                still.append(waited)
        self._waited = still
        return events

    def _served(self, visit: Visit, until: float, time: float) -> Event:
        seconds = max(until, visit.last_inside) - visit.start
        self._waits.append((time, seconds))
        return Event(time, "served", visit.zone.name, seconds, visit.person)

    def _watch(self, time: float) -> list[Event]:
        events = []
        for zone in (z for z in self.zones if z.kind == "queue"):
            count, name = len(self.waiting(zone.name)), zone.name
            if count >= self.rules.long_queue:
                since = self._long_since.setdefault(name, time)
                if name not in self._alerts and time - since >= self.rules.long_queue_for:
                    self._alerts.add(name)
                    events.append(Event(time, "queue_long", name))
            else:
                self._long_since.pop(name, None)
                # One person fewer is not relief yet; clearing at the limit would flicker.
                if name in self._alerts and count < self.rules.long_queue - 1:
                    self._alerts.remove(name)
                    events.append(Event(time, "queue_ok", name))
        return events


def _mean(values: Iterable[float]) -> float:
    values = list(values)
    return float(np.mean(values)) if values else 0.0
