import pytest

from queuesight.analytics import Analyzer, Person, Rules, Zone

QUEUE = Zone("Line", "queue", ((0.0, 0.0), (0.5, 0.0), (0.5, 1.0), (0.0, 1.0)))
COUNTER = Zone("Cash 1", "counter", ((0.6, 0.0), (1.0, 0.0), (1.0, 1.0), (0.6, 1.0)))


def play(steps, rules=None, step=0.5):
    """steps(time) gives [(id, x)], or None to stop. Returns the analyzer and events."""
    analyzer, events, n = Analyzer([QUEUE, COUNTER], rules or Rules()), [], 0
    while (people := steps(n * step)) is not None:
        events += analyzer.update([Person(i, x, 0.5, 0.3) for i, x in people], n * step)
        n += 1
    return analyzer, events


def kinds(events):
    return [e.kind for e in events]


def test_zone_shapes():
    corner = Zone("L", "queue", ((0, 0), (1, 0), (1, 0.4), (0.4, 0.4), (0.4, 1), (0, 1)))
    assert corner.contains(0.2, 0.8)
    assert not corner.contains(0.8, 0.8)
    with pytest.raises(ValueError):
        Zone("x", "queue", ((0, 0), (1, 1)))


def test_wait_then_service():
    def steps(t):
        if t < 60:
            return [(1, 0.3)]
        if t < 100:
            return [(1, 0.8)]
        return [] if t < 110 else None

    analyzer, events = play(steps)
    assert kinds(events) == ["served", "finished"]
    assert events[0].seconds == pytest.approx(60, abs=1)
    assert events[1].seconds == pytest.approx(40, abs=1)
    assert analyzer.summary()["left_without_service"] == 0


def test_giving_up_is_not_service():
    analyzer, events = play(lambda t: [(1, 0.3)] if t < 30 else ([] if t < 45 else None))
    assert kinds(events) == ["left"]
    assert events[0].seconds == pytest.approx(29.5, abs=1)
    assert analyzer.summary()["served"] == 0


def test_walking_through_is_ignored():
    analyzer, events = play(lambda t: [(1, 0.3)] if t < 0.9 else ([] if t < 20 else None))
    assert events == []
    assert analyzer.summary()["in_queue"] == 0


def test_a_new_id_in_the_same_place_continues_the_wait():
    def steps(t):
        if t < 20:
            return [(1, 0.30)]
        if t < 21.5:
            return []
        return [(9, 0.33)] if t < 40 else None

    analyzer, events = play(steps)
    assert events == []
    assert analyzer.summary()["longest_wait"] == pytest.approx(39.5, abs=0.6)


def test_a_new_id_far_away_is_a_new_person():
    def steps(t):
        if t < 20:
            return [(1, 0.05)]
        return [(9, 0.45)] if t < 24 else None

    analyzer, _ = play(steps)
    assert analyzer.summary()["longest_wait"] < 24
    assert {v.person for v in analyzer.waiting("Line")} == {9}


def test_a_visit_is_never_taken_from_someone_still_visible():
    analyzer, _ = play(
        lambda t: [(1, 0.3)] if t < 10 else ([(1, 0.3), (2, 0.31)] if t < 20 else None)
    )
    starts = sorted(v.start for v in analyzer.waiting("Line"))
    assert starts == [0, 10]


def test_the_next_customer_does_not_continue_the_last_service():
    def steps(t):
        if t < 10:
            return [(1, 0.8), (2, 0.3)]
        return [(2, 0.8)] if t < 20 else ([] if t < 30 else None)

    _, events = play(steps)
    services = [e.seconds for e in events if e.kind == "finished"]
    assert services == [pytest.approx(9.5, abs=1), pytest.approx(9.5, abs=1)]


def test_walking_past_a_counter_is_not_a_service():
    analyzer, events = play(lambda t: [(1, 0.8)] if t < 3 else ([] if t < 12 else None))
    assert events == []
    assert analyzer.summary()["served"] == 0


def test_long_queue_alert_needs_time_and_does_not_flicker():
    rules = Rules(long_queue=3, long_queue_for=5)

    def steps(t):
        size = 3 if t < 20 else (2 if t < 30 else (3 if t < 32 else 0))
        return [(i, 0.1 + 0.15 * i) for i in range(size)] if t < 45 else None

    _, events = play(steps, rules)
    alerts = [e for e in events if e.kind.startswith("queue_")]
    assert kinds(alerts) == ["queue_long", "queue_ok"]
    assert alerts[0].time >= 5
    assert alerts[1].time > 32


def test_expected_wait_uses_service_time_and_busy_counters():
    def steps(t):
        if t < 5:
            return [(1, 0.3)]
        if t < 35:
            return [(1, 0.8)]
        if t < 45:
            return []
        return [(2, 0.3), (3, 0.1), (4, 0.8)] if t < 55 else None

    analyzer, _ = play(steps)
    summary = analyzer.summary()
    assert summary["counters"] == {"Cash 1": True}
    assert summary["average_service"] == pytest.approx(30, abs=1)
    assert summary["expected_wait"] == pytest.approx(3 * summary["average_service"])
