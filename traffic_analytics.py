"""Finite-line crossing, trajectories, and occupancy for tracked vehicles."""

from collections import Counter, deque
from dataclasses import dataclass, field
from math import dist

Point = tuple[float, float]


@dataclass(frozen=True)
class Track:
    track_id: int
    vehicle: str
    confidence: float
    box: tuple[float, float, float, float]

    @property
    def point(self) -> Point:
        left, _, right, bottom = self.box
        return (left + right) / 2, bottom


@dataclass(frozen=True)
class Crossing:
    timestamp_s: float
    track_id: int
    vehicle: str
    direction: str


@dataclass
class TrackHistory:
    last_seen: float
    last_point: Point
    last_inside: bool
    trail: deque = field(default_factory=lambda: deque(maxlen=30))
    classes: Counter = field(default_factory=Counter)
    stable: tuple[int, Point, float, float] | None = None


@dataclass
class FrameStats:
    events: list[Crossing]
    occupancy: int
    mean_motion: float | None
    congestion: str


def congestion(occupancy: int, motion: float | None) -> str:
    if occupancy == 0 or (occupancy >= 15 and motion is None):
        return "Unknown"
    if occupancy >= 15 and motion <= 60:
        return "Heavy"
    if occupancy >= 8:
        return "Moderate"
    return "Light"


class TrafficAnalytics:
    def __init__(self, line: tuple[Point, Point], band: float, max_gap: float):
        self.a, self.b = line
        self.band = band
        self.max_gap = max_gap
        self.length = dist(self.a, self.b)
        if self.length <= 0:
            raise ValueError("Counting line endpoints must differ")
        self.histories: dict[int, TrackHistory] = {}
        self.counted: set[int] = set()
        self.totals: Counter = Counter()

    def update(self, tracked_points: list[tuple[Track, bool]], time_s: float) -> FrameStats:
        cutoff = time_s - self.max_gap - 1e-9
        self.histories = {
            track_id: history for track_id, history in self.histories.items()
            if history.last_seen >= cutoff
        }
        events = []
        motions = []
        occupancy = 0
        for track, inside in tracked_points:
            point = track.point
            history = self.histories.get(track.track_id)
            if history is None:
                history = TrackHistory(time_s, point, inside)
                self.histories[track.track_id] = history
            elapsed = time_s - history.last_seen
            if inside:
                occupancy += 1
                if history.last_inside and elapsed > 0:
                    motions.append(dist(point, history.last_point) / elapsed)
                event = self.crossing(track, history, time_s)
                if event:
                    events.append(event)
            else:
                history.stable = None
            history.last_seen = time_s
            history.last_point = point
            history.last_inside = inside
            history.trail.append(point)

        mean_motion = sum(motions) / len(motions) if motions else None
        return FrameStats(events, occupancy, mean_motion, congestion(occupancy, mean_motion))

    def crossing(self, track: Track, history: TrackHistory, time_s: float) -> Crossing | None:
        history.classes[track.vehicle] += 1
        if track.track_id in self.counted:
            return None
        x, y = track.point
        ax, ay = self.a
        dx, dy = self.b[0] - ax, self.b[1] - ay
        signed_distance = (dx * (y - ay) - dy * (x - ax)) / self.length
        if abs(signed_distance) <= self.band:
            return None
        side = 1 if signed_distance > 0 else -1
        previous = history.stable
        history.stable = (side, (x, y), signed_distance, time_s)
        if previous is None or previous[0] == side:
            return None

        _, (old_x, old_y), old_distance, old_time = previous
        fraction = old_distance / (old_distance - signed_distance)
        cross_x = old_x + fraction * (x - old_x)
        cross_y = old_y + fraction * (y - old_y)
        along_line = ((cross_x - ax) * dx + (cross_y - ay) * dy) / self.length ** 2
        if not -1e-9 <= along_line <= 1 + 1e-9:
            return None
        direction = "negative to positive" if side > 0 else "positive to negative"
        vehicle = history.classes.most_common(1)[0][0]
        self.counted.add(track.track_id)
        self.totals[direction] += 1
        return Crossing(old_time + fraction * (time_s - old_time), track.track_id, vehicle, direction)


def flow_by_minute(timestamps: list[float], duration: float) -> list[dict]:
    """Include empty bins and normalize the last bin by its observed duration."""
    counts = Counter(int(timestamp // 60) for timestamp in timestamps)
    rows = []
    for minute in range(int(duration // 60) + 1):
        start = minute * 60
        interval = min(60, duration - start)
        if interval > 0:
            rows.append({
                "minute": minute,
                "crossings": counts[minute],
                "vehicles_per_minute": counts[minute] * 60 / interval,
            })
    return rows
