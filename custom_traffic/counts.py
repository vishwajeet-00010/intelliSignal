"""
IntelliSignal
custom_traffic/counts.py

Turning a counted junction into traffic the simulator can run.

A traffic count is the ordinary record of what a junction actually
carries: for each interval, each approach and each turning movement, how
many of each kind of vehicle went through. This reads that as a CSV and
builds the explicit vehicle list the rest of the project runs on, so a
controller can be measured against demand that was observed rather than
invented.

The file
--------
One row per (interval, approach, movement, vehicle class):

    start,end,approach,movement,vehicle,count
    08:00,08:15,north,straight,motorcycle,45
    08:00,08:15,north,straight,car,25
    08:00,08:15,north,right,motorcycle,12
    08:15,08:30,north,straight,motorcycle,52

`start` and `end` may be `HH:MM`, `HH:MM:SS`, or plain seconds from the
start of the run. The first interval's start becomes second zero.
`vehicle` is optional: without it the count is split by the fleet's own
shares. `lane` is optional too; without it the movement decides the lane,
since the kerb lane serves right turns and the centre lane left turns on
this junction.

What it does not do
-------------------
It does not invent precision it was not given. A count of 45 motorcycles
turning right between 08:00 and 08:15 says how many, not when: the
arrival times inside the interval are drawn, and `realisations` asks for
several different draws of the same counts so a controller is not tuned
to one guess. What is never drawn is the counts themselves.
"""

from __future__ import annotations

import csv
import io
import math
import os
import random
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from custom_traffic.network import (APPROACHES, LANE_SPEED_KMH,
                                    LANES_PER_APPROACH, route_edges)
from custom_traffic.workload import ResolvedLane, ResolvedWorkload, Vehicle

MOVEMENTS = ("right", "straight", "left")

#: Which lane serves a movement when the file does not say. The kerb lane
#: takes right turns and through traffic, the centre lane through traffic
#: and left turns, which is how this junction is built.
LANE_FOR_MOVEMENT = {"right": 0, "left": 1}

REQUIRED = ("start", "end", "approach", "movement", "count")


class CountFileError(ValueError):
    """The file cannot be read as a traffic count, and why."""


@dataclass
class CountRow:
    start_s: float
    end_s: float
    approach: str
    movement: str
    count: int
    vehicle: Optional[str] = None
    lane: Optional[int] = None


@dataclass
class CountSummary:
    """What was read, so it can be shown before anything is run."""

    rows: List[CountRow] = field(default_factory=list)
    duration_s: float = 0.0
    intervals: List[Tuple[float, float]] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    @property
    def total(self) -> int:
        return sum(row.count for row in self.rows)

    def by_approach(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for row in self.rows:
            out[row.approach] = out.get(row.approach, 0) + row.count
        return dict(sorted(out.items()))

    def by_movement(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for row in self.rows:
            out[row.movement] = out.get(row.movement, 0) + row.count
        return dict(sorted(out.items()))

    def by_vehicle(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for row in self.rows:
            name = row.vehicle or "(from the fleet mix)"
            out[name] = out.get(name, 0) + row.count
        return dict(sorted(out.items(), key=lambda kv: -kv[1]))

    def table(self) -> List[Dict[str, Any]]:
        return [{
            "From": _clock(row.start_s), "To": _clock(row.end_s),
            "Approach": row.approach.title(), "Movement": row.movement,
            "Vehicle": row.vehicle or "mixed",
            "Lane": "auto" if row.lane is None else row.lane,
            "Count": row.count,
        } for row in self.rows]


# ---------------------------------------------------------------------------
def _clock(seconds: float) -> str:
    seconds = int(round(seconds))
    return "{:d}:{:02d}:{:02d}".format(seconds // 3600,
                                       (seconds % 3600) // 60, seconds % 60)


def parse_time(value: str) -> float:
    """`HH:MM`, `HH:MM:SS` or seconds, as seconds."""
    text = str(value).strip()
    if not text:
        raise CountFileError("A time is missing.")
    if ":" in text:
        parts = text.split(":")
        if len(parts) > 3:
            raise CountFileError("{!r} is not a time.".format(value))
        try:
            numbers = [float(part) for part in parts]
        except ValueError:
            raise CountFileError("{!r} is not a time.".format(value))
        while len(numbers) < 3:
            numbers.append(0.0)
        return numbers[0] * 3600 + numbers[1] * 60 + numbers[2]
    try:
        return float(text)
    except ValueError:
        raise CountFileError("{!r} is not a time or a number of seconds."
                             .format(value))


def _norm(value: str) -> str:
    return str(value or "").strip().lower()


def read_counts(text: str, traffic_model: str = "indian_urban"
                ) -> CountSummary:
    """Read a count file. Raises `CountFileError` with what is wrong."""
    from custom_traffic.fleet import get_fleet

    stream = csv.DictReader(io.StringIO(text))
    if stream.fieldnames is None:
        raise CountFileError("The file is empty.")
    headers = {_norm(name): name for name in stream.fieldnames}
    missing = [name for name in REQUIRED if name not in headers]
    if missing:
        raise CountFileError(
            "These columns are missing: {}. The file needs {}, and may also "
            "have 'vehicle' and 'lane'.".format(", ".join(missing),
                                                ", ".join(REQUIRED)))

    known = {v.name for v in get_fleet(traffic_model)}
    summary = CountSummary()
    seen_intervals: List[Tuple[float, float]] = []
    earliest: Optional[float] = None

    for number, raw in enumerate(stream, start=2):
        def cell(name: str) -> str:
            return str(raw.get(headers[name], "") or "").strip() \
                if name in headers else ""

        if not any(cell(name) for name in REQUIRED):
            continue                                   # a blank line

        try:
            start = parse_time(cell("start"))
            end = parse_time(cell("end"))
        except CountFileError as error:
            raise CountFileError("Row {}: {}".format(number, error))
        if end <= start:
            raise CountFileError(
                "Row {}: the interval ends at or before it starts "
                "({} to {}).".format(number, cell("start"), cell("end")))

        approach = _norm(cell("approach"))
        if approach not in APPROACHES:
            raise CountFileError(
                "Row {}: {!r} is not an approach. Use {}.".format(
                    number, cell("approach"), ", ".join(APPROACHES)))

        movement = _norm(cell("movement"))
        movement = {"thru": "straight", "through": "straight",
                    "s": "straight", "r": "right", "l": "left"}.get(
                        movement, movement)
        if movement not in MOVEMENTS:
            raise CountFileError(
                "Row {}: {!r} is not a movement. Use {}.".format(
                    number, cell("movement"), ", ".join(MOVEMENTS)))

        try:
            count = int(float(cell("count")))
        except ValueError:
            raise CountFileError(
                "Row {}: {!r} is not a vehicle count.".format(
                    number, cell("count")))
        if count < 0:
            raise CountFileError("Row {}: a count cannot be negative."
                                 .format(number))
        if count == 0:
            continue

        vehicle = _norm(cell("vehicle")) or None
        if vehicle is not None and vehicle not in known:
            raise CountFileError(
                "Row {}: {!r} is not a vehicle class. Use one of {}, or "
                "leave the column out to split the count by the fleet's own "
                "shares.".format(number, cell("vehicle"),
                                 ", ".join(sorted(known))))

        lane: Optional[int] = None
        if cell("lane"):
            try:
                lane = int(float(cell("lane")))
            except ValueError:
                raise CountFileError("Row {}: {!r} is not a lane number."
                                     .format(number, cell("lane")))
            if not 0 <= lane < LANES_PER_APPROACH:
                raise CountFileError(
                    "Row {}: lane {} does not exist; this junction has lanes "
                    "0 and 1.".format(number, lane))
            if movement in LANE_FOR_MOVEMENT and \
                    lane != LANE_FOR_MOVEMENT[movement]:
                summary.warnings.append(
                    "Row {}: a {} turn was recorded on lane {}, which does "
                    "not serve it on this junction. It was moved to lane {}."
                    .format(number, movement, lane,
                            LANE_FOR_MOVEMENT[movement]))
                lane = LANE_FOR_MOVEMENT[movement]

        earliest = start if earliest is None else min(earliest, start)
        summary.rows.append(CountRow(start, end, approach, movement, count,
                                     vehicle, lane))
        if (start, end) not in seen_intervals:
            seen_intervals.append((start, end))

    if not summary.rows:
        raise CountFileError("The file has no counts in it.")

    base = earliest or 0.0
    for row in summary.rows:
        row.start_s -= base
        row.end_s -= base
    summary.intervals = sorted({(r.start_s, r.end_s) for r in summary.rows})
    summary.duration_s = max(row.end_s for row in summary.rows)
    return summary


def read_count_file(path: str, traffic_model: str = "indian_urban"
                    ) -> CountSummary:
    with io.open(path, "r", encoding="utf-8-sig") as handle:
        return read_counts(handle.read(), traffic_model)


# ---------------------------------------------------------------------------
def to_workload(summary: CountSummary, name: str = "counted",
                seed: int = 1, base_scenario: str = "indian_arterial",
                traffic_model: str = "indian_urban",
                duration_s: Optional[float] = None) -> ResolvedWorkload:
    """Build one realisation of the counted demand.

    The counts are exact. Only the arrival times inside each interval,
    and the split of a mixed count into vehicle classes, are drawn - and
    both from `seed`, so the same seed gives the same traffic and a
    different seed gives another equally valid reading of the same
    counts.
    """
    from custom_traffic.fleet import get_fleet
    from utils.config_loader import load_config

    config = load_config(base_scenario)
    step = float(config["simulation"]["step_length"])
    duration = float(duration_s or summary.duration_s)
    fleet = get_fleet(traffic_model)
    names = [v.name for v in fleet]
    weights = [v.share for v in fleet]
    rng = random.Random(int(seed) * 7919 + 13)

    vehicles: List[Vehicle] = []
    per_lane: Dict[Tuple[str, int], Dict[str, int]] = {}
    counter = 0
    for row in sorted(summary.rows,
                      key=lambda r: (r.start_s, r.approach, r.movement)):
        lane = row.lane
        if lane is None:
            lane = LANE_FOR_MOVEMENT.get(row.movement,
                                         rng.randint(0, LANES_PER_APPROACH - 1))
        bucket = per_lane.setdefault((row.approach, lane),
                                     {m: 0 for m in MOVEMENTS})
        bucket[row.movement] += row.count
        span = max(row.end_s - row.start_s, step)
        # The simulator moves in whole steps, so a drawn arrival has to be
        # put on one - and rounding to the nearest can push a vehicle
        # drawn at 59.7 s onto 60.0 s, which is the next interval. A
        # vehicle counted between 08:00 and 08:15 must be simulated
        # between 08:00 and 08:15, or the count has been altered on the
        # way in. These are the first and last steps inside this row's
        # own interval.
        first = math.ceil(row.start_s / step) * step
        last = (math.ceil(row.end_s / step) - 1) * step
        last = min(max(last, first), duration - step)
        for _ in range(row.count):
            moment = row.start_s + rng.random() * span
            moment = min(max(round(moment / step) * step, first), last)
            klass = row.vehicle or rng.choices(names, weights=weights)[0]
            counter += 1
            vehicles.append(Vehicle(
                vehicle_id="{}{}_{:05d}".format(row.approach[0].upper(),
                                                lane, counter),
                approach=row.approach, lane=lane, movement=row.movement,
                depart=round(max(moment, 0.0), 2),
                speed_kmh=float(LANE_SPEED_KMH),
                vehicle_class=klass))

    vehicles.sort(key=lambda v: (v.depart, v.vehicle_id))

    lanes: List[ResolvedLane] = []
    for approach in APPROACHES:
        for index in range(LANES_PER_APPROACH):
            turns = per_lane.get((approach, index),
                                 {m: 0 for m in MOVEMENTS})
            total = sum(turns.values())
            lanes.append(ResolvedLane(
                approach=approach, lane=index, enabled=total > 0,
                count=total, window_start_s=0.0, window_end_s=duration,
                speed_kmh=float(LANE_SPEED_KMH),
                turns={m: turns.get(m, 0)
                       for m in _movements_for(index)},
                provenance={"count": "user", "window": "user",
                            "speed": "auto", "turns": "user"}))

    return ResolvedWorkload(
        name=name, base_scenario=base_scenario, duration_s=duration,
        step_length=step, seed=int(seed), lanes=lanes, vehicles=vehicles,
        signal={k: float(v) for k, v in config["signal"].items()},
        vehicle_type={
            "max_speed": float(config["vehicle"]["max_speed"]),
            "accel": float(config["vehicle"]["accel"]),
            "decel": float(config["vehicle"]["decel"]),
            "length": float(config["vehicle"]["length"]),
            "min_gap": float(config["vehicle"]["min_gap"]),
            "sigma": float(config["vehicle"]["sigma"]),
        },
        traffic_model=traffic_model,
        notes=["Built from a traffic count of {} vehicles over {:.0f} s."
               .format(summary.total, duration)] + list(summary.warnings))


def _movements_for(lane: int) -> Sequence[str]:
    return ("right", "straight") if lane == 0 else ("straight", "left")


def realisations(summary: CountSummary, count: int = 3, name: str = "counted",
                 seed: int = 1, **kwargs) -> List[ResolvedWorkload]:
    """Several readings of the same counts, differing only in arrival times.

    A fifteen-minute count says how many, not when. Measuring a
    controller on one guess at the arrival order tells you how it does on
    that guess; measuring it on several tells you something about the
    count.
    """
    return [to_workload(summary, name="{}_{}".format(name, index + 1),
                        seed=int(seed) + index * 101, **kwargs)
            for index in range(max(int(count), 1))]


# ---------------------------------------------------------------------------
EXAMPLE = """start,end,approach,movement,vehicle,count
08:00,08:15,north,straight,motorcycle,45
08:00,08:15,north,straight,car,25
08:00,08:15,north,straight,auto,5
08:00,08:15,north,straight,bus,5
08:00,08:15,north,right,motorcycle,18
08:00,08:15,north,left,car,8
08:00,08:15,south,straight,motorcycle,40
08:00,08:15,south,straight,car,22
08:00,08:15,east,straight,motorcycle,30
08:00,08:15,east,right,car,10
08:00,08:15,west,straight,motorcycle,28
08:00,08:15,west,left,car,9
08:15,08:30,north,straight,motorcycle,52
08:15,08:30,north,straight,car,30
08:15,08:30,south,straight,motorcycle,46
08:15,08:30,east,straight,motorcycle,33
08:15,08:30,west,straight,motorcycle,31
"""
