"""
IntelliSignal
training/workload_library.py

The traffic a controller is trained, selected and finally judged on.

Why this exists
---------------
Every model before 24 Nov 2026 was trained on exactly two demand
patterns - `moderate` and `heavy` - both balanced, both steady for the
whole run. A custom workload is nothing like either, and the measured
consequence was severe: on 528 vehicles concentrated on two of the eight
lanes, the moderate model's observation pinned at its clipping limit in
up to 93 % of decisions and it emitted the shortest green on its menu 88 %
of the time.

A controller cannot be expected to generalise to traffic it has never
been shown. This module builds that variety:

    balanced        even demand on all four approaches
    directional     one axis much busier than the other
    lane_skew       one lane of an approach much busier than its partner
    burst           a quiet run with a heavy pulse in the middle
    ramp            demand that builds through the run
    turn_heavy      an unusual turning split
    light/heavy     the same shapes at different intensities

Three disjoint splits
---------------------
    train       what the agent sees while learning
    validation  what `best.pt` is chosen on
    test        what the final number is reported on, touched once

The three use different workload seeds AND different SUMO seeds, so a
model cannot be selected on the traffic it was fitted to, nor reported on
the traffic it was selected on.
"""

from __future__ import annotations

import os
import random
import sys
from typing import Dict, List, Optional, Tuple

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from custom_traffic.network import APPROACHES, LANES_PER_APPROACH
from custom_traffic.resolver import resolve
from custom_traffic.spec import CustomSpec, LaneInput
from custom_traffic.workload import ResolvedWorkload

#: Workload-seed bases. Disjoint per split, and - since 1 Dec 2026 - the
#: seed genuinely changes the traffic. It did not before: `build` stated
#: every count, window and turn explicitly, departures were spread evenly
#: and vehicle classes assigned by largest remainder, so the resolver had
#: nothing left to draw. The seed reached the identifier and nothing else,
#: and all twelve validation and test workloads were byte-identical
#: schedules to training workloads with a different SUMO seed. See
#: `_draw_demand`, `_scatter_departures` and `_resample_fleet` below, and
#: `ResolvedWorkload.schedule_id`, which makes that failure visible.
SEED_BASE = {"train": 11000, "validation": 22000, "test": 33000}

#: SUMO seeds, also disjoint per split.
SUMO_SEED_BASE = {"train": 8000, "validation": 7000, "test": 6100}

#: How many distinct workloads each split holds. Training covers every
#: shape at every intensity; validation and test take a rotated subset so
#: a split is never a prefix of another.
SPLIT_SIZE = {"train": 18, "validation": 6, "test": 6}

#: Where each split starts in the (shape, intensity) enumeration, and how
#: far it strides. The pairs are ordered intensity-major, so a contiguous
#: block of six would be all one intensity; striding by three gives
#: validation and test two workloads at each of light, moderate and heavy,
#: with no pair shared between them.
SPLIT_WALK = {"train": (0, 1), "validation": (1, 3), "test": (2, 3)}

SHAPES = ("balanced", "directional", "lane_skew", "burst", "ramp",
          "turn_heavy")

#: The stricter benchmark: whole demand PATTERNS reserved, not just
#: different draws of the same ones. A model trained under this split has
#: never seen a ramping profile or an unusual turning split in any form,
#: so its validation and test scores measure transfer to a kind of
#: traffic rather than to another sample of a familiar kind.
#:
#: It is not the default, because a score only means that if the model was
#: trained under it. `split(name, holdout=True)` selects it; pass
#: `--holdout` to `training/train_profile_dqn.py` and to
#: `evaluation/select_profile_model.py` together, or not at all.
HOLDOUT_SHAPES = {
    "train": ("balanced", "directional", "lane_skew", "burst"),
    "validation": ("ramp",),
    "test": ("turn_heavy",),
}

#: How many different draws of each (shape, intensity) a holdout split
#: takes, so six workloads come out of one or two reserved shapes.
HOLDOUT_DRAWS = {"train": 2, "validation": 2, "test": 2}

#: Vehicles per hour per approach, before any shaping.
#:
#: Calibrated against the Indian fleet's real capacity. With startup lost
#: time and safe headways this junction serves about 93 % of 700 veh/h per
#: approach and saturates above roughly 900, so "heavy" sits just inside
#: the serviceable range rather than beyond it - an oversaturated training
#: set teaches a controller nothing except that it cannot win.
INTENSITY = {"light": 280.0, "moderate": 480.0, "heavy": 700.0}

#: The scenario every generated workload inherits its fleet, clearance and
#: step length from. `indian_arterial` carries the mixed fleet with real
#: startup delay; `moderate` and `heavy` keep the single generic car and
#: are left alone so their recorded results still reproduce.
BASE_SCENARIO = "indian_arterial"


# ---------------------------------------------------------------------------
def _lane(spec: CustomSpec, approach: str, index: int, count: int,
          window: Tuple[float, float] = None, speed: float = None,
          turns: Dict[str, float] = None, mode: str = "counts") -> None:
    entry = spec.lane(approach, index)
    entry.enabled = True
    entry.count = int(max(count, 0))
    if window:
        entry.window_start_s, entry.window_end_s = float(window[0]), float(window[1])
    if speed is not None:
        entry.speed_kmh = float(speed)
    if turns:
        entry.turns_mode = mode
        entry.turns = dict(turns)


def _per_lane(vph: float, duration: float) -> int:
    return int(round(vph * duration / 3600.0 / LANES_PER_APPROACH))


# ---------------------------------------------------------------------------
# One demand realisation, drawn from the seed
# ---------------------------------------------------------------------------
def _rng(seed: int, key: str) -> random.Random:
    """A generator that depends on the seed and what it is drawing."""
    mixed = (int(seed) * 2654435761) ^ (sum(ord(c) * (i + 11)
                                            for i, c in enumerate(key)) << 7)
    return random.Random(mixed & 0x7FFFFFFF)


def _draw_demand(base: float, seed: int) -> Dict[str, float]:
    """How busy this particular realisation is, by approach.

    A fifteen-minute count is a sample, not a constant: the same junction
    at the same hour on two days differs by a good deal more than the
    simulator's own randomness. Drawing it is what makes two workloads of
    the same shape and intensity genuinely different traffic.
    """
    rng = _rng(seed, "demand")
    overall = rng.uniform(0.85, 1.15)
    return {approach: base * overall * rng.uniform(0.88, 1.12)
            for approach in APPROACHES}


def _draw_turns(seed: int, approach: str, lane: int) -> Dict[str, float]:
    """The turning split for one lane, as percentages.

    Kerb lane: mostly right and straight. Centre lane: mostly straight
    and left. The proportions move between realisations because drivers
    do, and a controller that has only ever seen one split has not been
    asked the question.
    """
    rng = _rng(seed, "turns_{}_{}".format(approach, lane))
    if lane == 0:
        right = rng.uniform(18.0, 42.0)
        return {"right": round(right, 1),
                "straight": round(100.0 - right, 1)}
    left = rng.uniform(15.0, 38.0)
    return {"left": round(left, 1), "straight": round(100.0 - left, 1)}


def _scatter_departures(workload: ResolvedWorkload, seed: int
                        ) -> ResolvedWorkload:
    """Replace evenly spaced departures with a drawn arrival process.

    Even spacing is the right promise for the Custom Traffic form - you
    typed two hundred vehicles over half an hour and that is what runs -
    but as a benchmark it is both unrealistic and, worse, identical for
    every seed. Real arrivals clump. Gaps are drawn from an exponential
    distribution with the same mean, which is the usual model for
    uncoordinated arrivals, then scaled back onto the lane's own window
    so the count, the window and the demand profile are all unchanged.
    """
    from collections import defaultdict

    by_lane = defaultdict(list)
    for vehicle in workload.vehicles:
        by_lane[(vehicle.approach, vehicle.lane)].append(vehicle)

    step = float(workload.step_length)
    for (approach, lane), vehicles in by_lane.items():
        rng = _rng(seed, "arrivals_{}_{}".format(approach, lane))
        vehicles.sort(key=lambda v: v.depart)
        start = min(v.depart for v in vehicles)
        end = max(v.depart for v in vehicles)
        span = end - start
        if span <= 0 or len(vehicles) < 2:
            continue
        gaps = [rng.expovariate(1.0) for _ in vehicles[1:]]
        total = sum(gaps)
        if total <= 0:
            continue
        offsets = [0.0]
        for gap in gaps:
            offsets.append(offsets[-1] + gap)
        scale = span / offsets[-1]
        for vehicle, offset in zip(vehicles, offsets):
            moment = start + offset * scale
            vehicle.depart = round(round(moment / step) * step, 2)

    workload.vehicles.sort(key=lambda v: (v.depart, v.vehicle_id))
    return workload


def _resample_fleet(workload: ResolvedWorkload, seed: int
                    ) -> ResolvedWorkload:
    """Draw each vehicle's class instead of splitting by exact share.

    62 % two-wheelers is a population mean. A particular quarter of an
    hour has whatever it has, and a controller should not be able to rely
    on the mix being the same every time.
    """
    from custom_traffic.fleet import get_fleet

    fleet = get_fleet(workload.traffic_model)
    if len(fleet) < 2:
        return workload
    names = [v.name for v in fleet]
    weights = [v.share for v in fleet]
    rng = _rng(seed, "fleet")
    for vehicle in workload.vehicles:
        vehicle.vehicle_class = rng.choices(names, weights=weights)[0]
    return workload


# ---------------------------------------------------------------------------
def build(shape: str, intensity: str, duration_s: float, seed: int,
          vary: bool = True) -> ResolvedWorkload:
    """One workload of a given shape and intensity.

    With `vary` the seed draws the demand level, the turning splits, the
    arrival times and the vehicle mix, so two workloads of the same shape
    and intensity are different traffic. Without it the old fixed
    realisation is produced, which is what the pre-1-Dec-2026 results
    were measured on.
    """
    base = INTENSITY[intensity]
    if vary:
        return _build_varied(shape, intensity, duration_s, seed, base)
    return _build_fixed(shape, intensity, duration_s, seed, base)

# ---------------------------------------------------------------------------
def _build_varied(shape: str, intensity: str, duration_s: float, seed: int,
                  base: float) -> ResolvedWorkload:
    """One drawn realisation of a shape at an intensity."""
    demand = _draw_demand(base, seed)
    spec = CustomSpec(name="{}_{}".format(shape, intensity),
                      base_scenario=BASE_SCENARIO,
                      duration_s=float(duration_s), seed=int(seed),
                      lanes=[LaneInput(approach=a, lane=l)
                             for a in APPROACHES
                             for l in range(LANES_PER_APPROACH)])
    full = (0.0, float(duration_s))
    rng = _rng(seed, "shape_" + shape)

    def lane_count(approach: str, factor: float = 1.0) -> int:
        return max(int(round(_per_lane(demand[approach], duration_s) * factor)), 0)

    def put(approach: str, index: int, count: int,
            window: Tuple[float, float] = None) -> None:
        _lane(spec, approach, index, count, window or full,
              turns=_draw_turns(seed, approach, index), mode="percent")

    if shape == "balanced":
        for approach in APPROACHES:
            for index in range(LANES_PER_APPROACH):
                put(approach, index, lane_count(approach))

    elif shape == "directional":
        heavy = rng.uniform(1.3, 1.8)
        light = rng.uniform(0.35, 0.65)
        for approach in APPROACHES:
            factor = heavy if approach in ("north", "south") else light
            for index in range(LANES_PER_APPROACH):
                put(approach, index, lane_count(approach, factor))

    elif shape == "lane_skew":
        skew = rng.uniform(1.5, 1.9)
        for approach in APPROACHES:
            put(approach, 0, lane_count(approach, skew))
            put(approach, 1, lane_count(approach, 2.0 - skew))

    elif shape == "burst":
        start = rng.uniform(0.2, 0.45) * duration_s
        length = rng.uniform(0.25, 0.4) * duration_s
        quiet = rng.uniform(0.4, 0.6)
        surge = rng.uniform(1.2, 1.7)
        axis = rng.choice((("east", "west"), ("north", "south")))
        for approach in APPROACHES:
            for index in range(LANES_PER_APPROACH):
                put(approach, index, lane_count(approach, quiet))
        for approach in axis:
            put(approach, 0, lane_count(approach, surge),
                (round(start, 1), round(min(start + length, duration_s), 1)))

    elif shape == "ramp":
        turn = rng.uniform(0.4, 0.6) * duration_s
        early = rng.uniform(0.3, 0.5)
        late = rng.uniform(0.9, 1.3)
        for approach in APPROACHES:
            for index in range(LANES_PER_APPROACH):
                put(approach, index, lane_count(approach, early),
                    (0.0, round(turn, 1)))
        for approach in APPROACHES:
            put(approach, 0, lane_count(approach, late),
                (round(turn, 1), float(duration_s)))

    elif shape == "turn_heavy":
        for approach in APPROACHES:
            right = rng.uniform(55.0, 80.0)
            left = rng.uniform(55.0, 80.0)
            _lane(spec, approach, 0, lane_count(approach), full,
                  turns={"right": round(right, 1),
                         "straight": round(100.0 - right, 1)},
                  mode="percent")
            _lane(spec, approach, 1, lane_count(approach), full,
                  turns={"left": round(left, 1),
                         "straight": round(100.0 - left, 1)},
                  mode="percent")
    else:
        raise ValueError("Unknown shape {!r}. Use one of {}.".format(
            shape, ", ".join(SHAPES)))

    resolution = resolve(spec)
    if resolution.workload is None:
        raise ValueError("{}/{} did not resolve: {}".format(
            shape, intensity, "; ".join(str(i) for i in resolution.errors)))
    workload = _scatter_departures(resolution.workload, seed)
    return _resample_fleet(workload, seed)


# ---------------------------------------------------------------------------
def _build_fixed(shape: str, intensity: str, duration_s: float, seed: int,
                 base: float) -> ResolvedWorkload:
    """The pre-1-Dec-2026 realisation: one fixed schedule per shape.

    Kept so the earlier results can be reproduced exactly, and so a
    test can show that its seed changed nothing. Not used by `split`.
    """
    spec = CustomSpec(name="{}_{}".format(shape, intensity),
                      base_scenario=BASE_SCENARIO,
                      duration_s=float(duration_s), seed=int(seed),
                      lanes=[LaneInput(approach=a, lane=l)
                             for a in APPROACHES
                             for l in range(LANES_PER_APPROACH)])
    full = (0.0, float(duration_s))
    n = _per_lane(base, duration_s)
    if shape == "balanced":
        for approach in APPROACHES:
            for index in range(LANES_PER_APPROACH):
                _lane(spec, approach, index, n, full)
    elif shape == "directional":
        # One axis carries roughly three times the other.
        for approach in APPROACHES:
            heavy_axis = approach in ("north", "south")
            count = int(n * (1.5 if heavy_axis else 0.5))
            for index in range(LANES_PER_APPROACH):
                _lane(spec, approach, index, count, full)
    elif shape == "lane_skew":
        # The kerb-side lane of each approach carries most of the demand,
        # which the per-direction totals in the observation cannot see.
        for approach in APPROACHES:
            _lane(spec, approach, 0, int(n * 1.7), full)
            _lane(spec, approach, 1, int(n * 0.3), full)
    elif shape == "burst":
        # Quiet, then a pulse through the middle third on one axis.
        third = duration_s / 3.0
        for approach in APPROACHES:
            for index in range(LANES_PER_APPROACH):
                _lane(spec, approach, index, int(n * 0.5), full)
        for approach in ("east", "west"):
            _lane(spec, approach, 0, int(n * 1.4), (third, 2 * third))
    elif shape == "ramp":
        # Demand arrives in the second half only, so the controller meets
        # a rising load rather than a steady one.
        half = duration_s / 2.0
        for approach in APPROACHES:
            for index in range(LANES_PER_APPROACH):
                _lane(spec, approach, index, int(n * 0.4), (0.0, half))
        for approach in APPROACHES:
            _lane(spec, approach, 0, int(n * 1.1), (half, duration_s))
    elif shape == "turn_heavy":
        # Unusual turning splits: the kerb lane mostly turns right, the
        # centre lane mostly turns left.
        for approach in APPROACHES:
            _lane(spec, approach, 0, n, full,
                  turns={"right": 70.0}, mode="percent")
            _lane(spec, approach, 1, n, full,
                  turns={"left": 70.0}, mode="percent")
    else:
        raise ValueError("Unknown shape {!r}. Use one of {}.".format(
            shape, ", ".join(SHAPES)))
    resolution = resolve(spec)
    if resolution.workload is None:
        raise ValueError("{}/{} did not resolve: {}".format(
            shape, intensity, "; ".join(str(i) for i in resolution.errors)))
    return resolution.workload


# ---------------------------------------------------------------------------
def split(name: str, duration_s: float = 900.0,
          holdout: bool = False) -> List[ResolvedWorkload]:
    """The workloads of one split, in a fixed order.

    Deterministic: the same call always returns the same traffic, so a
    training run is reproducible and two candidates can be compared on
    identical workloads.

    Two benchmarks live here.

    The default reserves the DRAW: every split covers the same six demand
    shapes, but each workload is its own realisation - its own demand
    level, turning splits, arrival times and vehicle mix - and no
    schedule is ever shared between splits. A score on it answers "how
    does this controller handle traffic it has not seen".

    `holdout=True` reserves the PATTERN as well: ramping profiles are
    kept for validation and unusual turning splits for test, so a model
    trained under it has never met either in any form. That is the
    stronger question, and the score only means anything if the model was
    trained under the same flag.
    """
    if name not in SEED_BASE:
        raise ValueError("Unknown split {!r}. Use train, validation or test."
                         .format(name))
    base = SEED_BASE[name]
    if holdout:
        shapes = HOLDOUT_SHAPES[name]
        draws = HOLDOUT_DRAWS[name]
        pairs = [(shape, intensity)
                 for intensity in INTENSITY
                 for shape in shapes
                 for _ in range(draws)]
        # `holdout` shifts the seeds as well, so the two benchmarks never
        # hand out the same traffic under different names.
        base += 500
        return [build(shape, intensity, duration_s, base + index * 17)
                for index, (shape, intensity) in enumerate(pairs)]

    size = SPLIT_SIZE[name]
    offset, stride = SPLIT_WALK[name]

    # Every (shape, intensity) pair, in a fixed order.
    pairs = [(shape, intensity)
             for intensity in INTENSITY
             for shape in SHAPES]

    out: List[ResolvedWorkload] = []
    for index in range(size):
        shape, intensity = pairs[(offset + index * stride) % len(pairs)]
        out.append(build(shape, intensity, duration_s, base + index * 17))
    return out


def schedules_overlap(*splits) -> Dict[str, List[str]]:
    """Which schedules appear in more than one of these splits.

    The check that was missing. Until 1 Dec 2026 the three splits used
    different seeds and different names but the same twelve vehicle
    schedules, and nothing noticed because `workload_id` includes the
    seed. This compares `schedule_id`, which does not.
    """
    seen: Dict[str, List[str]] = {}
    for workloads in splits:
        for workload in workloads:
            seen.setdefault(workload.schedule_id, []).append(workload.name)
    return {key: names for key, names in seen.items() if len(names) > 1}


def sumo_seeds(name: str, count: int) -> List[int]:
    """SUMO seeds for a split. Disjoint across splits by construction."""
    base = SUMO_SEED_BASE[name]
    return [base + index for index in range(count)]


# ---------------------------------------------------------------------------
def describe(workloads: List[ResolvedWorkload]) -> List[Dict[str, object]]:
    """A short table of what a split actually contains."""
    rows = []
    for workload in workloads:
        per_approach = workload.demand_per_approach()
        lanes = workload.active_lanes
        busiest = max(lanes, key=lambda l: l.vehicles_per_hour) if lanes else None
        rows.append({
            "name": workload.name,
            "id": workload.workload_id[:8],
            "vehicles": workload.total_vehicles,
            "duration_s": workload.duration_s,
            "ns": per_approach.get("north", 0) + per_approach.get("south", 0),
            "ew": per_approach.get("east", 0) + per_approach.get("west", 0),
            "busiest_lane_vph": round(busiest.vehicles_per_hour, 0) if busiest else 0,
            "lanes_used": len(lanes),
        })
    return rows
