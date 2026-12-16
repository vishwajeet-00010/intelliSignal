"""
Tests for `training/workload_library.py`.

These exist because of a measurement failure, not a crash. Until
1 December 2026 the three splits used different seeds and different
names but the *same twelve vehicle schedules*: `build` stated every
count, window and turning split explicitly, departures were spread
evenly and vehicle classes were assigned by largest remainder, so the
resolver had nothing left to draw and the seed reached the identifier
and nothing else.

Nothing noticed, because `workload_id` includes the seed. Every
"untouched test split" number the project reported was measured on the
traffic the model had trained on, with a different SUMO seed.

So what is pinned here is the property, not the implementation: a split
must never share a vehicle schedule with another split, and the seed
must actually change the traffic.
"""

import os
import sys

import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from training.workload_library import (HOLDOUT_SHAPES, INTENSITY,  # noqa: E402
                                       SEED_BASE, SHAPES, SPLIT_SIZE,
                                       SPLIT_WALK, build,
                                       schedules_overlap, split)

SPLITS = ("train", "validation", "test")


@pytest.fixture(scope="module")
def default_splits():
    return {name: split(name) for name in SPLITS}


@pytest.fixture(scope="module")
def holdout_splits():
    return {name: split(name, holdout=True) for name in SPLITS}


# ---------------------------------------------------------------------------
# The seed has to mean something
# ---------------------------------------------------------------------------
def test_the_seed_changes_the_traffic():
    first = build("balanced", "moderate", 900.0, 1)
    second = build("balanced", "moderate", 900.0, 2)
    assert first.schedule_id != second.schedule_id
    assert first.total_vehicles != second.total_vehicles or \
        [v.depart for v in first.vehicles] != [v.depart for v in second.vehicles]


def test_the_same_seed_gives_the_same_traffic():
    first = build("lane_skew", "heavy", 900.0, 77)
    second = build("lane_skew", "heavy", 900.0, 77)
    assert first.schedule_id == second.schedule_id
    assert first.workload_id == second.workload_id


def test_the_old_generator_ignored_its_seed():
    """The defect itself, kept as a test so it cannot come back quietly."""
    first = build("balanced", "moderate", 900.0, 1, vary=False)
    second = build("balanced", "moderate", 900.0, 999, vary=False)
    assert first.schedule_id == second.schedule_id, (
        "the fixed realisation is supposed to ignore the seed; if this "
        "fails the historical results cannot be reproduced")
    assert first.workload_id != second.workload_id, (
        "and this is why nobody noticed: the identifier DID change")


def test_a_drawn_workload_still_varies_what_matters():
    """Demand level, turning splits, arrival times and the fleet mix."""
    a = build("balanced", "moderate", 900.0, 11)
    b = build("balanced", "moderate", 900.0, 12)

    assert a.total_vehicles != b.total_vehicles, "demand level"
    assert ({v.movement for v in a.vehicles} and
            [v.movement for v in a.vehicles] != [v.movement for v in b.vehicles]), \
        "turning splits"
    gaps_a = sorted(v.depart for v in a.vehicles)
    assert len(set(round(y - x, 2) for x, y in zip(gaps_a, gaps_a[1:]))) > 3, \
        "arrivals must not be evenly spaced"
    assert ([v.vehicle_class for v in a.vehicles[:40]]
            != [v.vehicle_class for v in b.vehicles[:40]]), "fleet mix"


# ---------------------------------------------------------------------------
# The splits must not share traffic
# ---------------------------------------------------------------------------
def test_no_schedule_is_shared_between_splits(default_splits):
    shared = schedules_overlap(*default_splits.values())
    assert not shared, (
        "these splits share vehicle schedules, so a score on one of them "
        "says nothing about the others: {}".format(shared))


def test_no_schedule_is_shared_under_the_holdout_split(holdout_splits):
    shared = schedules_overlap(*holdout_splits.values())
    assert not shared, shared


def test_the_two_benchmarks_do_not_hand_out_the_same_traffic(
        default_splits, holdout_splits):
    for name in SPLITS:
        default = {w.schedule_id for w in default_splits[name]}
        holdout = {w.schedule_id for w in holdout_splits[name]}
        assert not (default & holdout), name


def test_the_holdout_split_reserves_whole_patterns(holdout_splits):
    trained = {w.name.rsplit("_", 1)[0] for w in holdout_splits["train"]}
    for name in ("validation", "test"):
        shapes = {w.name.rsplit("_", 1)[0] for w in holdout_splits[name]}
        assert shapes == set(HOLDOUT_SHAPES[name])
        assert not (shapes & trained), (
            "{} is supposed to hold its patterns back from training, but "
            "{} appears in both".format(name, shapes & trained))


def test_the_default_split_covers_every_pattern_in_training(default_splits):
    trained = {w.name.rsplit("_", 1)[0] for w in default_splits["train"]}
    assert trained == set(SHAPES)


# ---------------------------------------------------------------------------
# What the old splits actually were, so the correction is on the record
# ---------------------------------------------------------------------------
def test_the_old_splits_were_the_training_traffic():
    """The failure this module exists for, demonstrated.

    If this ever stops failing to be true - that is, if the old splits
    stop overlapping - something has changed that should be understood
    rather than celebrated.
    """
    pairs = [(shape, intensity)
             for intensity in INTENSITY for shape in SHAPES]
    built = {}
    for name in SPLITS:
        offset, stride = SPLIT_WALK[name]
        base = SEED_BASE[name]
        built[name] = [
            build(*pairs[(offset + index * stride) % len(pairs)], 900.0,
                  base + index * 17, vary=False)
            for index in range(SPLIT_SIZE[name])]

    train = {w.schedule_id for w in built["train"]}
    for name in ("validation", "test"):
        shared = [w.name for w in built[name] if w.schedule_id in train]
        assert len(shared) == len(built[name]), (
            "every workload of the old {} split was a training schedule; "
            "only {} of {} are".format(name, len(shared), len(built[name])))
        # ...while every identifier differed, which is what hid it.
        train_ids = {w.workload_id for w in built["train"]}
        assert not any(w.workload_id in train_ids for w in built[name])


def test_new_benchmark_traffic_was_never_in_the_old_training_set():
    """So the models trained before the fix can still be measured honestly."""
    pairs = [(shape, intensity)
             for intensity in INTENSITY for shape in SHAPES]
    offset, stride = SPLIT_WALK["train"]
    old_train = {
        build(*pairs[(offset + index * stride) % len(pairs)], 900.0,
              SEED_BASE["train"] + index * 17, vary=False).schedule_id
        for index in range(SPLIT_SIZE["train"])}

    for holdout in (False, True):
        for name in ("validation", "test"):
            for workload in split(name, holdout=holdout):
                assert workload.schedule_id not in old_train, workload.name


# ---------------------------------------------------------------------------
# The identifier that makes all of this checkable
# ---------------------------------------------------------------------------
def test_the_schedule_id_ignores_the_seed_and_the_workload_id_does_not():
    first = build("burst", "light", 900.0, 5, vary=False)
    second = build("burst", "light", 900.0, 6, vary=False)
    assert first.schedule_id == second.schedule_id
    assert first.workload_id != second.workload_id
    assert first.seed != second.seed


def test_the_schedule_id_changes_when_one_vehicle_moves():
    workload = build("balanced", "light", 900.0, 3)
    before = workload.schedule_id
    workload.vehicles[0].depart += 1.0
    assert workload.schedule_id != before


# ---------------------------------------------------------------------------
# The traffic the dashboard demonstrates on
# ---------------------------------------------------------------------------
# The Method page tells the reader that the demonstration traffic is a
# fourth set, "separate from all three", so a demonstration can never
# accidentally be run on the evidence. Nothing checked that. These do.
def _preset_workloads():
    from simulation.engine import PRESET_ORDER, preset_workload

    return {key: preset_workload(key, 900.0) for key in PRESET_ORDER}


def test_no_demo_preset_is_a_training_validation_or_test_schedule():
    every = {}
    for holdout in (False, True):
        for name in SPLITS:
            for workload in split(name, 900.0, holdout=holdout):
                every.setdefault(workload.schedule_id, []).append(
                    "{}{}/{}".format(name, "-holdout" if holdout else "",
                                     workload.name))

    clashes = {key: (workload.name, every[workload.schedule_id])
               for key, workload in _preset_workloads().items()
               if workload.schedule_id in every}
    assert not clashes, (
        "a dashboard preset is one of the benchmark schedules, so a "
        "demonstration would be running on the evidence: {}".format(clashes))


def test_the_demo_presets_are_five_different_patterns():
    """Five cards that silently showed the same traffic would make the
    Traffic page a lie, and nothing else would notice."""
    seen = {}
    for key, workload in _preset_workloads().items():
        seen.setdefault(workload.schedule_id, []).append(key)
    shared = {k: v for k, v in seen.items() if len(v) > 1}
    assert not shared, "presets sharing a schedule: {}".format(shared)


def test_the_method_page_table_matches_the_real_split_sizes():
    """The page states 24, 6, 6 and 5. If the library stops agreeing,
    the page becomes wrong and only a reader would catch it."""
    assert len(split("train", holdout=True)) == 24
    assert len(split("validation", holdout=True)) == 6
    assert len(split("test", holdout=True)) == 6
    assert len(_preset_workloads()) == 5

