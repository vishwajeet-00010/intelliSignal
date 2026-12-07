"""
Tests for `evaluation/select_profile_model.py`.

Two kinds of thing are pinned here, and they exist for different reasons.

The **guards** exist because the project has already published a number
measured on the wrong traffic. Until 1 December 2026 the three splits
held identical vehicle schedules, and selection ran happily over them and
reported a generalisation result. Nothing in the script looked. Now it
looks, every time, and refuses rather than reports: once for schedules
shared between splits, and once for a model asked about a benchmark it
was not trained on.

The **per-approach aggregation** exists because a junction-wide mean can
be held up by starving one arm. A controller that serves three approaches
well and abandons the fourth can beat a fair one on the headline figure,
and until the numbers are broken out by approach there is no way to see
it.

The last section covers `training/train_fleet.py`, which exists so the
training step of a benchmark is a command rather than a shell loop
somebody once ran.

None of these tests start SUMO. They test the accounting and the refusal,
which is where the mistakes were.
"""

import json
import os
import sys

import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from evaluation.select_profile_model import (approaches,  # noqa: E402
                                             discover_runs, expand, select,
                                             summarise)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def row(workload=0, seed=1, delay=10.0, waiting=5.0, completed=100,
        requested=110, pending=0, by_approach=None, name="balanced_light"):
    """One measured run, shaped the way `_measure` returns it."""
    return {
        "key": "k", "kind": "fixed", "split": "test", "workload": workload,
        "workload_name": name, "schedule_id": "abc", "seed": seed,
        "delay": delay, "waiting": waiting, "completed": completed,
        "requested": requested, "pending": pending, "queue": 1.0,
        "mean_green": 20.0, "compliant": True, "red_breaches": 0,
        "teleports": 0, "crosscheck_ok": True,
        "by_approach": by_approach or {},
        "worst_approach": "", "worst_approach_delay": 0.0,
        "approach_delay_gap": 0.0, "approach_waiting_gap": 0.0,
    }


def arm(requested=100, entered=100, completed=90, waiting_to_enter=0,
        total_delay_s=1000.0, stopped_waiting_s=500.0):
    return {"requested": requested, "entered": entered,
            "completed": completed, "waiting_to_enter": waiting_to_enter,
            "total_delay_s": total_delay_s,
            "stopped_waiting_s": stopped_waiting_s}


def write_run(directory, name, **summary):
    run_dir = os.path.join(directory, name)
    os.makedirs(os.path.join(run_dir, "models"), exist_ok=True)
    with open(os.path.join(run_dir, "models", "best.pt"), "w") as handle:
        handle.write("not really a checkpoint")
    payload = {"candidate": name[0], "seed": int(name.split("_s")[1]),
               "episodes": 320, "best_validation_total_delay": 15.0,
               "best_validation_episode": 100}
    payload.update(summary)
    with open(os.path.join(run_dir, "summary.json"), "w") as handle:
        json.dump(payload, handle)
    return run_dir


# ---------------------------------------------------------------------------
# A model is only scored on the benchmark it was trained for
# ---------------------------------------------------------------------------
def test_a_run_records_which_benchmark_it_trained_on(tmp_path):
    directory = str(tmp_path / "runs")
    write_run(directory, "A_s42", holdout=True)
    write_run(directory, "B_s42", holdout=False)
    found = {run["name"]: run["holdout"] for run in discover_runs(directory)}
    assert found == {"A_s42": True, "B_s42": False}


def test_a_run_that_predates_the_flag_is_unknown_not_false(tmp_path):
    """The distinction that matters.

    A run trained before the flag existed has no record of which traffic
    it saw. Reading the absence as "draw" is exactly how a model trained
    on the test schedules gets scored against them.
    """
    directory = str(tmp_path / "runs")
    write_run(directory, "A_s42")
    assert discover_runs(directory)[0]["holdout"] is None


def test_selection_refuses_a_model_trained_on_the_other_benchmark(tmp_path):
    directory = str(tmp_path / "runs")
    write_run(directory, "A_s42", holdout=False)
    with pytest.raises(SystemExit) as raised:
        select(runs_dir=directory, out_dir=str(tmp_path / "out"),
               holdout=True, quiet=True)
    message = str(raised.value)
    assert "holdout" in message and "1 of 1 runs" in message


def test_selection_refuses_a_run_with_no_benchmark_recorded(tmp_path):
    """The twenty checkpoints of 25 November are exactly this case."""
    directory = str(tmp_path / "runs")
    write_run(directory, "A_s42")
    with pytest.raises(SystemExit):
        select(runs_dir=directory, out_dir=str(tmp_path / "out"),
               holdout=True, quiet=True)


def test_selection_refuses_when_two_splits_share_a_schedule(tmp_path,
                                                            monkeypatch):
    """The failure that went unnoticed for a week, now fatal."""
    import training.workload_library as library

    directory = str(tmp_path / "runs")
    write_run(directory, "A_s42", holdout=False)
    # `select` imports the checker at call time, so the source module is
    # the thing to patch.
    monkeypatch.setattr(library, "schedules_overlap",
                        lambda *splits: {"deadbeef": ["train_1", "test_1"]})
    with pytest.raises(SystemExit) as raised:
        select(runs_dir=directory, out_dir=str(tmp_path / "out"), quiet=True)
    assert "share 1 vehicle schedule" in str(raised.value)


# ---------------------------------------------------------------------------
# The benchmark travels with the task
# ---------------------------------------------------------------------------
def test_every_task_carries_the_benchmark_it_belongs_to():
    tasks = expand("k", "fixed", "test", "standard", 900.0, [1, 2], 2,
                   holdout=True, ns=20.0, ew=20.0)
    assert len(tasks) == 4
    assert all(task["holdout"] is True for task in tasks)


def test_the_worker_caches_the_two_benchmarks_apart():
    """One cache key per benchmark.

    The workload cache lives for the life of a worker process. Keyed
    without the benchmark, the first task would decide which traffic
    every later task in that worker measured, whatever its label said.
    """
    from evaluation.select_profile_model import _workloads

    drawn = _workloads("test", 900.0, False)
    held = _workloads("test", 900.0, True)
    assert [w.schedule_id for w in drawn] != [w.schedule_id for w in held]


# ---------------------------------------------------------------------------
# Service, approach by approach
# ---------------------------------------------------------------------------
def test_each_approach_reports_its_own_delay_waiting_and_completions():
    rows = [row(by_approach={
        "north": arm(requested=100, entered=100, completed=95,
                     total_delay_s=1000.0, stopped_waiting_s=400.0),
        "south": arm(requested=50, entered=50, completed=50,
                     total_delay_s=250.0, stopped_waiting_s=100.0)})]
    table = approaches(rows)["by_approach"]
    assert table["north"]["delay"] == pytest.approx(10.0)
    assert table["north"]["waiting"] == pytest.approx(4.0)
    assert table["north"]["completed"] == 95
    assert table["north"]["completion_rate"] == pytest.approx(0.95)
    assert table["south"]["delay"] == pytest.approx(5.0)


def test_the_worst_served_approach_and_the_gap_are_named():
    rows = [row(by_approach={
        "north": arm(requested=100, total_delay_s=400.0),     # 4 s
        "east": arm(requested=100, total_delay_s=3000.0),     # 30 s
        "south": arm(requested=100, total_delay_s=900.0)})]   # 9 s
    result = approaches(rows)
    assert result["worst_approach"] == "east"
    assert result["worst_approach_delay"] == pytest.approx(30.0)
    assert result["best_approach"] == "north"
    assert result["approach_delay_gap"] == pytest.approx(26.0)


def test_an_approach_is_pooled_by_vehicle_not_averaged_by_run():
    """A heavy workload's north arm must not count the same as a light
    one's.

    Both runs below serve the north approach. One carries ten vehicles at
    1 s of delay each, the other ninety at 11 s. The vehicle-weighted
    answer is 10 s; a plain mean of the two run means would say 6 s and
    make the controller look almost twice as good as it was.
    """
    rows = [
        row(workload=0, by_approach={
            "north": arm(requested=10, entered=10, total_delay_s=10.0)}),
        row(workload=1, by_approach={
            "north": arm(requested=90, entered=90, total_delay_s=990.0)}),
    ]
    assert approaches(rows)["by_approach"]["north"]["delay"] == \
        pytest.approx(10.0)


def test_waiting_is_charged_per_entered_vehicle_not_per_requested():
    """A vehicle that never got in has no waiting time on the road.

    Dividing by requested would credit a blocked approach with a low
    mean wait for vehicles it never served. The cost of blocking them is
    charged in the delay column, where it belongs - and the two columns
    together are what make the blocking visible.
    """
    rows = [row(by_approach={
        "north": arm(requested=100, entered=40, completed=40,
                     waiting_to_enter=60, total_delay_s=2000.0,
                     stopped_waiting_s=200.0)})]
    cell = approaches(rows)["by_approach"]["north"]
    assert cell["waiting"] == pytest.approx(5.0)        # 200 / 40 entered
    assert cell["delay"] == pytest.approx(20.0)         # 2000 / 100 requested
    assert cell["waiting_to_enter"] == 60


def test_a_run_with_no_approach_detail_does_not_break_the_summary():
    result = approaches([row()])
    assert result["by_approach"] == {}
    assert result["worst_approach"] is None


# ---------------------------------------------------------------------------
# The summary carries what the report has to show
# ---------------------------------------------------------------------------
def test_the_summary_reports_completed_against_requested():
    rows = [row(workload=0, completed=90, requested=100),
            row(workload=1, completed=70, requested=100)]
    result = summarise(rows)
    assert result["completed"] == pytest.approx(80.0)
    assert result["requested"] == pytest.approx(100.0)
    assert result["completion_rate"] == pytest.approx(0.8)


def test_the_summary_names_the_traffic_pattern_behind_each_column():
    """The per-pattern delays are useless without their labels."""
    rows = [row(workload=0, name="ramp_heavy", delay=12.0),
            row(workload=1, name="burst_light", delay=4.0)]
    result = summarise(rows)
    assert result["per_workload_name"] == ["ramp_heavy", "burst_light"]
    assert result["per_workload_delay"] == [12.0, 4.0]


def test_vehicles_left_waiting_to_enter_survive_into_the_summary():
    rows = [row(workload=0, pending=12), row(workload=1, pending=4)]
    assert summarise(rows)["pending"] == pytest.approx(8.0)


def test_the_summary_carries_the_approach_table_through():
    rows = [row(by_approach={"north": arm(requested=100,
                                          total_delay_s=2000.0)})]
    result = summarise(rows)
    assert result["worst_approach"] == "north"
    assert result["by_approach"]["north"]["delay"] == pytest.approx(20.0)


# ---------------------------------------------------------------------------
# The fleet launcher
# ---------------------------------------------------------------------------
def test_the_fleet_trains_both_families_on_every_seed():
    from training.train_fleet import CANDIDATES, SEEDS, plan

    jobs = plan("out")
    assert len(jobs) == len(CANDIDATES) * len(SEEDS)
    assert {(j["candidate"], j["seed"]) for j in jobs} == {
        (c, s) for c in CANDIDATES for s in SEEDS}


def test_the_benchmark_reaches_every_training_command():
    """The whole point of the run. A fleet trained without the flag and
    scored with it is the mistake this benchmark exists to avoid - and
    the one that would be hardest to notice afterwards."""
    from training.train_fleet import plan

    held = plan("out", holdout=True)
    assert all("--holdout" in job["command"] for job in held)
    assert all("--holdout" not in job["command"] for job in plan("out"))


def test_a_half_finished_run_is_not_mistaken_for_a_finished_one(tmp_path):
    """Resume must look for the checkpoint, not just the directory.

    A run killed partway leaves its output directory behind. Skipping it
    would quietly shrink the fleet, and selection would report a result
    over fewer candidates than the manifest claims.
    """
    from training.train_fleet import _finished

    started = tmp_path / "A_s42"
    (started / "models").mkdir(parents=True)
    assert not _finished(str(started))

    (started / "summary.json").write_text("{}")
    assert not _finished(str(started))

    (started / "models" / "best.pt").write_text("x")
    assert _finished(str(started))

