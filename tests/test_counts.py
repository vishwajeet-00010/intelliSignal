"""
Tests for `custom_traffic/counts.py`.

A traffic count is the one kind of demand in this project that was
observed rather than invented, so the thing worth protecting is that it
survives the trip into the simulator unchanged: the counts are exact,
and only what the count does not say - which second inside the interval
each vehicle arrived - is drawn.
"""

import pytest

from custom_traffic.counts import (EXAMPLE, CountFileError,
                                   parse_time, read_counts, realisations,
                                   to_workload)

SMALL = """start,end,approach,movement,vehicle,count
08:00,08:15,north,straight,motorcycle,45
08:00,08:15,north,straight,car,25
08:00,08:15,north,right,auto,5
08:00,08:15,east,straight,bus,5
"""


# Reading the file
def test_times_may_be_clock_or_seconds():
    assert parse_time("08:00") == 28800.0
    assert parse_time("08:00:30") == 28830.0
    assert parse_time("900") == 900.0
    with pytest.raises(CountFileError):
        parse_time("breakfast")


def test_the_first_interval_becomes_second_zero():
    summary = read_counts(SMALL)
    assert min(row.start_s for row in summary.rows) == 0.0
    assert summary.duration_s == 900.0


def test_the_counts_are_read_exactly():
    summary = read_counts(SMALL)
    assert summary.total == 80
    assert summary.by_approach() == {"east": 5, "north": 75}
    assert summary.by_movement() == {"right": 5, "straight": 75}
    assert summary.by_vehicle() == {"motorcycle": 45, "car": 25,
                                    "auto": 5, "bus": 5}


def test_the_worked_example_reads():
    summary = read_counts(EXAMPLE)
    assert summary.total > 0
    assert len(summary.intervals) == 2


@pytest.mark.parametrize("text,fragment", [
    ("", "empty"),
    ("start,end,approach\n08:00,08:15,north\n", "missing"),
    ("start,end,approach,movement,count\n08:00,08:15,sideways,straight,5\n",
     "not an approach"),
    ("start,end,approach,movement,count\n08:00,08:15,north,sideways,5\n",
     "not a movement"),
    ("start,end,approach,movement,count\n08:00,08:15,north,straight,lots\n",
     "not a vehicle count"),
    ("start,end,approach,movement,count\n08:15,08:00,north,straight,5\n",
     "before it starts"),
    ("start,end,approach,movement,count\n08:00,08:15,north,straight,-5\n",
     "negative"),
    ("start,end,approach,movement,vehicle,count\n"
     "08:00,08:15,north,straight,tractor,5\n", "not a vehicle class"),
    ("start,end,approach,movement,count\n", "no counts"),
])
def test_a_bad_file_says_what_is_wrong(text, fragment):
    with pytest.raises(CountFileError) as error:
        read_counts(text)
    assert fragment in str(error.value).lower()


@pytest.mark.parametrize("count,lane", [("2.5", "1"), ("inf", "0"), ("5", "0.8")])
def test_counts_and_lane_numbers_cannot_be_silently_rounded(count, lane):
    with pytest.raises(CountFileError, match="Row 2"):
        read_counts("start,end,approach,movement,count,lane\n"
                    f"0,300,north,straight,{count},{lane}\n")


@pytest.mark.parametrize("count", [100, 101])
def test_unmeasured_straight_lanes_share_each_row(count):
    summary = read_counts("start,end,approach,movement,count\n"
                          f"0,300,north,straight,{count}\n")
    for seed in (1, 2):
        workload = to_workload(summary, seed=seed)
        totals = [sum(v.lane == i for v in workload.vehicles) for i in (0, 1)]
        assert sorted(totals) == [count // 2, count - count // 2]
        for lane in workload.active_lanes:
            assert lane.count == lane.turns["straight"] == totals[lane.lane]
            assert lane.provenance["count"] == "auto"


def test_measured_lanes_and_turns_keep_their_counts():
    summary = read_counts("start,end,approach,movement,count,lane\n"
                          "0,300,north,straight,90,0\n"
                          "0,300,north,straight,10,1\n"
                          "0,300,north,left,5,\n"
                          "0,300,north,right,3,\n")
    workload = to_workload(summary)
    assert {lane.lane: lane.turns for lane in workload.active_lanes} == {
        0: {"straight": 90, "right": 3}, 1: {"straight": 10, "left": 5}}


def test_a_turn_on_a_lane_that_cannot_serve_it_is_moved_and_reported():
    summary = read_counts(
        "start,end,approach,movement,count,lane\n"
        "08:00,08:15,north,right,10,1\n")
    assert summary.warnings
    assert "lane 0" in summary.warnings[0]
    assert summary.rows[0].lane == 0


def test_shorthand_movement_names_are_accepted():
    summary = read_counts(
        "start,end,approach,movement,count\n"
        "0,900,north,thru,10\n0,900,south,through,5\n")
    assert summary.by_movement() == {"straight": 15}


# Becoming traffic
def test_every_counted_vehicle_reaches_the_workload():
    summary = read_counts(EXAMPLE)
    workload = to_workload(summary, seed=1)
    assert workload.total_vehicles == summary.total
    assert workload.traffic_model == "indian_urban"
    assert workload.base_scenario == "indian_arterial"


def test_a_stated_vehicle_mix_is_kept_exactly():
    workload = to_workload(read_counts(SMALL), seed=1)
    assert workload.fleet_mix() == {"motorcycle": 45, "car": 25,
                                    "auto": 5, "bus": 5}


def test_a_count_with_no_vehicle_column_is_split_by_the_fleet():
    summary = read_counts(
        "start,end,approach,movement,count\n0,900,north,straight,200\n")
    workload = to_workload(summary, seed=1)
    assert workload.total_vehicles == 200
    mix = workload.fleet_mix()
    assert set(mix) <= {"motorcycle", "car", "auto", "bus"}
    assert mix.get("motorcycle", 0) > mix.get("bus", 0), \
        "the drawn mix should still look like the fleet"


def test_vehicles_arrive_inside_the_interval_they_were_counted_in():
    summary = read_counts(SMALL)
    workload = to_workload(summary, seed=3)
    for vehicle in workload.vehicles:
        assert 0.0 <= vehicle.depart < 900.0


def test_turns_are_recorded_on_the_lane_that_serves_them():
    workload = to_workload(read_counts(SMALL), seed=1)
    for lane in workload.active_lanes:
        if lane.lane == 0:
            assert set(lane.turns) <= {"right", "straight"}
        else:
            assert set(lane.turns) <= {"straight", "left"}
    rights = sum(1 for v in workload.vehicles if v.movement == "right")
    assert rights == 5
    assert all(v.lane == 0 for v in workload.vehicles
               if v.movement == "right")


# What a count does and does not fix
def test_the_same_reading_gives_the_same_traffic():
    summary = read_counts(EXAMPLE)
    assert to_workload(summary, seed=7).schedule_id == \
        to_workload(summary, seed=7).schedule_id


def test_another_reading_keeps_the_counts_and_moves_the_arrivals():
    summary = read_counts(EXAMPLE)
    first, second = realisations(summary, 2, seed=1)
    assert first.schedule_id != second.schedule_id, "arrival times differ"
    assert first.total_vehicles == second.total_vehicles == summary.total
    assert first.fleet_mix() == second.fleet_mix() or \
        sum(first.fleet_mix().values()) == sum(second.fleet_mix().values())
    for workload in (first, second):
        counted = {}
        for vehicle in workload.vehicles:
            key = (vehicle.approach, vehicle.movement)
            counted[key] = counted.get(key, 0) + 1
        expected = {}
        for row in summary.rows:
            key = (row.approach, row.movement)
            expected[key] = expected.get(key, 0) + row.count
        assert counted == expected, "the counts themselves must not move"


def test_several_readings_are_offered_because_one_is_a_guess():
    summary = read_counts(EXAMPLE)
    drawn = realisations(summary, 4, seed=2)
    assert len({w.schedule_id for w in drawn}) == 4


# A vehicle stays in the interval it was counted in
TWO_MINUTES = ("start,end,approach,movement,count@"
               "0,60,north,straight,100@"
               "60,120,north,straight,10@").replace("@", "\n")

RAGGED = ("start,end,approach,movement,count@"
          "0,45.5,north,straight,40@"
          "45.5,90,north,straight,20@").replace("@", "\n")

ONE_MINUTE = ("start,end,approach,movement,count@"
              "0,60,north,straight,60@").replace("@", "\n")


def test_no_vehicle_is_moved_into_the_next_interval():
    """Rounding a drawn arrival onto a whole step must not cross a boundary.

    A vehicle drawn at 59.7 s rounds to 60.0 s, which is the start of the
    next minute. Two of a hundred vehicles counted in the first minute
    were being simulated in the second one, which quietly alters the
    count on the way in.
    """
    summary = read_counts(TWO_MINUTES)
    for seed in range(1, 25):
        workload = to_workload(summary, seed=seed)
        first = [v for v in workload.vehicles if v.depart < 60.0]
        second = [v for v in workload.vehicles if 60.0 <= v.depart < 120.0]
        assert len(first) == 100, "seed {}: {} in the first minute".format(
            seed, len(first))
        assert len(second) == 10, "seed {}: {} in the second".format(
            seed, len(second))


def test_a_vehicle_never_arrives_after_the_run_has_ended():
    summary = read_counts(ONE_MINUTE)
    for seed in range(1, 15):
        workload = to_workload(summary, seed=seed)
        assert max(v.depart for v in workload.vehicles) < workload.duration_s


def test_intervals_that_do_not_land_on_a_whole_step_still_hold():
    summary = read_counts(RAGGED)
    for seed in range(1, 15):
        workload = to_workload(summary, seed=seed)
        early = [v for v in workload.vehicles if v.depart < 45.5]
        assert len(early) == 40, "seed {}: {}".format(seed, len(early))
