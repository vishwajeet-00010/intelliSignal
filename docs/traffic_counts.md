# Running the junction on a count of the junction

Everything else in this project is traffic somebody invented. A count is
traffic somebody watched. `custom_traffic/counts.py` reads one and turns
it into the explicit vehicle list the rest of the system runs on, so a
controller can be measured against demand that was observed rather than
guessed.

## The file

A CSV with one row per interval, approach, turning movement and vehicle
class. This is the ordinary shape of a junction count.

```csv
start,end,approach,movement,vehicle,count
08:00,08:15,north,straight,motorcycle,45
08:00,08:15,north,straight,car,25
08:00,08:15,north,straight,auto,5
08:00,08:15,north,straight,bus,5
08:00,08:15,north,right,motorcycle,18
08:15,08:30,north,straight,motorcycle,52
```

| column | required | what it means |
|---|---|---|
| `start`, `end` | yes | `HH:MM`, `HH:MM:SS` or seconds. The earliest start becomes second zero. |
| `approach` | yes | `north`, `south`, `east` or `west`. |
| `movement` | yes | `right`, `straight` or `left`. `thru` and `through` are accepted. |
| `count` | yes | How many vehicles. Whole numbers, never negative. |
| `vehicle` | no | `motorcycle`, `car`, `auto` or `bus`. Left out, the count is split by the fleet's own shares. |
| `lane` | no | `0` (kerb) or `1` (centre). Left out, the movement decides: this junction serves right turns from lane 0 and left turns from lane 1. A turn recorded on a lane that cannot serve it is moved, and the move is reported. |

A file that cannot be read is refused with the row number and what is
wrong with it, not with a traceback.

## What is exact and what is drawn

**The counts are exact.** Forty-five motorcycles going straight on from
the north between 08:00 and 08:15 become forty-five motorcycles going
straight on from the north in that interval. Nothing resamples them.

**The arrival times are drawn**, because the count does not contain
them. A fifteen-minute count says how many, not when, and the order of
arrivals inside the interval changes what a signal has to do. The
drawing is seeded, so a reading is reproducible, and the Traffic page
offers a **Reading** number so the same counts can be run several ways.

That distinction matters when comparing controllers. A difference that
only appears on one reading of the counts is a difference between
guesses about arrival order, not between controllers. Run two or three
readings before believing one.

If the survey recorded individual arrival times rather than interval
totals, use them: a row per vehicle with `start` and `end` one second
apart pins the arrival exactly and leaves nothing to draw.

## Using it

**In the dashboard.** Traffic page, choose **Counted** in the sidebar,
upload the CSV. The page shows the count as it was read, the totals by
approach and movement, and anything it had to correct, before anything
runs. "Download a template" gives a working example.

**In code.**

```python
from custom_traffic.counts import read_count_file, realisations
from simulation.engine import run_controller

counts = read_count_file("counts/tuesday_morning.csv")
for workload in realisations(counts, 3, seed=1):
    result = run_controller(workload, "fixed_time", seed=6101)
    print(workload.name, result.delay, result.metrics["by_approach"])
```

## Before trusting the result

A simulation fed real counts is not yet a simulation of that junction.
Compare it against what was observed at the site and adjust the vehicle
parameters where the measurements support it, rather than where they
make the result look better:

- **Queue lengths** at the end of red on each approach.
- **Discharge after green** - how many vehicles cross the stop line in
  the first ten, twenty and thirty seconds. This is what `startupDelay`,
  `tau` and `minGap` control, and it is the parameter set most worth
  checking on Indian traffic, where two-wheelers fill gaps that a
  car-following model does not expect.
- **Travel time** across the junction, if it was measured.

`simulation/engine.py` reports delay by approach, which is what makes
the first of these checkable without extra instrumentation.

Keep whole days aside. A model tuned on Tuesday morning and reported on
Tuesday morning tells you nothing, and that is a failure this project has
already made once - see the correction at the top of
`output/standard_20261125/FINDINGS.md`.
