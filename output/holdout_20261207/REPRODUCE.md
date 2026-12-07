# The re-run on unseen traffic — what is verified, what is not

Recorded 7 December 2026.

**There are no controller measurements in this directory.** The benchmark
has not been run. What is here is the preparation and the verification
that could be done without running it, plus the exact commands that would
produce the figures. No number in this project should be quoted from this
directory, because there are none to quote.

---

## Why the old checkpoints cannot be re-used

The twenty runs under `output/standard_20261125/runs` were trained on
25 November, before the traffic generator was repaired on 1 December.
Under the old generator every validation and test schedule was also a
training schedule, so those checkpoints have seen the test traffic. None
of them records which benchmark it trained on, because the flag did not
exist yet.

`evaluation/select_profile_model.py` now refuses them rather than
reporting a number:

```
20 of 20 runs were trained on the draw (or an unrecorded) benchmark but
selection was asked for the holdout one (A_s42, A_s43, A_s44, A_s45...).
Scoring a model on a split it was not trained against reports the wrong
question's answer.
```

A fresh fleet is therefore required. There is no shortcut that preserves
the meaning of the result.

---

## What was verified

### The splits share no traffic

`output/holdout_20261207/splits.json` records every schedule identifier
in both benchmarks. Across all 66 workloads — three splits, two
benchmarks — there are 66 distinct vehicle schedules. Nothing is shared
between splits, and nothing is shared between the two benchmarks either.

`schedule_id` hashes the vehicle schedule alone and ignores the workload
seed, which is the check that was missing when the splits silently
collapsed into one another.

| Benchmark | train | validation | test | shared |
| --- | --- | --- | --- | --- |
| draw (default) | 18 | 6 | 6 | none |
| holdout | 24 | 6 | 6 | none |

SUMO seeds are disjoint by construction: train 8000+, validation 7000+,
test 6100+.

```bash
python -m pytest tests/test_workload_splits.py -q    # 13 passed
python -m pytest tests/test_selection.py -q          # 19 passed
```

### The measurement reports service approach by approach

Verified live against SUMO on two holdout test workloads under a fixed
20 s / 20 s plan — a plumbing check, not a result:

```
worst approach: east 14.77 s   gap between approaches 1.37 s
  east   delay 14.77  wait 7.96  completed 135/144
  north  delay 14.40  wait 7.92  completed 136/146
  south  delay 13.77  wait 7.88  completed 129/136
  west   delay 13.41  wait 7.14  completed 124/134
```

Each approach reports its own delay per requested vehicle, mean wait per
entered vehicle, and completed-of-requested count. Delay is charged per
*requested* vehicle so an approach that is blocked rather than slow
cannot hide; waiting is charged per *entered* vehicle, because a vehicle
that never got in has no waiting time on the road and a zero there would
flatter the controller that blocked it.

### Benchmark mismatch is now fatal, not silent

- A training run records `holdout` and its schedule identifiers in
  `summary.json`.
- A run that predates the flag reads as `None`, not `False`. The absence
  of a record is not evidence of the default; treating it as one is
  exactly how a model trained on the test schedules gets scored against
  them.
- Selection refuses a fleet whose benchmark does not match the one it was
  asked for, and refuses outright if any two splits share a schedule.

---

## What is NOT verified

Everything that needs the benchmark to actually run:

- which checkpoint the declared rule selects
- the selected model's test delay, waiting, completions and pending
  vehicles
- the same for the validation-tuned fixed plan, the actuated controller
  and max-pressure
- whether the model meets the criteria on every individual approach
- whether the model beats a fixed plan at all on traffic it has not seen

The honest state of the project is unchanged from 1 December: **there is
no valid generalisation measurement**, and the dashboard hands the signal
to Hybrid rather than claiming the model earned it.

---

## The blocker

The training fleet needs roughly 37 minutes of wall clock (20 runs ×
~29 minutes each, run concurrently on 16 cores), and selection a further
~20 minutes. A job that long has to run in the background, and this
session's permission classifier declined to start one — twice, once as a
shell script and once through `training/train_fleet.py`. Short foreground
runs are permitted and were used for the checks above.

This needs the user's go-ahead. Nothing about the result is predictable
from here, so nothing has been written down as if it were.

---

## The commands

Two steps, in this order. They take about an hour together.

```bash
# 1. a fresh fleet on the holdout benchmark (~37 min on 16 cores)
python training/train_fleet.py \
    --out output/holdout_20261207/runs \
    --profile standard --episodes 320 --duration 900 --holdout

# 2. selection and the four-controller comparison (~20 min)
python evaluation/select_profile_model.py \
    --profile standard \
    --runs output/holdout_20261207/runs \
    --out output/holdout_20261207/selection \
    --seeds 3 --duration 900 --workers 12 --holdout
```

`--holdout` must be passed to both or to neither. Selection refuses the
mismatch rather than quietly answering the easier question.

Step 1 is resumable: re-running it keeps every run that already has a
checkpoint and retrains only the rest.

For the weaker benchmark — same six demand shapes, a different draw of
each — drop `--holdout` from both commands and train into a different
directory. That score answers "another sample of familiar traffic"; the
holdout score answers "a kind of traffic never seen". Both are worth
having and they are not interchangeable.

### What step 2 writes

- `selection/selection.json` — the chosen model, the rule, the full test
  table by controller, by traffic pattern and by approach, the schedule
  identifiers of all three splits, the SUMO seeds, and the commands to
  reproduce it
- `selection/selection_rows.json` — every individual run behind it

### After it runs

Report what it says, including if the model loses. A negative result on
honest traffic is worth more than the withdrawn 41 % was. If the model
falls short — overall or on a single approach — the next step is to
improve it on training and validation traffic only, then measure on a
fresh disjoint test, keeping this run in the history.
