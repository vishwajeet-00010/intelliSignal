# IntelliSignal

Adaptive traffic signal control for a simulated Indian urban junction. IntelliSignal uses SUMO to compare a trained Deep Q-Network (DQN) with fixed-time, actuated, and max-pressure controllers on the same traffic.

[Run the dashboard](#run-the-dashboard) · [Results](#results) · [Documentation](#documentation)

![IntelliSignal Control room showing a DQN run, traffic metrics, and a replay of the junction](presentation/dashboard_20261125/page_control_room.png)

*Control room screenshot from a single Typical day run.*

## Run the dashboard

From PowerShell on Windows, with Python 3.12 installed:

```powershell
git clone https://github.com/vishwajeet-00010/intelliSignal.git
cd intelliSignal
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run dashboard.py
```

<details>
<summary>Run on macOS or Linux</summary>

```bash
git clone https://github.com/vishwajeet-00010/intelliSignal.git
cd intelliSignal
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run dashboard.py
```

</details>

The Python requirements include SUMO. The repository also includes the trained model so you can run the dashboard without training one. For a pinned Windows environment, use [the Python 3.12 lock file](requirements-win-py312.lock) in place of `requirements.txt`.

Choose a traffic pattern in the sidebar, then select a controller in **Control room** and click **Run the junction**. Open **Compare** to run several controllers side by side.

**What you will see on a fresh checkout.** The DQN slot reads *DQN (trained) — unavailable*, and the sidebar says *Hybrid decides*. That is the current, correct state, not a broken install: the model loads and passes its fingerprint and timing checks, but the measurement that would justify putting it in charge was withdrawn on 1 December 2026 (see [Results](#results)), so nothing shows it beating a fixed plan on traffic it has not seen. Fixed-time, actuated and max-pressure all run normally, and **Compare → Hybrid** will tune a plan and test the model against it on whatever traffic you choose. The screenshot above predates the withdrawal.

## How it works

- **Traffic.** Choose a preset, enter traffic lane by lane, or upload a traffic count of a real junction. SUMO receives an explicit list of vehicles, including motorcycles, cars, auto-rickshaws, and buses. Each controller in a comparison gets the same vehicle list and simulation seed.
- **Signal control.** Fixed time repeats the green lengths you select. The trained DQN reads the queues and decides whether to end a green or extend it by 3 seconds. The dashboard uses 15–30 seconds of green, followed by 3 seconds of amber and 2 seconds of all-red.
- **Hybrid.** Tune a fixed plan for the selected workload, then test a DQN against it. Hybrid selects the DQN if it lowers delay while completing at least as many trips, leaving no more vehicles waiting to enter, and not making its worst approach more than 10% worse — an average can improve while one arm is starved.
- **Results and replay.** Inspect delay, waiting time, completed trips, and the signal timeline. **The model** page shows how the checkpoint was selected.

## Results

> **Withdrawn on 1 December 2026.** The table that stood here is not a
> result. The six "held-out" test patterns were the *same vehicle
> schedules* as six training patterns, with a different SUMO seed and a
> different name. The traffic generator stated every count, window and
> turning split explicitly, spread arrivals evenly and assigned vehicle
> classes by fixed shares, so the workload seed changed the identifier
> and nothing else — and the identifier was what the splits were checked
> by.
>
> The figures were real measurements. What they measured was the
> training traffic, so they say nothing about how the controller handles
> demand it has not seen, and the comparison against a fixed plan tuned
> on a copy of the same traffic says nothing either.

The generator now draws the demand level, turning splits, arrival times
and vehicle mix from the seed. `ResolvedWorkload.schedule_id` identifies
the traffic rather than the run, so two splits that share a schedule are
visible, and `tests/test_workload_splits.py` fails if any do.
`split(name, holdout=True)` adds a stricter benchmark that reserves
whole demand patterns for validation and test.

Replacement figures have still not been measured, and the twenty
checkpoints from 25 November cannot supply them: they were trained
before the repair, so they have seen the test traffic. Selection now
refuses them rather than reporting a number. A fresh fleet has to be
trained first — about an hour for both steps:

```bash
python training/train_fleet.py --out output/holdout_20261207/runs     --profile standard --episodes 320 --duration 900 --holdout

python evaluation/select_profile_model.py --profile standard     --runs output/holdout_20261207/runs     --out output/holdout_20261207/selection --seeds 3 --holdout
```

That comparison covers the selected model, the fixed plan tuned on
validation, an actuated controller and max-pressure, on identical
vehicle schedules, and reports delay per requested vehicle, mean wait,
completed against requested and vehicles still waiting to enter —
overall, by traffic pattern, and by approach.

Until it has run, the dashboard hands the signal to Hybrid rather than
claiming the trained model has earned it. What is verified so far, and
what is not, is recorded in
[output/holdout_20261207/REPRODUCE.md](output/holdout_20261207/REPRODUCE.md).
The correction is recorded in full at the top of
[output/standard_20261125/FINDINGS.md](output/standard_20261125/FINDINGS.md).

This evaluation covers one simulated junction with generated traffic.
Field validation is a next step; [docs/traffic_counts.md](docs/traffic_counts.md)
describes how to run the junction on a real traffic count.

## Documentation

| Topic | Where to look |
| --- | --- |
| Dashboard pages and metrics | [Dashboard guide](docs/dashboard.md) |
| Lane settings and automatic plan selection | [Custom traffic and Hybrid](docs/custom_traffic_and_hybrid.md) |
| Model selection, full results, and reproduction commands | [Evaluation report](output/standard_20261125/FINDINGS.md) |
| Running the junction on a real traffic count | [Traffic counts](docs/traffic_counts.md) |
| Earlier stages, reports, and experiments | [Project archive](docs/history/) |
