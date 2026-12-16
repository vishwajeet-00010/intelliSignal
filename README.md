# IntelliSignal

Adaptive traffic signal control for a simulated Indian urban junction. IntelliSignal uses SUMO to compare a trained Deep Q-Network (DQN) with fixed-time, actuated, and max-pressure controllers on the same traffic.

[Run the dashboard](#run-the-dashboard) · [Results](#results) · [Documentation](#documentation)

![IntelliSignal Control room showing a DQN run, traffic metrics, and a replay of the junction](presentation/dashboard_20261125/page_control_room.png)

*Earlier Control room screenshot. See Results for the current scores.*

## Run the dashboard

From PowerShell on Windows, with Python 3.12 installed:

```powershell
git clone https://github.com/vishwajeet-00010/intelliSignal.git
cd intelliSignal
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-win-py312.lock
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

The Windows [package list](requirements-win-py312.lock) pins the versions used for the final comparison, including SUMO 1.28.0 and PyTorch 2.15.0. The three trained networks are included. On an existing checkout, stop Streamlit, run `git pull --ff-only`, repeat the install command in the same environment, then restart the dashboard.

**Check that two laptops agree.** Use the same Git commit (`git rev-parse HEAD`) and the Windows setup above. Open **Traffic → Ready-made → Typical day**. Set **Run length** to **15 min** and **Seed** to **6101**. In **Control room**, select **DQN (trained)** and click **Run the junction**. The reference run completed **442 of 466 trips**, with **16.21 s delay** and **8.40 s stopped waiting** per vehicle. This is a single demo. **The model** shows the separate final benchmark.

For **My own**, enter the same lane counts, turning choices, duration and seed on both machines. Click **Preview traffic** and check that the workload IDs match. A new random example or a time-limited Hybrid search can change the result.

## How it works

- **Traffic.** Choose a preset, enter traffic lane by lane, or upload a traffic count of a real junction. SUMO receives an explicit list of vehicles, including motorcycles, cars, auto-rickshaws, and buses. Each controller in a comparison gets the same vehicle list and simulation seed.
- **Signal control.** Fixed time repeats the green lengths you select. The trained DQN reads the queues and decides whether to end a green or extend it by 3 seconds. The dashboard uses 15–30 seconds of green, followed by 3 seconds of amber and 2 seconds of all-red.
- **Hybrid.** Tune a fixed plan for the selected workload, then test a DQN against it. Hybrid selects the DQN if it lowers delay while completing at least as many trips, leaving no more vehicles waiting to enter, and not making its worst approach more than 10% worse — an average can improve while one arm is starved.
- **Results and replay.** Inspect delay, waiting time, completed trips, and the signal timeline. **The model** page shows how the checkpoint was selected.

## Results

On 16 December 2026, the new AI reduced average delay by **3.82%** against the best fixed timer chosen during validation. It won **5 of 6** unseen schedules. On the remaining schedule the timer was faster by 1.26 seconds per requested vehicle.

| Controller | Mean delay per requested vehicle | Mean stopped wait | Trips completed out of 8,478 |
| --- | ---: | ---: | ---: |
| Trained DQN (three networks) | 19.87 s | 11.04 s | 7,989 |
| Tuned fixed timer (17 s north–south, 15 s east–west) | 20.66 s | 11.60 s | 7,951 |
| Actuated | 22.20 s | 13.55 s | 7,950 |
| Max-pressure | 23.09 s | 14.24 s | 7,958 |

The AI completed 38 more trips than the timer. West had the longest wait with both controllers. Its average fell from 17.85 s to 15.46 s. South's wait rose from 10.14 s to 10.75 s. Every controller met the signal timing rules and left zero vehicles waiting to enter. Some trips were still underway when the simulations ended.

Twenty networks trained for 320 episodes each on 24 schedules. Six separate validation schedules determined the checkpoints, the winner among 20 networks and four ensembles, and the best of 64 fixed plans. The winning AI averages the decisions of B_s44, B_s46 and B_s51. Six final schedules with previously unseen turning patterns were each run for 900 seconds with three simulator seeds. Each controller received the same arrivals for all 18 runs. Delay and waiting are averages across runs. Trip counts are totals. The extra fixed plan marked “with hindsight” in the detailed report was calculated for analysis only.

See the [results by street and schedule](output/holdout_20261216/verified_results.json), [selection report](output/holdout_20261216/selection/selection.json) and [individual runs](output/holdout_20261216/selection/selection_rows.json). These results replace the [withdrawn benchmark](output/standard_20261125/FINDINGS.md), which reused training schedules. This experiment covers one simulated junction. See [traffic counts](docs/traffic_counts.md) for working with observed traffic.

### Reproduce the comparison

With the project environment activated, run these commands from the repository root. They use the included checkpoints and write to a separate directory.

```bash
python -m pytest tests/test_workload_splits.py tests/test_harness.py::test_the_real_registry_has_a_standard_profile_model
python evaluation/select_profile_model.py --profile standard --runs output/holdout_20261216/runs --out tmp/reproduction/selection --seeds 3 --duration 900 --holdout
```

To train from scratch, first run `python training/train_fleet.py --out tmp/reproduction/runs --profile standard --episodes 320 --duration 900 --holdout` and use `--runs tmp/reproduction/runs` in the comparison. Training can vary across hardware. Reserve fresh test traffic if you use these published scores to change the model.

## Documentation

| Topic | Where to look |
| --- | --- |
| Dashboard pages and metrics | [Dashboard guide](docs/dashboard.md) |
| Lane settings and automatic plan selection | [Custom traffic and Hybrid](docs/custom_traffic_and_hybrid.md) |
| Model selection, full results, and reproduction commands | [Final comparison](#results) |
| Running the junction on a real traffic count | [Traffic counts](docs/traffic_counts.md) |
| Earlier stages, reports, and experiments | [Project archive](docs/history/) |
