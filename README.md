# IntelliSignal

IntelliSignal simulates a four-way junction in SUMO. The dashboard lets you compare a trained traffic light controller (DQN) with fixed-time, actuated and max-pressure signals on the same vehicle arrivals.

![IntelliSignal dashboard with a junction replay](presentation/dashboard_20261125/page_control_room.png)

## Run the dashboard

On Windows, install Python 3.12 and open PowerShell. Setup finds Python 3.12 on your PATH or through the Windows Python launcher, creates or reuses `.venv`, and installs the pinned packages.

```powershell
git clone https://github.com/vishwajeet-00010/intelliSignal.git
cd intelliSignal
.\setup-windows.cmd
.\.venv\Scripts\python.exe -m streamlit run dashboard.py
```

On macOS or Linux, use a virtual environment with the portable requirements.

```bash
git clone https://github.com/vishwajeet-00010/intelliSignal.git
cd intelliSignal
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run dashboard.py
```

The repository includes the trained networks. Both installation options include SUMO.

For a repeatable demo, choose **Traffic → Ready-made → Typical day**, **15 min**, seed **6101**. In **Control room**, select **DQN (trained)** and click **Run the junction**. With the pinned Windows packages, 442 of 466 trips finished. Average delay was 16.21 seconds and average stopped time was 8.40 seconds.

See the [dashboard guide](docs/dashboard.md) for custom traffic and controller settings, or [import a traffic count](docs/traffic_counts.md).

## Results

The AI reduced average delay by **3.82%** against the tuned fixed timer and completed **38 more trips**. It won five of six unseen schedules. On the sixth, the timer saved 1.26 seconds per vehicle.

| Controller | Delay per requested vehicle | Mean stopped time | Completed trips out of 8,478 |
| --- | ---: | ---: | ---: |
| DQN | 19.87 s | 11.04 s | 7,989 |
| Fixed time (17 s north–south, 15 s east–west) | 20.66 s | 11.60 s | 7,951 |
| Actuated | 22.20 s | 13.55 s | 7,950 |
| Max-pressure | 23.09 s | 14.24 s | 7,958 |

West had the longest wait. The AI cut it from 17.85 to 15.46 seconds. South's wait rose from 10.14 to 10.75 seconds.

We trained 20 networks on 24 traffic schedules, then used six validation schedules to select the three-network ensemble and tune the timer. Each controller ran the same six test schedules at three seeds for 15 simulated minutes each. Times are averages across those 18 runs. Trip counts are totals.

The December 16, 2026 comparison replaces an earlier benchmark that reused training traffic. These results cover one simulated junction. The dashboard presets use separate traffic.

[Street and schedule results](output/holdout_20261216/verified_results.json) · [Model selection](output/holdout_20261216/selection/selection.json) · [Individual runs](output/holdout_20261216/selection/selection_rows.json)

## Development

On Windows, run `.\.venv\Scripts\python.exe -m pytest` from the project root. Each run gets its own temporary folder under `tmp/` unless you specify a different location.

Run these commands from the project root with the virtual environment activated. The comparison uses the included checkpoints and writes to a separate folder.

```bash
python -m pytest
python evaluation/select_profile_model.py --profile standard --runs output/holdout_20261216/runs --out tmp/reproduction/selection --seeds 3 --duration 900 --holdout
```

To retrain, run `python training/train_fleet.py --out tmp/reproduction/runs --profile standard --episodes 320 --duration 900 --holdout` and pass `--runs tmp/reproduction/runs` to the comparison. If you tune on published test scores, reserve fresh schedules for the next final test.
