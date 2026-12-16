# Import traffic counts

Open **Traffic**, choose **Custom traffic → Upload CSV** in the sidebar and select your file. Each row describes one approach, movement and time interval.

```csv
start,end,approach,movement,vehicle,count
08:00,08:15,north,straight,motorcycle,45
08:00,08:15,north,straight,car,25
08:00,08:15,north,right,auto,5
08:15,08:30,north,straight,motorcycle,52
```

| Column | Accepted values |
| --- | --- |
| `start`, `end` | Seconds, `HH:MM` or `HH:MM:SS`. The earliest start is simulation time zero. |
| `approach` | north, south, east or west |
| `movement` | right, straight or left. The parser also accepts thru and through. |
| `count` | A whole number of vehicles, including zero |
| `vehicle` (optional) | motorcycle, car, auto or bus. Omit to use the fleet proportions. |
| `lane` (optional) | 0 or 1. Right turns use lane 0 and left turns use lane 1. |

For straight traffic, enter the lane when you know it. Otherwise the simulator estimates an even split for that row. For example, 100 cars become 50 per lane. For 101 cars, the reading determines which lane gets the extra car.

Open **Vehicles per lane in the simulation** to check the lane totals and turns. The count stays fixed while the **Reading** number changes arrival times within each interval. Use the same reading to compare controllers. Try several readings to see how much the arrival order matters.

To run three readings in Python, save the CSV as `counts.csv` in the project root.

```python
from custom_traffic.counts import read_count_file, realisations
from simulation.engine import run_controller

counts = read_count_file("counts.csv")
for workload in realisations(counts, 3, seed=1):
    result = run_controller(workload, "fixed_time", seed=6101)
    print(workload.name, result.delay, result.metrics["by_approach"])
```

Before applying the results to a real junction, compare simulated queues, departures after green and travel times with observations from separate days.
