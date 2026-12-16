# Dashboard guide

Start the [dashboard](../README.md#run-the-dashboard) and open **Control room**. Choose a controller and click **Run the junction** to simulate the selected traffic. The replay shows the signal and vehicles recorded during that run.

## Traffic

- **Ready-made** offers five presets. Use the same preset, run length and seed to repeat a run.
- **Custom traffic → Enter manually** lets you set counts, arrival windows, speeds and turning movements by lane. Enter a value or click **Generate example**, then **Preview traffic**. Check the counts before returning to Control room.
- **Custom traffic → Upload CSV** accepts a [traffic survey CSV](traffic_counts.md). The reading number controls how arrivals are distributed within each interval.

Lane 0 serves right turns and straight traffic. Lane 1 serves straight traffic and left turns. A disabled lane or an explicit zero stays empty. On enabled lanes the form can fill gaps using the selected scenario and seed. For example, if a lane has 200 vehicles and 50 turn right, the remaining 150 go straight.

## Comparing controllers

Use **Compare → Run them all** to give the selected controllers the same arrivals and simulation seed. Fixed time is always included. Green lasts 15–30 seconds, followed by 3 seconds of amber and 2 seconds of all-red. The DQN can extend a green by 3 seconds at a time.

**Hybrid** tunes a fixed plan for this traffic, checks the available AI and can train a candidate within the time limit. It selects the AI if delay falls, throughput holds or improves, the entry backlog does not grow and the worst approach stays within the 10% allowance. Ties go to fixed time. A time limit can let faster machines finish more trials.

## Reading a run

- **Delay** includes travel time lost and time waiting to enter, divided by all requested vehicles.
- **Waiting** measures time spent stopped.
- **Completed** counts finished trips. Some vehicles may still be on the road at the end.

Check the individual streets and the signal audit alongside the average. Saved runs live in `results/runs/` on your machine. **The model** shows the active networks, validation history and final test scores. **Method** explains the traffic splits and simulation limits.
