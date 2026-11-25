# Hazard perception evaluation

Simulation-side tools for evaluating thermal hazard detection, hazard
discovery and hazard spawning in Gazebo. They read simulator ground truth, so
they are kept apart from the operational nodes and are not installed.

## Structure

```
evaluation/
  run_trial.sh, ready.py   run one driver against a fresh, isolated launch
  gzsim.py, rec.py         Gazebo control/ground truth; topic recorder
  live_check.py            live perception check (observations and rays)
  check_rays.py            offline check of recorded observations against rays
  capture.py, score.py,    threshold evaluation: capture, score, summarise
    summarise.py
  discovery_trial.py       scripted hazard_discovery scenarios
  spawn_acceptance.py      hazard_spawner acceptance sessions (a-e)
  outputs.py               stops drivers writing inside evaluation/
  scenarios/               threshold capture plans and discovery scenarios
  results/                 final results (JSON)
```

## Running

```bash
source /opt/ros/jazzy/setup.bash        # then build all four packages
export R5_OVERLAY=<install>/setup.bash  # overlay the trials use
E=group22_ws/src/warehouse_sim/evaluation
$E/run_trial.sh /tmp/eval/live "random_hazards:=false" live_check.py /tmp/eval/live
$E/run_trial.sh /tmp/eval/s1 "random_hazards:=false" discovery_trial.py $E/scenarios/s1_default_pose.json /tmp/eval/s1/log.json
$E/run_trial.sh /tmp/eval/cap "random_hazards:=false hazard_discovery:=false" capture.py $E/scenarios/threshold_capture.json /tmp/eval/cap/frames
python3 $E/score.py /tmp/eval/cap/frames heldout /tmp/eval/heldout.json 180 155 145
```

- Write outputs outside `evaluation/`.
- Trials are isolated, with one trial per ROS domain at a time
  (`R5_ROS_DOMAIN_ID`, default 85).

## Results

- `results/threshold_decision_rule.json`: the threshold selection rule.
- `results/hazard_lifecycle_results.json`: per-encounter threshold scores
  and simulator lifecycle measurements.
- `results/spawn_acceptance_results.json`: spawner acceptance sessions.

The measured held-out evaluation selected the operational threshold of 155.
Figures computed from the level mapping and an assumed spawn-temperature
distribution are estimates, not measured detection rates.

## Limitations and trial validity

- **Thermal rendering is fixed at creation.** Sensors see a hazard only at
  the temperature it was created with. Heating and ignition change internal
  simulator state, not the rendered image, so only static sources at a fixed
  temperature are valid detection targets.
- **No range.** `hazard_discovery` estimates bearing only, not distance.
- **Relaunch per trial.** Run each independent trial from a fresh launch,
  never from a Gazebo reset.
- **Verified fixtures.** For controlled experiments, use
  `random_hazards:=false` with fixtures created by `gzsim.create_verified`.
- **Discard ambiguous spawns.** Discard any trial in which a `hazard_spawner`
  create stayed unresolved or was pending at shutdown. The published hazard
  and box poses may then miss a model, and a full relaunch is required.

## Thermal shadow trials

Each trial is one fresh default Warehouse A launch at the trial's start pose,
with the supervisor enabled and the driver as the only motion publisher.
Scenario files hold the frozen scoring rules and the trials:
`scenarios/shadow_dev.json` (development) and `scenarios/r64_protocol.json`
(frozen R6.4 protocol with 18 trials in the specified run order).
From a sourced build, with R5_OVERLAY and E as above:

```bash
SC=$E/scenarios/shadow_dev.json; T=dev_centred; D=$(mktemp -d)
P=$(python3 -c "import json; s=json.load(open('$SC'))['trials']['$T']['start']; print(f\"x:={s['x']} y:={s['y']} yaw:={s['yaw']}\")")
bash "$E/run_trial.sh" "$D" "random_hazards:=false hazard_discovery:=false thermal_shadow_supervisor:=true shadow_trace_path:=$D/trace.jsonl $P" shadow_trial.py "$SC" "$T" "$D/driver.json"
python3 "$E/shadow_summary.py" "$SC" "$D/trace.jsonl" "$D/driver.json" "$D/report.json"
python3 "$E/shadow_summary.py" --aggregate AGGREGATE.json RUN1/report.json RUN2/report.json ...
python3 "$E/shadow_summary.py" --segments SEGMENTS.json TRACE.jsonl [DRIVER.json]
```

The scorer writes only to the named JSON file, which must lie outside this
folder. A trial report exits 1 when the trial is invalid. `--segments`
summarises policy-time requests per driver segment and also reads R6.2 traces.

The driver records segment marks (command times), the observer /clock,
advisory receipts, the robot's world pose from Gazebo's SceneBroadcaster (a
separate recorder process) and the verified fixture. `shadow_summary.py`
checks the trace (metadata, chain, replay with the recorded config), the
fixture, pauses, complete receipt groups, pose coverage and trajectory
conformance, then scores delivered and policy-time request intervals for each
mode. The primary endpoint maps complete-group receipt to the first observer
/clock callback at or after completion. The sensitivity analysis uses the
callback at or before completion. Both estimates can lag simulator time.
Request intervals are clipped at expiry,
supersession and the capture end, against the positive pre-entry window or the
fixed negative window. Invalid trials keep their reasons; misses and missing
inputs are outcomes. These measure advice delivered before scripted
approaches on unchanged trajectories, not what would happen if the robot
obeyed it; the 1.0 m zone is an evaluator convention, not a safety distance.
