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
  shadow_trial.py,         thermal shadow trials and their scorer
    shadow_summary.py
  navigation_eval.py,      passive navigation evaluation: verified fixtures,
    navigation_metrics.py    robot-pose capture, offline trajectory metrics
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

## Passive navigation evaluation

`navigation_eval.py` measures one robot trajectory against verified, persistent
fixtures. It commands nothing: no motion, goals, parameters, discovery, resets
or teleports. Creating the scenario's fixtures is its only world change. Live use
is Warehouse A only. The smoke scenario is a stationary development check, not a
comparative trial.

```bash
E=group22_ws/src/warehouse_sim/evaluation; SC=$E/scenarios/navigation_eval_smoke.json
D=$(mktemp -d)   # every output must be outside the repository
bash "$E/run_trial.sh" "$D" "$(python3 $E/navigation_eval.py --launch-args $SC)" navigation_eval.py "$SC" "$D/capture"
python3 "$E/navigation_eval.py" --replay "$D/capture"   # read only; exit 0 if identical
```

**Outputs.** The capture directory must be new. Every output path must resolve
outside the source repository, after `..` and symlinks. This covers the
wrapper's OUT_DIR and logs, `--ros PATH` and every derived file. The rule also
applies when the evaluator is reached through a differently named symlink.
`run_trial.sh` rejects such a path before it creates anything. The directory
holds:
- the raw evidence: `checks.jsonl` (fixture checks), `poses.jsonl` (robot world
  pose) and `ros.jsonl` (/clock, advisories, observations, readiness, graph);
- `capture.json`: the scenario, readiness evidence, setup, check marks, child
  exit statuses and sidecar digests;
- `summary.json`, derived from those files alone.

Replay recomputes the summary from the files and never writes. Replay equality
is defined only for the same `summary_schema`; a summary from an earlier version
is reported as `not_comparable`. The geometric result (`valid_measurement`) and
the advisory coverage are separate verdicts.

**Sequence and time.**
1. The pose recorder and the ROS observer each run in their own process.
2. Readiness is observable, never a fixed delay: /clock advancing, two
   advancing poses and, with the supervisor launched, one complete advisory
   group. A normal no-request group is enough.
3. Fixtures are created only after readiness, from the installed SDFs, with
   `gzsim.create_verified`. Each is checked for identity, pose, geometry,
   temperature and digest.
4. The mission interval is half-open, `[start, start + horizon)`, in Gazebo
   simulation time. By default it starts at the first post-verification check.

The driver prints `ready` and `mission_start` lines. Advisory events are placed
by their supervisor decision time. Receipts carry local monotonic time and are
ordered against the checks either side of the start.

**Validity.**
- **Invalid:**
  - any setup problem, including a world that is not fresh, a robot away from
    its start, or non-finite evidence;
  - any fixture change before the start;
  - disappearance, an identity change, or movement or a temperature change of
    the thermal source at any time;
  - a decrease in simulation time;
  - a digest mismatch.
- **Incomplete:** an unavailable check or fixture pose, a check gap above
  `max_check_gap_s`, unverified settings, or a failed child process.
- **Box displacement after the start.** A same-entity box displacement is a
  scenario deviation of unknown cause. The summary keeps its first and last
  conforming checks, its phase and its largest displacement.
  `record_deviation` keeps the measurement. `require_fixed`, used by the smoke
  and assumed for older captures, makes it invalid.
- **Never exclusions:** missed detections, zero recommendations and poor
  navigation.

**Advisory coverage.**
- **Initial state per mode:** `unknown`, `no_request`, `monitoring` or
  `reassessment_requested`, taken from authoritative events only. Provisional
  previews never set it.
- **Expiry and loss:** advice whose expiry is at or before the start is
  `unknown`, as is a possibly lost update.
- **Onsets:** only genuine authoritative onsets count, placed before the start,
  in the window or after the end.
- **Counts:** full-capture counts are transport accounting; window counts are
  by decision time.

**Metrics** (`navigation_metrics.py`, robot reference point in the planar
Gazebo world frame):
- minimum distance to the single thermal source;
- seconds inside the open 1.0 m zone, and entries into it. A tangent is no
  entry, and occupancy at the start is reported as `starts_inside`, not counted
  as an entry;
- distance travelled, summed planar segment lengths;
- stationary time, from segments whose mean speed is at most
  `speed_tolerance_mps`.

Positions are linearly interpolated, never extrapolated. A pose gap above
`max_pose_gap_s` or missing head or tail coverage is `incomplete`, never zero.
Box proximity is never thermal exposure, and the zone is an evaluator
convention, not a safety distance.

**Limitations.**
- **Sampled persistence:** fixture persistence is sampled about once a second,
  not observed continuously.
- **Pose precision:** about six significant digits.
- **Scope:** Warehouse A only, with one thermal source.

**Navigation-owner boundary.** A runner calls `wait_ready`, then
`setup_fixtures`, then `measure(..., start_ns=..., on_start=...)`. It supplies
its mission-start stamp (simulation ns) and a fixed horizon. `measure` must
start before the mission so the checks bracket it. `measure` only checks
fixtures: it does not start the recorders.

**Deferred.** Coverage scoring, intervention recovery, aggregation across runs
and Warehouse B support. Coverage scoring would need these from the navigation
owner:
- a time-stamped occupancy grid (origin, resolution, frame);
- an independent world-to-map registration;
- the reachable-area definition;
- goal and recovery events;
- an agreed treatment of persistent boxes and map age.

The shadow scorer's "coverage" measures advisory duration, not map coverage.
