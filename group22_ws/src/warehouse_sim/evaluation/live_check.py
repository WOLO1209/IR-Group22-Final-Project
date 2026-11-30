# R5.1 live perception check (validation tooling only).
# Usage: live_check.py OUT_DIR [EXPECTED_THRESHOLD]
#
# Fresh launch with random_hazards:=false and the robot at the default pose
# (-4, 0, yaw 0). Records observations and rays (rec.py) while it shows the
# thermal camera: no source (cold frames), one 200 C source 3 m ahead, a second
# 200 C source off-axis (two regions), then removes both (cold again). Sources
# are created with Gazebo's blocking create and verified present. Then runs
# check_rays.py on the recording and requires cold, one-region and two-region
# frames, and every observation at EXPECTED_THRESHOLD (default 155, the
# operational default). A threshold override is explicit on both sides:
# launch with thermal_threshold:=N and pass N here; the 200 C sources are
# level 158, so at N >= 158 there are no regions and the run fails by design.
# Exit 0 only if everything passes.
import json
import os
import subprocess
import sys
import time
from typing import Any

sys.path.insert(0, os.path.dirname(__file__))
from outputs import open_output, output_path  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_THRESHOLD = 155  # fire_detection's hot_pixel_threshold default (R5)


def parse_args(argv):
    """Return (OUT_DIR, expected threshold); exit 2 on a usage error."""
    if len(argv) not in (1, 2):
        sys.exit('usage: live_check.py OUT_DIR [EXPECTED_THRESHOLD]')
    expected = DEFAULT_THRESHOLD
    if len(argv) == 2:
        try:
            expected = int(argv[1])
        except ValueError:
            expected = -1
        if not 0 <= expected <= 254 or str(expected) != argv[1]:
            print(f'live_check: EXPECTED_THRESHOLD must be an integer 0-254, not {argv[1]!r}',
                  file=sys.stderr)
            sys.exit(2)
    return output_path(argv[0]), expected


def threshold_problems(observations, expected):
    """Return problems unless every observation was extracted at exactly ``expected``."""
    if not observations:
        return ['no observations, so no threshold evidence']
    problems = []
    for i, obs in enumerate(observations):
        value = obs.get('threshold') if isinstance(obs, dict) else None
        if type(value) is not int or value != expected:
            problems.append(f'observation {i}: threshold {value!r}, expected {expected}')
    return problems


def summarise(live, steps):
    counts = [len(o['regions']) for o in live['live_obs']]
    return {
        'steps': steps, 'observations': len(counts), 'cold': counts.count(0),
        'one_region': counts.count(1), 'two_or_more': sum(c >= 2 for c in counts),
        'thresholds': sorted({o.get('threshold') for o in live['live_obs']}, key=repr),
        'first_ray_index': next((i for i, r in enumerate(live['live_rays']) if r), None)}


def accepted(summary, threshold_issues, check_rc, recorder_rc):
    return (check_rc == 0 and recorder_rc == 0 and not threshold_issues
            and summary['cold'] > 0 and summary['one_region'] > 0
            and summary['two_or_more'] > 0)


def main(argv):
    out, expected = parse_args(argv)
    import gzsim  # simulator access only for the live run

    prefix = subprocess.run(['ros2', 'pkg', 'prefix', 'warehouse_sim'], capture_output=True,
                            text=True, check=True).stdout.strip()
    template = prefix + '/share/warehouse_sim/models/fire/model.sdf'
    while gzsim.state()[0] < 5.0:
        time.sleep(0.2)
    recorder = subprocess.Popen([sys.executable, os.path.join(HERE, 'rec.py'), '20', out])
    time.sleep(5.0)
    created: dict[str, int] = {}
    steps: dict[str, Any] = {'created': created}
    for name, x, y in (('fire_hazard_001', -1.0, 0.0), ('fire_hazard_002', -1.5, 1.2)):
        created[name] = gzsim.create_verified(gzsim.fire_sdf(473.15, template), name, x, y)
        time.sleep(4.0)
    steps['removed'] = [gzsim.remove(name) for name in created]
    recorder.wait(timeout=60)
    with open(os.path.join(out, 'live.json')) as f:
        live = json.load(f)
    summary = summarise(live, steps)
    issues = threshold_problems(live['live_obs'], expected)
    summary['expected_threshold'] = expected
    summary['threshold_problems'] = len(issues)
    print(json.dumps(summary))
    for issue in issues[:10]:
        print('FAIL', issue)
    with open_output(os.path.join(out, 'live_check.json')) as f:
        json.dump(summary, f, indent=1)
    check = subprocess.run([sys.executable, os.path.join(HERE, 'check_rays.py'),
                            os.path.join(out, 'live.json')])
    return 0 if accepted(summary, issues, check.returncode, recorder.returncode) else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
