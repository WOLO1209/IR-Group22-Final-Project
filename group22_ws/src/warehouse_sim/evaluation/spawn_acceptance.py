# R5.1 live spawn acceptance (validation tooling only).
# Usage: spawn_acceptance.py SESSION OUT.json, SESSION one of:
#   a  fire -> box -> fire; restarted spawner; raw duplicate probes; spawn
#      while paused; lost reply resolved late; unresolved create (inhibit)
#   b  box -> fire -> box with a transient not-submitted attempt in between
#   c  (launch with world:=warehouse_b.sdf) supported spawner aimed at an
#      absent warehouse_a world: not submitted, measured
#   d  SIGINT to a separate spawner process while its create is unanswered
#   e  (launch with random_hazards:=true) the launched spawner on its own
#      schedule for 300 s: topics, entities, child processes, temporary files
#
# Runs the production HazardSpawner in this process with a scripted random
# schedule; its own timers are never spun, so only the scripted attempts run.
# Entities are checked independently through Gazebo's state service; the
# pose topics through a separate ROS subscriber. Server stalls are injected
# with SIGSTOP/SIGCONT on this trial's gz sim process (found by GZ_PARTITION)
# and are labelled as injected; everything else is live server behaviour.
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any

sys.path.insert(0, os.path.dirname(__file__))
from geometry_msgs.msg import PoseArray  # noqa: E402
import gzsim  # noqa: E402
from outputs import open_output, output_path  # noqa: E402
import rclpy  # noqa: E402
from warehouse_sim import hazard_spawner  # noqa: E402

SESSION, OUT = sys.argv[1], output_path(sys.argv[2])  # never inside evaluation/
log: dict[str, Any] = {'session': SESSION, 'world': gzsim.WORLD, 'steps': []}
topics: list[tuple[float, str, list]] = []


class Scripted:
    """The spawner's random draws: next (type, x, y), 200 C fires."""

    def __init__(self):
        self.queue: list[tuple[str, float, float]] = []

    def uniform(self, low, high):
        if (low, high) == (-6.0, 6.0):
            return self.queue[0][1]
        if (low, high) == (-4.0, 4.0):
            return self.queue[0][2]
        return {(150.0, 250.0): 200.0, (20.0, 60.0): 60.0}[(low, high)]

    def choice(self, options):
        return self.queue.pop(0)[0]

    def randint(self, low, high):
        return high


scripted = Scripted()
hazard_spawner.random = scripted  # type: ignore[assignment]


def gz_server_pid():
    me = os.environ['GZ_PARTITION'].encode()
    # The server is the process named 'gz sim ...', not its '/bin/sh -c ruby' parent.
    for pid in subprocess.run(['pgrep', '-f', '^gz sim '], capture_output=True,
                              text=True).stdout.split():
        try:
            env = open(f'/proc/{pid}/environ', 'rb').read().split(b'\0')
        except OSError:
            continue
        if b'GZ_PARTITION=' + me in env:
            return int(pid)
    raise RuntimeError('gz sim server of this trial not found')


def top_level():
    """Independent view: {name: [entity, x, y]} of hazard models (ECM Pose)."""
    try:
        _, entities, _ = gzsim.state()
    except RuntimeError:
        return None  # no state reply (stalled or absent world)
    out = {}
    for eid, ent in entities.items():
        name = gzsim._name(ent)
        if gzsim.TYPE['Model'] in ent and name and name.startswith(('fire_hazard_',
                                                                    'box_hazard_')):
            pose = ent.get(gzsim.TYPE['Pose'])
            x, y = (float(v) for v in pose.decode().split()[:2]) if pose else (None, None)
            out[name] = [eid, round(x, 3), round(y, 3)]
    return out


def spin(node, seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.05)


def spawner_state(sp):
    return {'fire_count': sp.fire_count, 'box_count': sp.box_count,
            'fire_hazards': list(sp.fire_hazards), 'box_hazards': list(sp.box_hazards),
            'owned': sorted(sp.owned_names), 'pending': sp.pending, 'inhibited': sp.inhibited,
            'timers': len([t for t in sp.timers if not t.is_canceled()])}


def attempt(sp, recorder, label, spawn, note=''):
    scripted.queue.append(spawn)
    outcomes: list[str] = []
    original = sp._create

    def wrapped(*a):
        result = original(*a)
        outcomes.append(result)
        return result

    sp._create = wrapped
    before_topics = len(topics)
    before = top_level()
    started = time.monotonic()
    sp.spawn_hazard()
    elapsed = time.monotonic() - started
    sp._create = original
    spin(recorder, 1.5)
    step = {'label': label, 'note': note, 'requested': spawn, 'outcome': outcomes,
            'elapsed_s': round(elapsed, 3), 'models_before': before, 'models_after': top_level(),
            'spawner': spawner_state(sp), 'topic_messages': topics[before_topics:]}
    log['steps'].append(step)
    print(json.dumps({k: step[k] for k in ('label', 'outcome', 'elapsed_s')}), flush=True)
    return step


def stall_during_create(sp, resume_after_s):
    """Inject: SIGSTOP the server just before the create request, resume later."""
    pid = gz_server_pid()
    original = sp.world.create

    def create(*a):
        os.kill(pid, signal.SIGSTOP)
        threading.Timer(resume_after_s, os.kill, (pid, signal.SIGCONT)).start()
        sp.world.create = original
        return original(*a)

    sp.world.create = create


def main():
    rclpy.init()
    recorder = rclpy.create_node('r5_1_spawn_recorder')
    for topic in ('/hazards/poses', '/boxes/poses'):
        recorder.create_subscription(
            PoseArray, topic,
            lambda m, t=topic: topics.append((round(time.time(), 3), t, [
                (p.position.x, p.position.y) for p in m.poses])), 10)
    if SESSION == 'd':
        while gzsim.state()[0] < 5.0:
            time.sleep(0.2)
        spin(recorder, 2.0)
        with tempfile.TemporaryDirectory() as scratch:
            shutdown_during_attempt(os.path.join(scratch, 'submitted'))
        return
    if SESSION == 'e':
        natural(recorder)
        return
    if SESSION == 'c':
        sp = hazard_spawner.HazardSpawner()
        attempt(sp, recorder, 'warehouse_a spawner, warehouse_b running', ('fire', 1.0, 2.0))
        sp.destroy_node()
        return
    while gzsim.state()[0] < 5.0:
        time.sleep(0.2)
    sp = hazard_spawner.HazardSpawner()
    spin(recorder, 2.0)
    if SESSION == 'a':
        for s in [('fire', -1.0, 0.0), ('box', 2.0, -3.0), ('fire', -1.0, 1.5)]:
            attempt(sp, recorder, f'order {s[0]}', s)
        restarted = hazard_spawner.HazardSpawner()
        attempt(restarted, recorder, 'restarted spawner, earlier session models present',
                ('fire', 3.0, 3.0))
        restarted.destroy_node()
        probe_duplicates()
        gzsim.control(pause=True)
        paused_at = gzsim.state()[0]
        attempt(sp, recorder, 'spawn while paused', ('box', -5.5, 3.0))
        log['paused_sim_time'] = [paused_at, gzsim.state()[0]]
        gzsim.control(pause=False)
        stall_during_create(sp, 8.0)
        attempt(sp, recorder, 'lost reply, server resumed at 8 s (injected stall)',
                ('fire', 4.0, -1.0), note='create timeout 6 s, budget 15 s')
        stall_during_create(sp, 20.0)
        step = attempt(sp, recorder, 'lost reply, server resumed at 20 s (injected stall)',
                       ('box', 5.0, 2.0), note='beyond the 15 s budget')
        time.sleep(max(0.0, 20.5 - step['elapsed_s']))
        spin(recorder, 3.0)
        log['after_resume'] = {'models': top_level(), 'spawner': spawner_state(sp),
                               'late_topic_messages': topics[-3:]}
        attempt(sp, recorder, 'attempt after inhibition', ('fire', 0.0, -3.0))
    elif SESSION == 'b':
        attempt(sp, recorder, 'order box', ('box', 2.0, -3.0))
        pid = gz_server_pid()
        os.kill(pid, signal.SIGSTOP)  # injected: listing gets no reply
        attempt(sp, recorder, 'server stalled before submission (injected)', ('fire', 0.0, 3.0))
        os.kill(pid, signal.SIGCONT)
        spin(recorder, 2.0)
        attempt(sp, recorder, 'order fire (after recoverable failure)', ('fire', -1.0, 0.0))
        attempt(sp, recorder, 'order box', ('box', -2.0, -3.0))
    sp.destroy_node()


def probe_duplicates():
    """Raw interfaces for a duplicate of an existing model (renaming disabled)."""
    name = 'fire_hazard_001'
    before = top_level()[name]
    sdf = gzsim.fire_sdf(473.15, gzsim_template())
    rows = {'blocking_reply': gzsim.create(sdf, name, 3.0, 3.0)}
    rows['after_blocking'] = top_level()[name]
    from gz.msgs10.boolean_pb2 import Boolean
    from gz.msgs10.entity_factory_pb2 import EntityFactory
    req = EntityFactory(sdf=sdf, name=name, allow_renaming=False)
    req.pose.position.x = 3.0
    rows['async_reply'] = gzsim._request('create', req, EntityFactory, Boolean).data
    time.sleep(1.0)
    rows['after_async'] = top_level()[name]
    path = os.path.join(os.path.dirname(os.path.abspath(OUT)), 'duplicate_fire.sdf')
    with open_output(path) as f:
        f.write(sdf)
    r = subprocess.run(['ros2', 'run', 'ros_gz_sim', 'create', '-world', gzsim.WORLD,
                        '-file', path, '-name', name, '-x', '3.0', '-y', '3.0'],
                       capture_output=True, text=True, timeout=60)
    os.unlink(path)
    time.sleep(1.0)
    rows.update({'cli_rc': r.returncode, 'cli_output': (r.stdout + r.stderr).strip()[-200:],
                 'after_cli': top_level()[name], 'before': before,
                 'hazard_models': sorted(top_level())})
    log['duplicate_probe'] = rows
    print('duplicate probe', json.dumps(rows), flush=True)


def natural(recorder, seconds=300.0):
    """Record the launched spawner on its own schedule (no injection)."""
    import glob
    import tempfile
    pattern = os.path.join(tempfile.gettempdir(), 'tmp*.sdf')
    temp_before = sorted(glob.glob(pattern))
    me = os.environ['GZ_PARTITION'].encode()
    spawner_pid = None
    for pid in subprocess.run(['pgrep', '-f', 'lib/warehouse_sim/hazard_spawner'],
                              capture_output=True, text=True).stdout.split():
        try:
            if b'GZ_PARTITION=' + me in open(f'/proc/{pid}/environ', 'rb').read().split(b'\0'):
                spawner_pid = int(pid)
        except OSError:
            pass
    samples = []
    children: set[str] = set()
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        spin(recorder, 5.0)
        samples.append([round(time.time(), 3), top_level()])
        if spawner_pid:
            children.update(subprocess.run(['pgrep', '-P', str(spawner_pid)],
                                           capture_output=True, text=True).stdout.split())
    log['natural'] = {'spawner_pid': spawner_pid, 'child_processes_seen': sorted(children),
                      'temp_sdf_before': temp_before,
                      'temp_sdf_after': sorted(glob.glob(pattern)), 'samples': samples}


def gzsim_template():
    prefix = subprocess.run(['ros2', 'pkg', 'prefix', 'warehouse_sim'], capture_output=True,
                            text=True).stdout.strip()
    return prefix + '/share/warehouse_sim/models/fire/model.sdf'


CHILD = """
import os, sys, signal, time
import rclpy
from warehouse_sim import hazard_spawner
class R:
    def uniform(self, a, b):
        return {(-6.0, 6.0): 3.0, (-4.0, 4.0): 3.0}.get((a, b), 200.0 if a == 150.0 else 60.0)
    def choice(self, o):
        return 'box'
    def randint(self, a, b):
        return b
hazard_spawner.random = R()
rclpy.init()
sp = hazard_spawner.HazardSpawner()
original = sp.world.create
def create(*a):
    os.kill(int(sys.argv[1]), signal.SIGSTOP)
    open(sys.argv[2], 'w').write(str(time.monotonic()))
    return original(*a)
sp.world.create = create
try:
    sp.spawn_hazard()
    print('returned', sp.pending, sp.inhibited, flush=True)
except KeyboardInterrupt:
    print('interrupted', sp.pending, flush=True)
finally:
    sp.destroy_node()
    rclpy.try_shutdown()
"""


def shutdown_during_attempt(marker):
    """Interrupt a separate spawner process while its create is unanswered."""
    pid = gz_server_pid()
    before_topics = len(topics)
    child = subprocess.Popen([sys.executable, '-c', CHILD, str(pid), marker],
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    deadline = time.monotonic() + 20.0
    while not os.path.exists(marker) and time.monotonic() < deadline:
        time.sleep(0.05)
    submitted = os.path.exists(marker)
    time.sleep(0.5)
    children = subprocess.run(['pgrep', '-P', str(child.pid)], capture_output=True,
                              text=True).stdout.split()
    sent = time.monotonic()
    child.send_signal(signal.SIGINT)
    try:
        output, _ = child.communicate(timeout=15.0)
    except subprocess.TimeoutExpired:
        child.kill()
        output, _ = child.communicate()
    exited = time.monotonic() - sent
    os.kill(pid, signal.SIGCONT)
    time.sleep(2.0)
    spin_node = rclpy.create_node('r5_1_spawn_recorder_tail')
    spin(spin_node, 1.0)
    spin_node.destroy_node()
    log['shutdown_during_attempt'] = {
        'submitted_before_sigint': submitted, 'child_processes_of_spawner': children,
        'exit_code': child.returncode, 'exit_after_sigint_s': round(exited, 3),
        'output_tail': output.strip().splitlines()[-4:],
        'topic_messages_during': topics[before_topics:],
        'models_after_resume': top_level()}
    print('shutdown', json.dumps(log['shutdown_during_attempt']), flush=True)


if __name__ == '__main__':
    try:
        main()
    finally:
        log['all_topic_messages'] = topics
        with open_output(OUT) as f:
            json.dump(log, f, indent=1)
        rclpy.try_shutdown()
