import math
import os
import random
import time
from typing import NamedTuple

from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Pose, PoseArray
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node

from warehouse_sim.safe_spawn import BOX_HALF_SIZE, FIRE_HALF_SIZE, SafeSpawnArea

# Simulation side only. Each spawn is one bounded transaction on Gazebo's
# native /world/<world>/create/blocking service (R5.1). Unlike the async
# /create service used by `ros2 run ros_gz_sim create`, whose reply only means
# "queued", the blocking reply carries the executed result. Outcomes:
#
#   created        reply true -> commit name, pose, counter and list once, publish
#   not submitted  service absent or world listing failed -> nothing changes;
#                  the next scheduled attempt retries the same name
#   rejected       reply false (nothing created) -> nothing changes; retried,
#                  unless the name is now occupied (namespace conflict: inhibit)
#   unknown        no reply after submission -> keep the pending request and
#                  reconcile against the world's top-level models until the
#                  attempt budget expires: present and as requested -> commit
#                  once; otherwise inhibit (the request may still execute)
#   unowned name   a fire_hazard_/box_hazard_ model this session did not create
#                  -> inhibit; never adopt, rename, delete or skip the suffix
#
# Ownership assumption: in one trial, one random spawner controls the
# fire_hazard_ and box_hazard_ names and no other client creates them. An
# inhibited spawner stops random spawning; recover with a fresh world and
# spawner session (a full relaunch; restarting only the spawner is not enough).
#
# Trial validity: after an unknown outcome (or a shutdown with a request
# pending) a queued request can still execute after inhibition, so the
# published PoseArrays are then not an exhaustive inventory of the world. The
# spawner does not invalidate trials itself: a scored trial with an unresolved
# or pending create must be discarded by whoever runs it (evaluation/README.md).

# World file (launch argument 'world') -> Gazebo world name. The spawn area
# and schedule below are validated for Warehouse A only.
SUPPORTED_WORLDS = {'warehouse_a.sdf': 'warehouse_a', 'warehouse_b.sdf': 'warehouse_b'}
RESERVED_PREFIXES = ('fire_hazard_', 'box_hazard_')

# Monotonic wall-time bounds (s). The simulation clock is never used, so a
# paused world cannot make an attempt unbounded. Gazebo's blocking handler
# gives up after 5 s; CREATE_TIMEOUT_S leaves 1 s for transport. A client
# timeout does not retract a command Gazebo has already queued. The budget is
# an application-level transaction budget, enforced between gz-transport calls
# that each have their own timeout, with transport already initialised (the
# first lookup in a process can take 2 s for discovery). It is not a hard
# real-time watchdog and cannot interrupt a middleware call that never returns.
ATTEMPT_BUDGET_S = 15.0  # discovery + listing + create + reconciliation
CREATE_TIMEOUT_S = 6.0
QUERY_TIMEOUT_S = 2.0
MIN_SUBMIT_BUDGET_S = 1.0  # do not submit with less budget than this left
RECONCILE_POLL_S = 0.25

# Identity check for a model adopted after a lost reply (fires are static;
# boxes are dynamic and may settle or be pushed).
EXPECTED_GEOMETRY = {'fire': 'CONE', 'box': 'BOX'}
POSE_TOLERANCE_M = {'fire': 0.05, 'box': 0.5}

CREATED, NOT_SUBMITTED, REJECTED, INHIBITED = 'created', 'not_submitted', 'rejected', 'inhibited'


class WorldModel(NamedTuple):
    entity_id: int
    x: float
    y: float
    geometries: frozenset


class GazeboWorldClient:
    """Native Gazebo Transport requests to one world's services."""

    def __init__(self, world_name):
        # Imported here, before any gz.msgs10 module: in the other order the
        # Jazzy bindings cannot parse Scene replies (gz.msgs.Model unregistered).
        try:
            from gz.transport13 import Node as GzNode
        except ImportError:  # Jetty ships unversioned modules
            from gz.transport import Node as GzNode
        self.world_name = world_name
        self._node = GzNode()

    def _service(self, name):
        return f'/world/{self.world_name}/{name}'

    def service_available(self, name):
        return bool(self._node.service_info(self._service(name)))

    def create(self, sdf, name, x, y, timeout_s):
        """Return the executed result (True/False), or None if no reply arrived."""
        try:
            from gz.msgs10.boolean_pb2 import Boolean
            from gz.msgs10.entity_factory_pb2 import EntityFactory
        except ImportError:
            from gz.msgs.boolean_pb2 import Boolean
            from gz.msgs.entity_factory_pb2 import EntityFactory
        request = EntityFactory(sdf=sdf, name=name, allow_renaming=False)
        request.pose.position.x, request.pose.position.y = x, y
        request.pose.position.z = 0.0
        request.pose.orientation.w = 1.0
        # The binding returns (reply received, reply); reply.data is the result.
        received, reply = self._node.request(
            self._service('create/blocking'), request, EntityFactory, Boolean,
            _milliseconds(timeout_s))
        return bool(reply.data) if received else None

    def top_level_models(self, timeout_s):
        """Return {name: WorldModel} for the world's top-level models, or None."""
        try:
            from gz.msgs10.empty_pb2 import Empty
            from gz.msgs10.geometry_pb2 import Geometry
            from gz.msgs10.scene_pb2 import Scene
        except ImportError:
            from gz.msgs.empty_pb2 import Empty
            from gz.msgs.geometry_pb2 import Geometry
            from gz.msgs.scene_pb2 import Scene
        received, scene = self._node.request(
            self._service('scene/info'), Empty(), Empty, Scene, _milliseconds(timeout_s))
        if not received:
            return None
        return {
            model.name: WorldModel(
                model.id, model.pose.position.x, model.pose.position.y,
                frozenset(Geometry.Type.Name(visual.geometry.type)
                          for link in model.link for visual in link.visual))
            for model in scene.model}


def _milliseconds(seconds):
    return max(1, int(seconds * 1000))


class HazardSpawner(Node):

    def __init__(self):

        super().__init__('hazard_spawner')
        self.package_path = get_package_share_directory('warehouse_sim')
        self.fire_model = os.path.join(self.package_path, 'models', 'fire', 'model.sdf')
        self.box_model = os.path.join(self.package_path, 'models', 'box', 'model.sdf')
        # Models are sent as in-memory SDF strings: no temporary files or child processes.
        with open(self.fire_model, encoding='utf-8') as model_file:
            self._fire_template = model_file.read()
        with open(self.box_model, encoding='utf-8') as model_file:
            self._box_sdf = model_file.read()

        self.hazard_publisher = self.create_publisher(PoseArray, '/hazards/poses', 10)
        self.box_publisher = self.create_publisher(PoseArray, '/boxes/poses', 10)
        self.fire_hazards = []
        self.box_hazards = []
        self.fire_count = 0
        self.box_count = 0

        self.owned_names = set()  # names this session has committed
        self.pending = None  # (world, type, name, x, y) of an unresolved create
        self.inhibited = None  # diagnostic once random spawning has stopped
        self._spawn_timer = None

        world_file = self.declare_parameter('world', 'warehouse_a.sdf').value
        robot_x = float(self.declare_parameter('robot_spawn_x', -4.0).value)
        robot_y = float(self.declare_parameter('robot_spawn_y', 0.0).value)
        self.world_name = SUPPORTED_WORLDS.get(world_file)
        if self.world_name is None:
            self.world = None
            self._inhibit(
                f'random hazard spawning is disabled for world {world_file!r}: its spawn '
                f'area is not validated (supported: {", ".join(sorted(SUPPORTED_WORLDS))})')
            return
        self.world = GazeboWorldClient(self.world_name)
        # Free floor area from config/ground_truth_<a|b>.yaml (racks, pallets, walls).
        self.spawn_area = SafeSpawnArea(world_file, robot_xy=(robot_x, robot_y))

        self.get_logger().info(f'Hazard spawner started (world {self.world_name})')

        # Random delay between 30 and 120 seconds
        delay = random.randint(30, 120)

        self.get_logger().info(f'Hazard will spawn in {delay} seconds')
        self._schedule(delay)

    def _schedule(self, delay):
        # At most one timer exists; none is armed once inhibited or shut down.
        self._release_timer()
        if self.inhibited is None and self.context.ok():
            self._spawn_timer = self.create_timer(delay, self.spawn_hazard)

    def _release_timer(self):
        if self._spawn_timer is not None:
            self._spawn_timer.cancel()
            self.destroy_timer(self._spawn_timer)
            self._spawn_timer = None

    def _inhibit(self, reason):
        self.inhibited = reason
        self._release_timer()
        self.get_logger().error(f'Random hazard spawning stopped: {reason}')

    def spawn_hazard(self):

        self._release_timer()
        if self.inhibited is not None:
            return

        hazard_type = random.choice(('fire', 'box'))
        # Random position clear of racks, pallets, walls, the robot start and
        # earlier hazards.
        half_size = BOX_HALF_SIZE if hazard_type == 'box' else FIRE_HALF_SIZE
        xy = self.spawn_area.sample(
            half_size=half_size, avoid=self.fire_hazards + self.box_hazards)
        if xy is None:
            self.get_logger().warning('No free spawn position found; skipping this round')
            self._schedule(random.uniform(20.0, 60.0))
            return
        x, y = xy

        if hazard_type == 'fire':
            name = f'fire_hazard_{self.fire_count + 1:03d}'
            temperature_c = random.uniform(150.0, 250.0)
            sdf = self._fire_template.replace(
                '@INITIAL_TEMPERATURE_K@', str(temperature_c + 273.15))
            self.get_logger().info(
                f'Spawning {name} at x={x:.2f}, y={y:.2f}, '
                f'{temperature_c:.1f} °C')
        else:
            name = f'box_hazard_{self.box_count + 1:03d}'
            sdf = self._box_sdf
            self.get_logger().info(
                f'Spawning {name} at x={x:.2f}, y={y:.2f}')

        started = time.monotonic()
        outcome = self._create(hazard_type, name, sdf, x, y)
        self.get_logger().info(
            f'Create {name}: {outcome} after {time.monotonic() - started:.3f} s')
        if outcome == CREATED:
            self._commit(hazard_type, name, x, y)

        # Keep spawning one hazard at a time, with the existing random interval.
        self._schedule(random.uniform(20.0, 60.0))

    def _create(self, hazard_type, name, sdf, x, y):
        deadline = time.monotonic() + ATTEMPT_BUDGET_S
        world = self.world.world_name

        def remaining(cap):
            return max(0.0, min(cap, deadline - time.monotonic()))

        if not self.world.service_available('create/blocking'):
            return self._not_submitted(name, f'/world/{world}/create/blocking is not advertised')
        models = self.world.top_level_models(remaining(QUERY_TIMEOUT_S))
        if models is None:
            return self._not_submitted(name, f'no reply from /world/{world}/scene/info')
        unowned = sorted(n for n in models
                         if n.startswith(RESERVED_PREFIXES) and n not in self.owned_names)
        if unowned:
            self._inhibit(
                f'world {world} already contains {", ".join(unowned)}, not created by this '
                f'spawner session; start a fresh world and spawner (full relaunch)')
            return INHIBITED
        if remaining(CREATE_TIMEOUT_S) < MIN_SUBMIT_BUDGET_S:
            return self._not_submitted(name, 'attempt budget exhausted before submission')

        self.pending = (world, hazard_type, name, x, y)
        executed = self.world.create(sdf, name, x, y, remaining(CREATE_TIMEOUT_S))
        if executed is True:
            self.pending = None
            return CREATED
        if executed is False:
            self.pending = None
            after = self.world.top_level_models(remaining(QUERY_TIMEOUT_S))
            if after is not None and name in after:
                self._inhibit(
                    f'Gazebo rejected {name} because entity {after[name].entity_id} already '
                    f'uses that name in world {world} (namespace or session conflict); '
                    f'start a fresh world and spawner (full relaunch)')
                return INHIBITED
            self.get_logger().error(
                f'Gazebo rejected {name}; nothing was created, retrying at the next attempt')
            return REJECTED
        return self._reconcile(hazard_type, name, x, y, deadline)

    def _not_submitted(self, name, reason):
        self.get_logger().error(f'{name} not submitted ({reason}); retrying at the next attempt')
        return NOT_SUBMITTED

    def _reconcile(self, hazard_type, name, x, y, deadline):
        # Submitted without a reply: creation may have happened, may happen
        # later, or may never happen. Absence is never taken as final.
        world = self.world.world_name
        self.get_logger().warning(
            f'No reply to create {name}; reconciling with world {world} for up to '
            f'{max(0.0, deadline - time.monotonic()):.1f} s')
        last = 'no world listing'
        while self.context.ok():
            left = deadline - time.monotonic()
            if left <= 0.0:
                break
            models = self.world.top_level_models(min(QUERY_TIMEOUT_S, left))
            if models is None:
                last = 'world listing unavailable'
            elif name in models:
                problem = self._identity_problem(hazard_type, models[name], x, y)
                if problem is not None:
                    self._inhibit(f'{name} appeared in world {world} but {problem}; '
                                  f'start a fresh world and spawner (full relaunch)')
                    return INHIBITED
                self.get_logger().warning(
                    f'{name} found as entity {models[name].entity_id} after a lost reply; '
                    f'adopted (absent before submission, names owned by this spawner)')
                self.pending = None
                return CREATED
            else:
                last = 'model absent'
            time.sleep(max(0.0, min(RECONCILE_POLL_S, deadline - time.monotonic())))
        self._inhibit(
            f'outcome of creating {name} at x={x:.2f}, y={y:.2f} in world {world} is unknown '
            f'({last} when the {ATTEMPT_BUDGET_S:.0f} s budget ended; the request may still '
            f'execute); start a fresh world and spawner (full relaunch)')
        return INHIBITED

    @staticmethod
    def _identity_problem(hazard_type, model, x, y):
        if EXPECTED_GEOMETRY[hazard_type] not in model.geometries:
            return f'its geometry {sorted(model.geometries)} is not a {hazard_type} model'
        # A NaN offset compares False with the tolerance, so check explicitly.
        if not all(math.isfinite(v) for v in (model.x, model.y, x, y)):
            return (f'its pose ({model.x}, {model.y}) or the requested pose ({x}, {y}) '
                    f'is not finite')
        offset = max(abs(model.x - x), abs(model.y - y))
        if offset > POSE_TOLERANCE_M[hazard_type]:
            return f'it is {offset:.2f} m from the requested pose'
        return None

    def _commit(self, hazard_type, name, x, y):
        self.owned_names.add(name)
        if hazard_type == 'fire':
            self.fire_count += 1
            self.fire_hazards.append((x, y))
        else:
            self.box_count += 1
            self.box_hazards.append((x, y))
        self.get_logger().warning(f'HAZARD SPAWNED: {name}')
        if not self.context.ok():
            self.get_logger().warning(f'{name} created during shutdown; poses not published')
            return
        if hazard_type == 'fire':
            self._publish_fire_hazards()
        else:
            self._publish_box_hazards()

    @staticmethod
    def _pose_array(points, stamp):
        message = PoseArray()
        message.header.stamp = stamp
        message.header.frame_id = 'world'
        for x, y in points:
            pose = Pose()
            pose.position.x, pose.position.y = x, y
            pose.orientation.w = 1.0
            message.poses.append(pose)
        return message

    def _publish_fire_hazards(self):
        self.hazard_publisher.publish(
            self._pose_array(self.fire_hazards, self.get_clock().now().to_msg()))

    def _publish_box_hazards(self):
        self.box_publisher.publish(
            self._pose_array(self.box_hazards, self.get_clock().now().to_msg()))


def main(args=None):

    rclpy.init(args=args)
    node = HazardSpawner()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass  # normal stop (Ctrl+C or launch shutdown)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
