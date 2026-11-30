# Simulator-side ground truth and control for the R5 trials (validation tooling only).
import math

# gz.transport13 must be imported before any gz.msgs10 module that includes
# gz.msgs.Model: in the other order Scene replies cannot be parsed
# ("No message class registered for 'gz.msgs.Model'", Jazzy gz vendor packages).
from gz.transport13 import Node  # noqa: I100
from gz.msgs10.boolean_pb2 import Boolean  # noqa: I100
from gz.msgs10.empty_pb2 import Empty
from gz.msgs10.entity_factory_pb2 import EntityFactory
from gz.msgs10.entity_pb2 import Entity
from gz.msgs10.material_pb2 import Material
from gz.msgs10.pose_pb2 import Pose
from gz.msgs10.serialized_map_pb2 import SerializedStepMap
from gz.msgs10.stringmsg_pb2 import StringMsg
from gz.msgs10.world_control_pb2 import WorldControl

WORLD = 'warehouse_a'
_node = Node()


def _fnv1a64(text):
    h = 0xcbf29ce484222325
    for byte in text.encode():
        h = ((h ^ byte) * 0x100000001b3) & 0xFFFFFFFFFFFFFFFF
    return h


# gz-sim component type ids are FNV-1a hashes of the registered names.
TYPE = {k: _fnv1a64('gz_sim_components.' + k) for k in (
    'Name', 'Temperature', 'ParentEntity', 'VisibilityFlags', 'Material', 'Visual',
    'Model', 'Pose')}


def _request(service, request, req_type, rep_type, timeout_ms=5000):
    ok, reply = _node.request(f'/world/{WORLD}/{service}', request, req_type, rep_type,
                              timeout_ms)
    if not ok:
        raise RuntimeError(f'{service}: no reply')
    return reply


def state():
    """Return (sim_time_s, {entity: {component_type: bytes}})."""
    reply = _request('state', Empty(), Empty, SerializedStepMap)
    entities = {}
    for eid, ent in reply.state.entities.items():
        entities[eid] = {c.type: c.component for c in ent.components.values()}
    t = reply.stats.sim_time
    return t.sec + t.nsec * 1e-9, entities, reply.stats.paused


def _name(ent):
    raw = ent.get(TYPE['Name'])
    return raw.decode() if raw is not None else None


def _parent(ent):
    raw = ent.get(TYPE['ParentEntity'])
    return int(raw.decode()) if raw is not None else None


def model_of(entities, eid):
    """Walk up to the first entity that has a Model component."""
    current = eid
    for _ in range(6):
        ent = entities.get(current)
        if ent is None:
            return None
        if TYPE['Model'] in ent:
            return _name(ent)
        current = _parent(ent)
        if current is None:
            return None
    return None


def thermal_visuals(entities=None):
    """Map model name to entity, kelvin, visibility and emissive for heated visuals."""
    if entities is None:
        _, entities, _ = state()
    out = {}
    for eid, ent in entities.items():
        raw = ent.get(TYPE['Temperature'])
        if raw is None:
            continue
        vis = ent.get(TYPE['VisibilityFlags'])
        material = ent.get(TYPE['Material'])
        emissive = None
        if material is not None:
            m = Material()
            m.ParseFromString(material)
            emissive = (round(m.emissive.r, 3), round(m.emissive.g, 3), round(m.emissive.b, 3))
        out[model_of(entities, eid)] = {
            'entity': eid, 'kelvin': float(raw.decode()),
            'visibility': int(vis.decode()) if vis is not None else None,
            'emissive': emissive}
    return out


def model_names(entities=None):
    if entities is None:
        _, entities, _ = state()
    return sorted(_name(e) for e in entities.values() if TYPE['Model'] in e)


def create(sdf, name, x, y, z=0.0, yaw=0.0, allow_renaming=False):
    """
    Return Gazebo's executed create result (R5.1: /create/blocking).

    The async /create reply (used by R5 and by `ros2 run ros_gz_sim create`)
    is True once queued, even for a rejected duplicate. Raises RuntimeError if
    no reply arrives: the outcome is then unknown.
    """
    req = EntityFactory(sdf=sdf, name=name, allow_renaming=allow_renaming)
    req.pose.position.x, req.pose.position.y, req.pose.position.z = x, y, z
    req.pose.orientation.z, req.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
    return _request('create/blocking', req, EntityFactory, Boolean, timeout_ms=7000).data


def create_verified(sdf, name, x, y, z=0.0, yaw=0.0, timeout_s=3.0):
    """Create a fixture that must not exist yet; return its entity id once present."""
    import time
    _, entities, _ = state()
    if name in model_names(entities):
        raise RuntimeError(f'{name} already exists')
    if not create(sdf, name, x, y, z, yaw):
        raise RuntimeError(f'Gazebo rejected {name}')
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        _, entities, _ = state()
        for eid, ent in entities.items():
            if TYPE['Model'] in ent and _name(ent) == name:
                return eid
        time.sleep(0.05)
    raise RuntimeError(f'{name} reported created but not found within {timeout_s} s')


def remove(name):
    return _request('remove', Entity(name=name, type=Entity.MODEL), Entity, Boolean).data


def set_pose(name, x, y, z=0.0, yaw=0.0):
    req = Pose(name=name)
    req.position.x, req.position.y, req.position.z = x, y, z
    req.orientation.z, req.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
    return _request('set_pose', req, Pose, Boolean).data


def control(pause=None, multi_step=0, reset=None):
    req = WorldControl()
    if pause is not None:
        req.pause = pause
    if multi_step:
        req.multi_step = multi_step
    if reset == 'all':
        req.reset.all = True
    elif reset == 'time_only':
        req.reset.time_only = True
    elif reset == 'model_only':
        req.reset.model_only = True
    return _request('control', req, WorldControl, Boolean).data


def publish_discovery(name):
    """Inject a named discovery event directly on Gazebo transport (bridge bypassed)."""
    pub = _node.advertise('/hazards/discovered', StringMsg)
    import time
    deadline = time.monotonic() + 3.0
    while not pub.has_connections() and time.monotonic() < deadline:
        time.sleep(0.05)
    connected = pub.has_connections()
    pub.publish(StringMsg(data=name))
    return connected


def fire_sdf(kelvin, template):
    with open(template, encoding='utf-8') as f:
        return f.read().replace('@INITIAL_TEMPERATURE_K@', repr(float(kelvin)))
