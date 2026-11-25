"""Assign simulator IDs to observed surfaces for evaluation only."""
from geometry_msgs.msg import PointStamped, PoseArray
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import String
from warehouse_sim.box_geometry import world_box_index


class BoxDiscovery(Node):
    """Provide the existing string-ID scoring interface separately from robot perception."""

    def __init__(self):
        super().__init__('box_discovery')
        self.origin = [self.declare_parameter(key, 0.0).value
                       for key in ('spawn_x', 'spawn_y', 'spawn_yaw')]
        self.boxes = []
        self.reported = set()
        self.publisher = self.create_publisher(String, '/boxes/discovered', 10)
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(PoseArray, '/boxes/poses', self.set_boxes, qos)
        self.create_subscription(PointStamped, '/boxes/observed_surface', self.score, 10)

    def set_boxes(self, msg):
        """Cache the spawner's numbered list of centres in world coordinates."""
        self.boxes = []
        if msg.header.frame_id == 'world':
            self.boxes = [(p.position.x, p.position.y) for p in msg.poses]

    def score(self, msg):
        """Publish an ID once when a surface is close to exactly one known box."""
        if msg.header.frame_id != 'odom':
            return
        index = world_box_index((msg.point.x, msg.point.y), self.boxes, self.origin)
        if index is not None and index not in self.reported:
            self.reported.add(index)
            event = String()
            event.data = f'box_hazard_{index:03d}'
            self.publisher.publish(event)


def main(args=None):
    """Run the simulator scoring adapter."""
    rclpy.init(args=args)
    node = BoxDiscovery()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()
