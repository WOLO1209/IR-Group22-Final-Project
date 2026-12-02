"""Assign simulator box IDs to RGB/LiDAR observed surfaces (simulation only)."""
from geometry_msgs.msg import PointStamped, PoseArray
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String
from warehouse_sim.box_geometry import world_box_index

# Matches the spawner's /boxes/poses publisher: the latest complete list reaches late joiners.
BOX_POSES_QOS = QoSProfile(
    history=HistoryPolicy.KEEP_LAST, depth=1,
    reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)


class BoxDiscovery(Node):
    """Map observed surfaces to the spawner's numbered boxes for the heat manager."""

    def __init__(self, **kwargs):
        super().__init__('box_discovery', **kwargs)
        # /odom starts at the robot spawn pose; the spawner's list is in world.
        self.origin = tuple(
            float(self.declare_parameter(f'robot_spawn_{key}', 0.0).value)
            for key in ('x', 'y', 'yaw'))
        self.boxes = []
        self.reported = set()
        self.publisher = self.create_publisher(String, '/boxes/discovered', 10)
        self.create_subscription(PoseArray, '/boxes/poses', self.set_boxes, BOX_POSES_QOS)
        self.create_subscription(PointStamped, '/boxes/observed_surface', self.score, 10)
        self.get_logger().info('Box discovery (simulation ID adapter) started')

    def set_boxes(self, msg):
        """Cache the spawner's ordered list of box centres in world coordinates."""
        self.boxes = []
        if msg.header.frame_id == 'world':
            self.boxes = [(p.position.x, p.position.y) for p in msg.poses]

    def score(self, msg):
        """Publish a box ID once, when a surface is close to exactly one known centre."""
        if msg.header.frame_id != 'odom':
            return
        index = world_box_index((msg.point.x, msg.point.y), self.boxes, self.origin)
        if index is None or index in self.reported:
            return
        self.reported.add(index)
        event = String()
        event.data = f'box_hazard_{index:03d}'
        self.publisher.publish(event)
        self.get_logger().info(
            f'Box detected! Removing box hazard: {event.data} '
            f'(odom surface {msg.point.x:.2f}, {msg.point.y:.2f})')


def main(args=None):
    """Run the simulator ID adapter."""
    rclpy.init(args=args)
    node = BoxDiscovery()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
