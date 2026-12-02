"""
Start a warehouse world, spawn the robot and bridge its topics to ROS 2.

Build the workspace first, then:
    ros2 launch warehouse_sim warehouse_robot.launch.py
    ros2 launch warehouse_sim warehouse_robot.launch.py x:=-5.0 y:=-1.0 yaw:=1.57

Controlled experiments (defaults keep the normal behaviour):
    gz_flags:='-s --headless-rendering'  extra gz sim flags, e.g. no GUI
    random_hazards:=false                do not start the random hazard_spawner
    hazard_discovery:=false              no simulated discovery feedback to the heat manager
    box_discovery:=false                 no simulated discovery feedback to the heat manager
    thermal_threshold:=180               historical detector threshold (default 155)
    thermal_shadow_supervisor:=true      advisory-only R6.2 shadow supervisor (default off)
    shadow_trace_path:=/abs/new.jsonl    its opt-in decision trace (file must not exist)
    slam:=true                           live slam_toolbox mapping (required by Nav2)

All files are found through the installed package share directory, so it
works on any machine (Jazzy/Harmonic or Lyrical/Jetty) without editing.
"""
import os

from ament_index_python.packages import get_package_prefix, get_package_share_directory

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, SetEnvironmentVariable
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import EnvironmentVariable, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def static_tf(child, x, y, z):
    """Return a static transform for a fixed sensor pose relative to base_link (as model.sdf)."""
    return Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name=f'{child}_tf',
        arguments=['--x', str(x), '--y', str(y), '--z', str(z),
                   '--frame-id', 'base_link', '--child-frame-id', child],
        parameters=[{'use_sim_time': True}],
    )


def generate_launch_description():
    pkg_share = get_package_share_directory('warehouse_sim')
    robot_sdf = os.path.join(pkg_share, 'models', 'warehouse_robot', 'model.sdf')
    plugin_prefix = get_package_prefix('warehouse_hazards')
    plugin_dir = os.path.join(plugin_prefix, 'lib')

    # Which world to load and where the robot starts
    args = [
        DeclareLaunchArgument('slam', default_value='false'),
        DeclareLaunchArgument('world', default_value='warehouse_a.sdf',
                              description='World file in the worlds/ folder'),
        DeclareLaunchArgument('x', default_value='-4.0'),
        DeclareLaunchArgument('y', default_value='0.0'),
        DeclareLaunchArgument('yaw', default_value='0.0'),
        DeclareLaunchArgument('gz_flags', default_value='-v 3',
                              description='Extra gz sim flags, e.g. -s --headless-rendering'),
        DeclareLaunchArgument('random_hazards', default_value='true',
                              description='Start the random fire/box hazard_spawner'),
        DeclareLaunchArgument('hazard_discovery', default_value='true',
                              description='Start the simulation-only hazard_discovery node'),
        DeclareLaunchArgument('box_discovery', default_value='true',
                              description='Start the simulation-only box_discovery node'),
        DeclareLaunchArgument('thermal_threshold', default_value='155',
                              description='fire_detection hot pixel: raw intensity > this'),
        DeclareLaunchArgument('thermal_shadow_supervisor', default_value='false',
                              description='Start the advisory-only thermal shadow supervisor'),
        DeclareLaunchArgument('shadow_trace_path', default_value='',
                              description='Absolute path of a new supervisor trace, or empty'),
        SetEnvironmentVariable('GZ_SIM_SYSTEM_PLUGIN_PATH',
                               [plugin_dir, ':', EnvironmentVariable(
                                   'GZ_SIM_SYSTEM_PLUGIN_PATH', default_value='')]),
    ]
    world = PathJoinSubstitution([pkg_share, 'worlds', LaunchConfiguration('world')])

    gz_sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory('ros_gz_sim'), 'launch', 'gz_sim.launch.py')),
        launch_arguments={'gz_args': ['-r ', LaunchConfiguration('gz_flags'), ' ', world]}.items(),
    )

    # Put the robot into the running world
    spawn = Node(
        package='ros_gz_sim',
        executable='create',
        arguments=['-name', 'warehouse_robot', '-file', robot_sdf,
                   '-x', LaunchConfiguration('x'),
                   '-y', LaunchConfiguration('y'),
                   '-z', '0.0',
                   '-Y', LaunchConfiguration('yaw')],
        output='screen',
    )

    # ]  ROS -> Gazebo,  [  Gazebo -> ROS
    bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        arguments=[
            '/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock',
            '/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist',
            '/odom@nav_msgs/msg/Odometry[gz.msgs.Odometry',
            '/tf@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V',
            '/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan',
            '/camera/image_raw@sensor_msgs/msg/Image[gz.msgs.Image',
            '/camera/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo',
            '/thermal/image_raw@sensor_msgs/msg/Image[gz.msgs.Image',
            '/thermal/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo',
            '/hazards/discovered@std_msgs/msg/String]gz.msgs.StringMsg',
            '/boxes/discovered@std_msgs/msg/String]gz.msgs.StringMsg',
        ],
        parameters=[{'use_sim_time': True}],
        output='screen',
    )

    hazard_spawner = Node(
        package='warehouse_sim',
        executable='hazard_spawner',
        # Spawning is validated for warehouse_a only; other worlds disable it.
        # The start x/y keep the spawn area's start exclusion at the real start.
        parameters=[{
            'world': LaunchConfiguration('world'),
            'robot_spawn_x': ParameterValue(LaunchConfiguration('x'), value_type=float),
            'robot_spawn_y': ParameterValue(LaunchConfiguration('y'), value_type=float),
        }],
        output='screen',
        condition=IfCondition(LaunchConfiguration('random_hazards')),
    )

    fire_detection = Node(
        package='warehouse_sim',
        executable='fire_detection',
        parameters=[{
            'use_sim_time': True,
            'hot_pixel_threshold': ParameterValue(
                LaunchConfiguration('thermal_threshold'), value_type=int),
        }],
        output='screen',
    )

    # Simulation only: uses ground-truth hazard poses to drive the heat manager.
    hazard_discovery = Node(
        package='warehouse_sim',
        executable='hazard_discovery',
        # /odom starts at the spawn pose; discovery needs it to compare with world poses.
        parameters=[{
            'use_sim_time': True,
            'robot_spawn_x': ParameterValue(LaunchConfiguration('x'), value_type=float),
            'robot_spawn_y': ParameterValue(LaunchConfiguration('y'), value_type=float),
            'robot_spawn_yaw': ParameterValue(LaunchConfiguration('yaw'), value_type=float),
        }],
        output='screen',
        condition=IfCondition(LaunchConfiguration('hazard_discovery')),
    )

    box_detection = Node(
        package='warehouse_sim',
        executable='box_detection',
        parameters=[{'use_sim_time': True}],
        output='screen',
    )

    # Sensor-only RGB/LiDAR fusion: /boxes/observed_surface and
    # /boxes/sensor_discoveries in odom. Uses no spawner or simulator topics.
    box_localisation = Node(
        package='warehouse_sim',
        executable='box_localisation',
        parameters=[{'use_sim_time': True}],
        output='screen',
    )

    # Simulation only: names an observed surface after the spawner's box list
    # (/boxes/poses) and sends that ID to the heat manager (/boxes/discovered).
    box_discovery = Node(
        package='warehouse_sim',
        executable='box_discovery',
        parameters=[{
            'use_sim_time': True,
            'robot_spawn_x': ParameterValue(LaunchConfiguration('x'), value_type=float),
            'robot_spawn_y': ParameterValue(LaunchConfiguration('y'), value_type=float),
            'robot_spawn_yaw': ParameterValue(LaunchConfiguration('yaw'), value_type=float),
        }],
        output='screen',
        condition=IfCondition(LaunchConfiguration('box_discovery')),
    )

    # Camera rays in base_link from thermal observations, CameraInfo and TF.
    # The -0.5 px principal-point shift and REP 103 body convention were
    # validated in R1 for this robot's 320 x 240 thermal camera in gz-sim 8
    # (hazard_perception/test/data/r1_thermal_geometry); re-validate them for
    # any other camera or simulator version.
    thermal_ray_localisation = Node(
        package='warehouse_sim',
        executable='thermal_ray_localisation',
        parameters=[{
            'use_sim_time': True,
            'target_frame': 'base_link',
            'camera_frame': 'thermal_link',
            'principal_point_shift_px': -0.5,
            'camera_frame_convention': 'rep103_body',
        }],
        output='screen',
    )

    # Advisory only (R6.2): three hazard_awareness policies on observations, rays
    # and /odom; publishes /hazard_awareness/advisory and nothing else.
    thermal_shadow_supervisor = Node(
        package='warehouse_sim',
        executable='thermal_shadow_supervisor',
        parameters=[{
            'use_sim_time': True,
            'trace_path': LaunchConfiguration('shadow_trace_path'),
        }],
        output='screen',
        condition=IfCondition(LaunchConfiguration('thermal_shadow_supervisor')),
    )

    # Resolved only when slam:=true, so slam_toolbox stays optional otherwise.
    slam = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution(
            [FindPackageShare('slam_toolbox'), 'launch', 'online_async_launch.py'])),
        condition=IfCondition(LaunchConfiguration('slam')),
        launch_arguments={
            'use_sim_time': 'true',
            'slam_params_file': os.path.join(pkg_share, 'config', 'warehouse_slam.yaml'),
        }.items(),
    )

    return LaunchDescription(args + [
        slam,
        gz_sim,
        spawn,
        bridge,
        hazard_spawner,
        fire_detection,
        hazard_discovery,
        box_detection,
        box_localisation,
        box_discovery,
        thermal_ray_localisation,
        thermal_shadow_supervisor,
        static_tf('lidar_link', 0.0, 0.0, 0.21),
        static_tf('camera_link', 0.185, 0.04, 0.13),
        static_tf('thermal_link', 0.185, -0.04, 0.13),
    ])
