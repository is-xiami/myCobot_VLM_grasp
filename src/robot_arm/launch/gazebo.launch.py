"""
gazebo.launch.py - 启动 Ignition Gazebo 并加载 MyCobot 280 M5 机械臂

参考 fishbot.launch.py 的事件驱动链式启动模式:
  gz_sim (IncludeLaunchDescription)
      ↓ spawn_entity (ros_gz_sim create, 一次性节点, 完成即退出)
      ↓ [OnProcessExit 触发后续]
  ros_gz_bridge / ros2_control / rviz...

环境: ROS 2 Jazzy + Ignition Gazebo
依赖: ros_gz_sim, ros_gz_bridge, robot_state_publisher, xacro
"""
import os

import yaml

import launch
from launch.conditions import IfCondition
import launch.actions
import launch_ros.actions
import launch.event_handlers
import launch.launch_description_sources
from launch.substitutions import Command, FindExecutable, LaunchConfiguration, PythonExpression
from launch_ros.parameter_descriptions import ParameterValue
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    pkg_dir = get_package_share_directory('robot_arm')
    xacro_path = os.path.join(pkg_dir, 'urdf', 'mycobot_280_m5.urdf.xacro')
    world_path = LaunchConfiguration('world')
    declare_world = launch.actions.DeclareLaunchArgument(
        'world', default_value=os.path.join(pkg_dir, 'worlds', 'robot_arm_table.world'),
        description='Gazebo world file',
    )
    rviz_config_path = os.path.join(pkg_dir, 'configs', 'rviz_config.rviz')
    bridge_config_path = os.path.join(pkg_dir, 'configs', 'bridge_config.yaml')
    bridge_points_config_path = os.path.join(pkg_dir, 'configs', 'bridge_points_config.yaml')

    # The URDF root named world is model-local. Publish its placement in
    # the Gazebo global frame using the same configuration as model spawn.
    with open(os.path.join(pkg_dir, 'configs', 'simulation_pose.yaml'), encoding='utf-8') as stream:
        pose = yaml.safe_load(stream)
    action_world_tf = launch_ros.actions.Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name='gazebo_world_to_model',
        arguments=[
            '--x', str(pose['x']), '--y', str(pose['y']), '--z', str(pose['z']),
            '--roll', str(pose['roll']), '--pitch', str(pose['pitch']),
            '--yaw', str(pose['yaw']),
            '--frame-id', 'gazebo_world', '--child-frame-id', 'world',
        ],
        parameters=[{'use_sim_time': True}],
        output='screen',
    )

    # ==================== Launch 参数 ====================
    declare_inertial = launch.actions.DeclareLaunchArgument(
        'with_inertial', default_value='true',
        description='启用几何惯性估计（非实机标定参数） (仿真必须 true)')

    with_inertial = LaunchConfiguration('with_inertial')

    # ==================== 1. robot_state_publisher ====================
    robot_description_value = ParameterValue(
        Command([
            FindExecutable(name='xacro'), ' ', xacro_path,
            ' with_inertial:=', with_inertial,
        ]),
        value_type=str,
    )

    action_robot_state_publisher = launch_ros.actions.Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='robot_state_publisher',
        parameters=[{
            'robot_description': robot_description_value,
            'use_sim_time': True,
        }],
        output='screen',
    )

    # ==================== 1.5 （已移除 joint_state_publisher） ====================
    # 现在由 gz_ros2_control 的 joint_state_broadcaster 发布真实 /joint_states,
    # 保证 TF 与 Gazebo 中的物理姿态一致（之前用 0 值假状态会和实际姿态不符,
    # 导致点云在 RViz 里位置/方向错乱）。

    # ==================== 2. 启动 Gazebo Sim ====================
    # IncludeLaunchDescription 调 ros_gz_sim 官方 launch,
    # -r 让世界加载后自动 run (等价于点击 Play)
    action_launch_gz = launch.actions.IncludeLaunchDescription(
        launch.launch_description_sources.PythonLaunchDescriptionSource([
            os.path.join(get_package_share_directory('ros_gz_sim'), 'launch'),
            '/gz_sim.launch.py',
        ]),
        launch_arguments={
            # -r: 世界加载后自动 run;  -v: 加载自定义 world 文件
            'gz_args': ['-r ', world_path, PythonExpression([
                "' -s --headless-rendering' if '", LaunchConfiguration('headless'),
                "' == 'true' else ''",
            ])],
        }.items(),
    )

    # ==================== 3. spawn 机器人到 Gazebo ====================
    # 摆放位置固定: 桌子顶面 z=0.75, 桌面中心 (0.3, 0.0)
    action_spawn_entity = launch_ros.actions.Node(
        package='ros_gz_sim',
        executable='create',
        name='spawn_robot',
        arguments=[
            '-topic', 'robot_description',
            '-name', 'mycobot_280_m5',
            '-x', str(pose['x']), '-y', str(pose['y']), '-z', str(pose['z']),
            '-R', str(pose['roll']), '-P', str(pose['pitch']), '-Y', str(pose['yaw']),
            '-allow_renaming', 'false',
        ],
        output='screen',
    )

    # ==================== 4. ros_gz_bridge ====================
    # 桥接话题列表统一写在 configs/bridge_config.yaml
    action_bridge = launch_ros.actions.Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        name='bridge',
        parameters=[{
            'config_file': bridge_config_path,
            'use_sim_time': True,
        }],
        output='screen',
    )

    # 点云单独桥接: 配置见 configs/bridge_points_config.yaml,
    # override_frame_id 指向成像点上的机身系帧 camera_flange_points_link
    # (与传感器 <pose> 重合, 原因见配置文件注释)
    action_bridge_points = launch_ros.actions.Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        name='bridge_points',
        parameters=[{
            'config_file': bridge_points_config_path,
            'use_sim_time': True,
            'override_frame_id': 'camera_flange_points_link',
        }],
        output='screen',
    )

    # ==================== 4.5 ros2_control 控制器 ====================
    # spawn 完成后依次加载: joint_state_broadcaster -> arm_controller
    action_spawn_jsb = launch_ros.actions.Node(
        package='controller_manager',
        executable='spawner',
        name='spawn_joint_state_broadcaster',
        arguments=['joint_state_broadcaster', '--controller-manager-timeout', '60'],
        output='screen',
    )
    action_spawn_arm = launch_ros.actions.Node(
        package='controller_manager',
        executable='spawner',
        name='spawn_arm_controller',
        arguments=['arm_controller', '--controller-manager-timeout', '60'],
        output='screen',
    )
    # 夹爪位置控制器 (接口: /gripper_position_controller/commands, Float64MultiArray)
    action_spawn_gripper = launch_ros.actions.Node(
        package='controller_manager',
        executable='spawner',
        name='spawn_gripper_position_controller',
        arguments=['gripper_position_controller', '--controller-manager-timeout', '60'],
        output='screen',
    )

    # 初始姿态: 底座转 -0.3 rad + 腕部 J4 转 -1.2 rad,
    # 让相机 (镜头朝 +Y) 以约 68° 俯角看向桌面上的橙色方块;
    # 发送后 joint_trajectory_controller 会一直"握住"该姿态, 不会再下垂
    action_hold_pose = launch.actions.ExecuteProcess(
        cmd=[
            'ros2', 'topic', 'pub', '--once',
            '/arm_controller/joint_trajectory',
            'trajectory_msgs/msg/JointTrajectory',
            '{joint_names: [joint2_to_joint1, joint3_to_joint2, '
            'joint4_to_joint3, joint5_to_joint4, joint6_to_joint5, '
            'joint6output_to_joint6], '
            'points: [{positions: [-0.3, 0.0, 0.0, -1.2, 0.0, 0.0], '
            'time_from_start: {sec: 3, nanosec: 0}}]}',
        ],
        output='screen',
    )

    # 夹爪初始位置: 主关节 0.0 rad (URDF 零位)
    # gripper_controller 是位置控制器, 收到一次指令后会一直保持该位置;
    # 5 个手指关节由 gz_ros2_control 的 mimic 自动联动
    action_init_gripper = launch.actions.ExecuteProcess(
        cmd=[
            'ros2', 'topic', 'pub', '--once',
            '/gripper_position_controller/commands',
            'std_msgs/msg/Float64MultiArray',
            '{data: [0.0]}',
        ],
        output='screen',
    )

    # ==================== 5. RViz2 ====================
    action_rviz = launch_ros.actions.Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        condition=IfCondition(LaunchConfiguration('rviz')),
        arguments=['-d', rviz_config_path],
        parameters=[{'use_sim_time': True}],
        output='screen',
    )

    return launch.LaunchDescription([
        declare_inertial,
        declare_world,
        launch.actions.DeclareLaunchArgument(
            'headless', default_value='false', description='Use server-only EGL rendering'),
        launch.actions.DeclareLaunchArgument(
            'rviz', default_value='true', description='Start RViz visualization'),
        action_world_tf,

        # TF 发布链路 (关节状态来自 gz_ros2_control)
        action_robot_state_publisher,
        # Gazebo + spawn
        action_launch_gz,
        action_spawn_entity,
        action_bridge,
        action_bridge_points,
        # spawn 完成后: 加载控制器 -> 保持初始姿态 -> 打开 RViz
        launch.actions.RegisterEventHandler(
            event_handler=launch.event_handlers.OnProcessExit(
                target_action=action_spawn_entity,
                on_exit=[action_spawn_jsb],
            ),
        ),
        launch.actions.RegisterEventHandler(
            event_handler=launch.event_handlers.OnProcessExit(
                target_action=action_spawn_jsb,
                on_exit=[action_spawn_arm],
            ),
        ),
        launch.actions.RegisterEventHandler(
            event_handler=launch.event_handlers.OnProcessExit(
                target_action=action_spawn_arm,
                on_exit=[action_spawn_gripper],
            ),
        ),
        launch.actions.RegisterEventHandler(
            event_handler=launch.event_handlers.OnProcessExit(
                target_action=action_spawn_gripper,
                on_exit=[action_hold_pose, action_init_gripper, action_rviz],
            ),
        ),
    ])
