# robot_arm

Reusable MyCobot 280 M5 model, end effectors, RGB-D simulation, TF and
ros2_control configuration. The legacy view_robot.launch.py is deprecated.
Current simulation launch: ros2 launch robot_arm gazebo.launch.py.

Gazebo placement and global TF use configs/simulation_pose.yaml.
The TF chain begins gazebo_world -> world -> g_base. Here world is the
existing model-local root; gazebo_world corresponds to Gazebo global space.

configs/inertial_estimates.yaml contains simulation mass assumptions,
link-local centers of mass and COM inertia tensors. These are geometry
estimates, not measured hardware parameters. Original values are preserved
in the project work/phase0/before_estimated_inertias evidence directory.
configs/tool_frames.yaml defines gripper_tcp at the nominal inner-pad
midpoint for zero gripper angle. The frame is instantiated inside the
gripper xacro. Compensate its opening-dependent shift for accurate grasp
placement; see the project docs/GRIPPER_TCP.md.

The gripper's current conservative simulation range is [-0.25, 0.15] rad.
Its position command topic is /gripper_position_controller/commands.
This range has sampled collision checks and bounded motion feedback tests,
not full real-hardware validation.

Original DAE visuals remain; mixed-unit collision assets are normalized
to meter-based STL in urdf/meshes/collision. Reproduction tools are in
scripts/mesh_tools. scripts/cad_tools reads STEP solid mass properties.
scripts/estimate_link_inertia.py uses explicit mass assumptions to generate
uniform convex-envelope candidates. Their development dependencies and
commands are documented beside the tools and in docs/PHASE0_ACCEPTANCE.md.
