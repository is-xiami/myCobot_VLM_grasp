# Collision mesh conversion

Some original COLLADA files declare millimeter units. The installed
geometric_shapes loader returns raw mesh dimensions for these files.
MoveIt therefore sees oversized collision geometry while Gazebo handles
the visual asset units. Collision-only STL files are generated in meters;
DAE visual references, mesh origins, joints and inertias are preserved.

The exporter uses geometric_shapes to retain the same node transforms and
axis convention as the planning loader, then scales all vertices according
to the original COLLADA asset unit. The STL is unitless with coordinates
in meters. It does not simplify or convexify the mesh.

From a sourced ROS 2 Jazzy shell in the robot_arm source directory:

    cmake -S scripts/mesh_tools -B /tmp/robot_arm_mesh_tools
    cmake --build /tmp/robot_arm_mesh_tools
    python3 scripts/regenerate_collision_meshes.py /tmp/robot_arm_mesh_tools/export_collision_mesh

Build tooling requires ament_cmake, geometric_shapes, CMake and a C++
compiler. Python regeneration uses the standard library only. Generated
geometry and its source/scale mapping live in urdf/meshes/collision/.
These tools are development utilities; the simulation consumes generated
STL files directly and does not compile the exporter at launch.
