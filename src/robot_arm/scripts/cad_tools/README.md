# STEP solid properties

Requires Open CASCADE 7.6 development libraries (Ubuntu package
libocct-data-exchange-dev), CMake and a C++ compiler. These are development
tools; the simulator runs from the generated YAML without OCCT.

    cmake -S scripts/cad_tools -B /tmp/robot_arm_cad_tools
    cmake --build /tmp/robot_arm_cad_tools
    /tmp/robot_arm_cad_tools/step_properties --self-test
    /tmp/robot_arm_cad_tools/step_properties urdf/cad_source/mycobot_step.STEP /tmp/step_properties.json

The 10 mm cube self-test checks analytic volume, center of mass and
unit-mass inertia after SI conversion. The STEP reader system length unit
is explicitly millimeters. Per solid, report BRep validity, volume in m^3,
CAD-frame COM in meters and COM inertia per kg in m^2. Multiply the latter
by a verified solid mass to obtain kg*m^2.

BRep validity and integration do not establish correct material,
component-to-link mapping or link-frame transforms. Never interpret an
invalid solid's report as trusted mass data. Uniform-density calculations
do not model internal motors, gears and cavities unless CAD includes them.
