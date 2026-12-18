#!/usr/bin/env python3
"""由 USDF/URDF 生成 MuJoCo MJCF 场景文件。

输入:
    assets/mycobot_expanded.urdf   —— 用 xacro 展开后的完整 URDF（快照，含惯性参数）
    assets/meshes/*.stl            —— tools/convert_meshes.py 转换出来的网格

输出:
    assets/mycobot_scene.xml       —— 可直接 mujoco.MjModel.from_xml_path() 加载的场景

转换规则:
    1. URDF 的 fixed 关节在 MuJoCo 中不存在，合并进子 body 的 pos/quat；
    2. revolute 关节 -> hinge，关节坐标系即子 body 坐标系，axis 直接沿用 URDF；
    3. URDF 的 <mimic> 用 MuJoCo 的 <equality><joint> 线性多项式约束等价实现
       （child = multiplier * master + offset 与 polycoef 一一对应）；
    4. 只在 MuJoCo 里额外补充场景要素：地面、桌面、彩色方块、外部 RGB-D 相机、光照。

用法:
    python3 tools/build_mjcf.py
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

PKG_ROOT = Path(__file__).resolve().parents[1]
ASSETS = PKG_ROOT / "assets"
URDF_PATH = ASSETS / "mycobot_expanded.urdf"
OUT_PATH = ASSETS / "mycobot_scene.xml"

# ---------------------------------------------------------------- 场景常量

TABLE_TOP_Z = 0.75          # 桌面高度（与 Gazebo 场景一致）
TABLE_SIZE = (0.60, 0.50, 0.02)
TABLE_CENTER = (0.10, 0.0, TABLE_TOP_Z - TABLE_SIZE[2] / 2.0)

CUBE_SIZE = 0.03            # 方块边长，与 Phase 2 抓取试验一致
CUBE_MASS = 0.01

APPLE_RADIUS = 0.018        # 苹果半径：直径 36 mm，夹爪最大开口约 44 mm
APPLE_MASS = 0.02

# 待抓取物体：(名称, 初始位置, RGBA, 形状, 尺寸, 质量)
# 形状 box 的尺寸是半边长，sphere 的尺寸是半径
OBJECTS = [
    ("cube_red", (0.165, 0.064, TABLE_TOP_Z + CUBE_SIZE / 2), (0.85, 0.12, 0.12, 1.0),
     "box", CUBE_SIZE / 2, CUBE_MASS),
    ("cube_green", (0.165, -0.064, TABLE_TOP_Z + CUBE_SIZE / 2), (0.12, 0.75, 0.20, 1.0),
     "box", CUBE_SIZE / 2, CUBE_MASS),
    # 第三个方块用紫色：蓝色留给桌面放置区，避免"蓝色方块 vs 蓝色区域"的语义歧义
    ("cube_purple", (0.215, 0.0, TABLE_TOP_Z + CUBE_SIZE / 2), (0.30, 0.08, 0.55, 1.0),
     "box", CUBE_SIZE / 2, CUBE_MASS),
    # 球面物体：验证 VLM 选目标与点云抓取在非立方体上同样成立
    ("apple", (0.150, 0.0, TABLE_TOP_Z + APPLE_RADIUS), (0.78, 0.09, 0.07, 1.0),
     "sphere", APPLE_RADIUS, APPLE_MASS),
]

CAMERA_NAME = "external_cam"
CAMERA_POS = (0.55, 0.0, 1.32)
CAMERA_TARGET = (0.19, 0.0, TABLE_TOP_Z + 0.01)
CAMERA_FOVY = 45.0
OVERVIEW_POS = (0.33, 0.0, 1.34)
OVERVIEW_TARGET = (0.18, 0.0, TABLE_TOP_Z + 0.01)

# 放置区：桌面上的蓝色平面标记（纯渲染、不参与碰撞）。
# 位置选在物体生成区域（y ∈ [-0.08, 0.08]）之外，避免与初始布局重叠。
BLUE_ZONE_CENTER = (0.18, -0.15, TABLE_TOP_Z + 0.00015)
BLUE_ZONE_HALF = 0.045

# 末端相机：完全沿用旧项目 robot_arm 的相机定义
#   camera_flange.urdf.xacro 中 camera_flange_optical_link 的光心即镜头中心，
#   +Z 为视线方向（z 前 / x 右 / y 下，CV 惯例）；
#   configs/camera_config.yaml 中 horizontal_fov=1.185 rad、near=0.10
WRIST_CAM_NAME = "wrist_cam"
WRIST_CAM_LINK = "camera_flange_optical_link"
WRIST_CAM_FOVY = 53.6      # 由水平 67.9° 与 4:3 画面换算得到
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

ARM_JOINTS = [
    ("joint2_to_joint1", "joint1", "joint2"),
    ("joint3_to_joint2", "joint2", "joint3"),
    ("joint4_to_joint3", "joint3", "joint4"),
    ("joint5_to_joint4", "joint4", "joint5"),
    ("joint6_to_joint5", "joint5", "joint6"),
    ("joint6output_to_joint6", "joint6", "joint6_flange"),
]

GRIPPER_MASTER = "gripper_controller"

GRIPPER_LINKS = [
    "gripper_base",
    "gripper_left1",
    "gripper_left2",
    "gripper_left3",
    "gripper_right1",
    "gripper_right2",
    "gripper_right3",
]

# 夹爪指片在 CAD 里本来就互相嵌套（连杆结构），若开启彼此碰撞，
# 求解器会产生巨大的互穿约束力，把夹持力全部抵消，物体会被顶开。
# 因此只让夹爪和外部物体（方块、桌面）发生接触。
GRIPPER_PAIRS = [
    (a, b) for i, a in enumerate(GRIPPER_LINKS) for b in GRIPPER_LINKS[i + 1 :]
]

LINK_RGBA = {
    "g_base": "0.85 0.85 0.88 1",
    "joint1": "0.85 0.85 0.88 1",
    "joint2": "0.85 0.85 0.88 1",
    "joint3": "0.85 0.85 0.88 1",
    "joint4": "0.80 0.80 0.84 1",
    "joint5": "0.80 0.80 0.84 1",
    "joint6": "0.80 0.80 0.84 1",
    "joint6_flange": "0.35 0.35 0.38 1",
    "camera_flange": "0.20 0.20 0.22 1",
    "gripper_base": "0.25 0.25 0.28 1",
    "gripper_left1": "0.30 0.30 0.33 1",
    "gripper_left2": "0.30 0.30 0.33 1",
    "gripper_left3": "0.30 0.30 0.33 1",
    "gripper_right1": "0.30 0.30 0.33 1",
    "gripper_right2": "0.30 0.30 0.33 1",
    "gripper_right3": "0.30 0.30 0.33 1",
}

# ---------------------------------------------------------------- 数学工具


def rpy_to_quat(roll: float, pitch: float, yaw: float) -> tuple[float, float, float, float]:
    """URDF 固定轴 XYZ 欧拉角 -> 四元数 (w, x, y, z)。"""
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    return w, x, y, z


def parse_vec(text: str | None, default=(0.0, 0.0, 0.0)) -> tuple[float, float, float]:
    if not text:
        return default
    vals = [float(v) for v in text.split()]
    return tuple(vals)  # type: ignore[return-value]


def fmt(values) -> str:
    return " ".join(f"{v:.6g}" for v in values)


def look_at_xyaxes(eye, target, up=(0.0, 0.0, 1.0)) -> tuple[tuple, tuple]:
    """返回 MuJoCo camera 的 xyaxes：x 轴向右，y 轴向上，-z 为视线方向。"""

    def sub(a, b):
        return tuple(a[i] - b[i] for i in range(3))

    def cross(a, b):
        return (
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        )

    def norm(a):
        n = math.sqrt(sum(v * v for v in a))
        return tuple(v / n for v in a)

    forward = norm(sub(target, eye))          # 视线方向
    z_axis = tuple(-v for v in forward)       # 相机坐标系 +Z 指回相机
    x_axis = norm(cross(up, z_axis))
    y_axis = cross(z_axis, x_axis)
    return x_axis, y_axis


# ---------------------------------------------------------------- URDF 解析


class UrdfModel:
    def __init__(self, path: Path):
        root = ET.parse(path).getroot()
        self.links = {link.get("name"): link for link in root.findall("link")}
        self.joints = {joint.get("name"): joint for joint in root.findall("joint")}
        self.child_of: dict[str, ET.Element] = {}
        for joint in self.joints.values():
            self.child_of[joint.find("child").get("link")] = joint
        self.root_link = next(
            name for name in self.links if name not in self.child_of
        )

    def children(self, link_name: str) -> list[ET.Element]:
        return [
            j
            for j in self.joints.values()
            if j.find("parent").get("link") == link_name
        ]


def quat_mul(a, b):
    """四元数乘法 (w,x,y,z)，结果等价于 R(a) @ R(b)。"""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ]
    )


def mat_to_quat(mat: np.ndarray):
    """旋转矩阵 -> 四元数 (w,x,y,z)。"""
    m = np.asarray(mat, dtype=float)
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0:
        s = math.sqrt(trace + 1.0) * 2
        return np.array([0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s])
    if m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        return np.array([(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s])
    if m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        return np.array([(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s])
    s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
    return np.array([(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s])


def link_inertial_xml(link: ET.Element, indent: str) -> str:
    inert = link.find("inertial")
    if inert is None:
        # URDF 里的虚拟 link（相机帧等）没有质量，给一个极小值避免 MuJoCo 报错
        return f'{indent}<inertial pos="0 0 0" mass="0.0005" diaginertia="1e-9 1e-9 1e-9"/>\n'

    origin = inert.find("origin")
    xyz = parse_vec(origin.get("xyz") if origin is not None else None)
    rpy = parse_vec(origin.get("rpy") if origin is not None else None)
    mass = float(inert.find("mass").get("value"))
    i = inert.find("inertia")
    ixx = float(i.get("ixx"))
    iyy = float(i.get("iyy"))
    izz = float(i.get("izz"))
    ixy = float(i.get("ixy"))
    ixz = float(i.get("ixz"))
    iyz = float(i.get("iyz"))

    # MuJoCo 不接受 fullinertia 与惯性姿态同时给出，这里做特征分解：
    # I = R diag(λ) R^T，把 R 折进 inertial 的 quat，只留 diaginertia。
    inertia = np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]], dtype=float)
    eigvals, eigvecs = np.linalg.eigh(inertia)
    if np.linalg.det(eigvecs) < 0:
        eigvecs[:, 0] *= -1
    q_urdf = np.array(rpy_to_quat(*rpy))
    q_eig = mat_to_quat(eigvecs)
    quat = quat_mul(q_urdf, q_eig)
    quat /= np.linalg.norm(quat)
    eigvals = np.clip(eigvals, 1e-9, None)

    return (
        f'{indent}<inertial pos="{fmt(xyz)}" quat="{fmt(quat)}" mass="{mass:.6g}" '
        f'diaginertia="{eigvals[0]:.6g} {eigvals[1]:.6g} {eigvals[2]:.6g}"/>\n'
    )


def link_geoms_xml(link: ET.Element, indent: str) -> str:
    """只用 URDF 的 visual 网格生成 geom：STL 同时承担显示与碰撞。

    collision 单独提供的 *_meters.stl 与 visual 网格几何重合，同时保留会让
    MuJoCo 里出现两份互相穿插的碰撞体，因此这里只取 visual。
    """
    name = link.get("name")
    rgba = LINK_RGBA.get(name, "0.6 0.6 0.6 1")
    node = link.find("visual")
    if node is None:
        return ""
    mesh = node.find("geometry/mesh")
    if mesh is None:
        return ""
    stl = Path(mesh.get("filename").split("/")[-1]).with_suffix(".stl").stem
    origin = node.find("origin")
    xyz = parse_vec(origin.get("xyz") if origin is not None else None)
    rpy = parse_vec(origin.get("rpy") if origin is not None else None)
    quat = rpy_to_quat(*rpy)
    # 夹爪指片用更硬的接触参数，保证 30 mm 方块能被稳定夹住而不是陷入指片
    extra = (
        ' solref="0.004 1" solimp="0.9 0.95 0.001"'
        if name in GRIPPER_LINKS
        else ""
    )
    return (
        f'{indent}<geom name="{name}_geom" type="mesh" mesh="{stl}" '
        f'pos="{fmt(xyz)}" quat="{fmt(quat)}" rgba="{rgba}" '
        f'contype="1" conaffinity="1" friction="1.0 0.02 0.001" group="1"{extra}/>\n'
    )


def joint_origin_xml(joint: ET.Element, indent: str) -> tuple[str, str]:
    origin = joint.find("origin")
    xyz = parse_vec(origin.get("xyz") if origin is not None else None)
    rpy = parse_vec(origin.get("rpy") if origin is not None else None)
    quat = rpy_to_quat(*rpy)
    return fmt(xyz), fmt(quat)


def build_body(
    urdf: UrdfModel,
    link_name: str,
    parent_joint: ET.Element | None,
    indent: str,
    pos: str,
    quat: str,
) -> str:
    """递归输出一个 body 及其子树。

    parent_joint 是连接「父 body -> 本 body」的 URDF 关节：
      - fixed  : MuJoCo 没有 fixed 关节，位姿直接并入 body 的 pos/quat；
      - revolute: 在 body 内输出同名 hinge（坐标系即 body 坐标系）。
    """
    link = urdf.links[link_name]
    out = [f'{indent}<body name="{link_name}" pos="{pos}" quat="{quat}">\n']
    out.append(link_inertial_xml(link, indent + "  "))
    out.append(link_geoms_xml(link, indent + "  "))

    if parent_joint is not None and parent_joint.get("type") in ("revolute", "continuous"):
        axis = parent_joint.find("axis")
        axis_xyz = parse_vec(axis.get("xyz") if axis is not None else None)
        limit = parent_joint.find("limit")
        lower = float(limit.get("lower", 0.0)) if limit is not None else 0.0
        upper = float(limit.get("upper", 0.0)) if limit is not None else 0.0
        out.append(
            f'{indent}  <joint name="{parent_joint.get("name")}" type="hinge" '
            f'axis="{fmt(axis_xyz)}" range="{lower:.6g} {upper:.6g}" '
            f'damping="0.02" armature="0.0002" frictionloss="0.005"/>\n'
        )

    # TCP 站点：gripper_tcp 是 fixed link，没有几何体，换成 site 方便 IK 取位姿
    if link_name == "gripper_tcp":
        out.append(
            f'{indent}  <site name="tcp" pos="0 0 0" size="0.006" rgba="0 0 0 0"/>\n'
        )

    # 末端相机：直接挂在旧项目定义的光学帧上（光心与朝向完全复现）
    #   相机坐标系 -Z 为视线，而光学帧 +Z 为视线，故 Z_cam = -Z_opt
    if link_name == WRIST_CAM_LINK:
        out.append(
            f'{indent}  <camera name="{WRIST_CAM_NAME}" pos="0 0 0" '
            f'xyaxes="1 0 0 0 -1 0" fovy="{WRIST_CAM_FOVY}"/>\n'
        )

    for joint in urdf.children(link_name):
        cpos, cquat = joint_origin_xml(joint, indent + "  ")
        child = joint.find("child").get("link")
        out.append(build_body(urdf, child, joint, indent + "  ", cpos, cquat))

    out.append(f"{indent}</body>\n")
    return "".join(out)


# ---------------------------------------------------------------- 场景组装


def scene_xml(urdf: UrdfModel) -> str:
    mesh_names = sorted(p.stem for p in (ASSETS / "meshes").glob("*.stl"))

    # world -> g_base 的 fixed 变换（URDF 里带 3cm 抬升，这里再叠加桌面高度）
    root_joint = urdf.children(urdf.root_link)[0]
    rpos, rquat = joint_origin_xml(root_joint, "")
    rpos_vec = parse_vec(rpos)
    mount_pos = (rpos_vec[0], rpos_vec[1], TABLE_TOP_Z + rpos_vec[2])

    cam_x, cam_y = look_at_xyaxes(CAMERA_POS, CAMERA_TARGET)

    parts: list[str] = []
    parts.append('<mujoco model="mycobot_280_m5_vlm_scene">\n')
    parts.append('  <compiler angle="radian" meshdir="meshes" autolimits="true"/>\n')
    parts.append(
        '  <option timestep="0.002" integrator="implicitfast" cone="elliptic" '
        'impratio="10" noslip_iterations="5" gravity="0 0 -9.81"/>\n'
    )
    parts.append('  <visual>\n')
    parts.append('    <global offwidth="1280" offheight="1024" elevation="-20" azimuth="135"/>\n')
    parts.append('    <quality shadowsize="2048"/>\n')
    parts.append('    <headlight diffuse="0.45 0.45 0.45" ambient="0.35 0.35 0.35" specular="0 0 0"/>\n')
    parts.append('  </visual>\n')

    # ---------------- asset
    parts.append("  <asset>\n")
    for name in mesh_names:
        parts.append(f'    <mesh name="{name}" file="{name}.stl" scale="1 1 1"/>\n')
    parts.append('    <texture name="grid" type="2d" builtin="checker" rgb1="0.25 0.27 0.30" '
                 'rgb2="0.32 0.34 0.38" width="512" height="512"/>\n')
    parts.append('    <material name="grid_mat" texture="grid" texrepeat="6 6" reflectance="0.05"/>\n')
    parts.append('    <material name="table_mat" rgba="0.62 0.62 0.66 1"/>\n')
    parts.append("  </asset>\n")

    # ---------------- default
    parts.append("  <default>\n")
    parts.append('    <geom rgba="0.7 0.7 0.72 1" friction="1.0 0.02 0.001"/>\n')
    parts.append("  </default>\n")

    # ---------------- worldbody
    parts.append("  <worldbody>\n")
    parts.append('    <light name="key" pos="0.4 0.2 1.9" dir="-0.2 0 -1" directional="true" '
                 'diffuse="0.8 0.8 0.8" specular="0.1 0.1 0.1" castshadow="true"/>\n')
    parts.append('    <light name="fill" pos="-0.4 -0.6 1.6" dir="0.3 0.4 -1" directional="true" '
                 'diffuse="0.35 0.35 0.35" castshadow="false"/>\n')
    parts.append('    <geom name="floor" type="plane" size="2 2 0.02" pos="0 0 0" '
                 'material="grid_mat" contype="1" conaffinity="1"/>\n')

    # 桌子
    parts.append('    <body name="table" pos="' + fmt(TABLE_CENTER) + '">\n')
    parts.append('      <geom name="table_top" type="box" size="' + fmt([s / 2 for s in TABLE_SIZE]) +
                 '" material="table_mat" contype="1" conaffinity="1"/>\n')
    for i, (sx, sy) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))):
        lx = sx * (TABLE_SIZE[0] / 2 - 0.03)
        ly = sy * (TABLE_SIZE[1] / 2 - 0.03)
        parts.append(
            f'      <geom name="leg_{i}" type="box" pos="{lx:.4f} {ly:.4f} '
            f'-{TABLE_SIZE[2] / 2 + 0.35:.4f}" size="0.02 0.02 0.35" material="table_mat" '
            f'contype="1" conaffinity="1"/>\n'
        )
    parts.append("    </body>\n")

    # 放置区：蓝色平面标记，只用于"把物体放到蓝色区域"任务的落点判定与可视化
    parts.append(
        f'    <geom name="blue_zone" type="box" pos="{fmt(BLUE_ZONE_CENTER)}" '
        f'size="{BLUE_ZONE_HALF:.4f} {BLUE_ZONE_HALF:.4f} 0.0001" '
        f'rgba="0.10 0.35 0.90 1" contype="0" conaffinity="0"/>\n'
    )

    # 机器人（world -> g_base 固定连接）
    parts.append(build_body(urdf, "g_base", root_joint, "    ", fmt(mount_pos), rquat))
    parts.append(
        f"    <!-- robot mount: g_base at z={TABLE_TOP_Z + rpos_vec[2]:.4f} "
        f"(table top {TABLE_TOP_Z} + urdf offset {rpos_vec[2]}) -->\n"
    )

    # 外部 RGB-D 相机（固定视角，等价于参考项目里的 T_wc 固定外参）
    parts.append(
        f'    <camera name="{CAMERA_NAME}" pos="{fmt(CAMERA_POS)}" '
        f'xyaxes="{fmt(cam_x + cam_y)}" fovy="{CAMERA_FOVY}"/>\n'
    )

    overview_x, overview_y = look_at_xyaxes(OVERVIEW_POS, OVERVIEW_TARGET)
    parts.append(
        f'    <camera name="overview_cam" pos="{fmt(OVERVIEW_POS)}" '
        f'xyaxes="{fmt(overview_x + overview_y)}" fovy="{CAMERA_FOVY}"/>\n'
    )

    # 待抓取物体
    # 接触设置按「能被两指稳定夹持」标定：
    #   condim=6 补上抗扭/抗滚（默认 3 只有滑动摩擦，球体会在两指间打转）
    #   solref/solimp 用硬接触，避免软接触在抬升时产生蠕动式滑移
    for name, pos, rgba, shape, size, mass in OBJECTS:
        parts.append(f'    <body name="{name}" pos="{fmt(pos)}">\n')
        parts.append(f'      <freejoint name="{name}_free"/>\n')
        contact = (
            'friction="1.6 0.01 0.0005" condim="6" '
            'solref="0.002 1" solimp="0.95 0.99 0.001" '
            'contype="1" conaffinity="1"'
        )
        if shape == "box":
            parts.append(
                f'      <geom name="{name}_geom" type="box" size="{size:.4g} {size:.4g} '
                f'{size:.4g}" mass="{mass}" rgba="{fmt(rgba)}" {contact}/>\n'
            )
        else:
            parts.append(
                f'      <geom name="{name}_geom" type="sphere" size="{size:.4g}" mass="{mass}" '
                f'rgba="{fmt(rgba)}" {contact}/>\n'
            )
            # 果柄：只参与渲染（VLM 靠它分辨这是苹果），不参与碰撞；
            # 做短做细，避免它的像素把点云最高点抬高、进而带偏抓取高度
            parts.append(
                f'      <geom name="{name}_stem" type="cylinder" pos="0 0 {size:.4g}" '
                f'size="0.0018 0.005" rgba="0.35 0.22 0.10 1" contype="0" conaffinity="0"/>\n'
            )
        parts.append("    </body>\n")

    parts.append("  </worldbody>\n")

    # ---------------- contact: 关闭夹爪内部自碰撞
    parts.append("  <contact>\n")
    for a, b in GRIPPER_PAIRS:
        parts.append(f'    <exclude body1="{a}" body2="{b}"/>\n')
    parts.append("  </contact>\n")

    # ---------------- equality: URDF mimic -> 线性关节约束
    parts.append("  <equality>\n")
    for joint in urdf.joints.values():
        mimic = joint.find("mimic")
        if mimic is None:
            continue
        master = mimic.get("joint")
        mult = float(mimic.get("multiplier", 1.0))
        offset = float(mimic.get("offset", 0.0))
        # 约束: child - (offset + mult * master) = 0
        parts.append(
            f'    <joint name="mimic_{joint.get("name")}" joint1="{joint.get("name")}" '
            f'joint2="{master}" polycoef="{offset:.6g} {mult:.6g} 0 0 0" '
            f'solref="0.002 1" solimp="0.95 0.99 0.001"/>\n'
        )
    parts.append("  </equality>\n")

    # ---------------- actuator
    parts.append("  <actuator>\n")
    for jname, _, _ in ARM_JOINTS:
        parts.append(
            f'    <position name="act_{jname}" joint="{jname}" kp="120" kv="6" '
            f'forcerange="-3 3" ctrlrange="-3.15 3.15"/>\n'
        )
    parts.append(
        f'    <position name="act_gripper" joint="{GRIPPER_MASTER}" kp="6" kv="0.4" '
        f'forcerange="-8 8" ctrlrange="-0.45 0.15"/>\n'
    )
    parts.append("  </actuator>\n")

    # ---------------- sensor
    parts.append("  <sensor>\n")
    for jname, _, _ in ARM_JOINTS:
        parts.append(f'    <jointpos joint="{jname}"/>\n')
    parts.append(f'    <jointpos joint="{GRIPPER_MASTER}"/>\n')
    parts.append('    <framepos name="tcp_pos" objtype="site" objname="tcp"/>\n')
    parts.append('    <framequat name="tcp_quat" objtype="site" objname="tcp"/>\n')
    parts.append("  </sensor>\n")

    parts.append("</mujoco>\n")
    return "".join(parts)


def main() -> None:
    urdf = UrdfModel(URDF_PATH)
    xml = scene_xml(urdf)
    OUT_PATH.write_text(xml, encoding="utf-8")
    print(f"已生成 {OUT_PATH} ({len(xml)} 字节)")
    print(f"物体: {[o[0] for o in OBJECTS]}")
    print(f"相机: {CAMERA_NAME} pos={CAMERA_POS} fovy={CAMERA_FOVY} res={CAMERA_WIDTH}x{CAMERA_HEIGHT}")


if __name__ == "__main__":
    main()
