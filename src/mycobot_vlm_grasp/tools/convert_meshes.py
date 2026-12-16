#!/usr/bin/env python3
"""把 robot_arm 包里的可视化 DAE 网格批量转换成 MuJoCo 可加载的二进制 STL。

MuJoCo 的 mesh 只支持 STL / OBJ / MSH，不支持 URDF 常用的 DAE(COLLADA)，
所以需要在建模前做一次离线转换。转换结果放在 assets/meshes/ 下。

用法:
    python3 tools/convert_meshes.py
"""

from pathlib import Path
import sys

import numpy as np
import trimesh

PKG_ROOT = Path(__file__).resolve().parents[1]
SRC_MESH_DIR = PKG_ROOT.parent / "robot_arm" / "urdf" / "meshes"
DST_MESH_DIR = PKG_ROOT / "assets" / "meshes"

# URDF 中实际引用到的网格（world/相机等虚拟 link 没有几何体）
MESH_FILES = [
    "body/G_base.dae",
    "body/joint1.dae",
    "body/joint2.dae",
    "body/joint3.dae",
    "body/joint4.dae",
    "body/joint5.dae",
    "body/joint6.dae",
    "body/joint7.dae",
    "sensors/camera_flange.dae",
    "adaptive_gripper/gripper_base.dae",
    "adaptive_gripper/gripper_left1.dae",
    "adaptive_gripper/gripper_left2.dae",
    "adaptive_gripper/gripper_left3.dae",
    "adaptive_gripper/gripper_right1.dae",
    "adaptive_gripper/gripper_right2.dae",
    "adaptive_gripper/gripper_right3.dae",
]


def convert_one(rel_path: str) -> None:
    src = SRC_MESH_DIR / rel_path
    if not src.exists():
        raise FileNotFoundError(src)

    scene = trimesh.load(str(src), force="scene")
    mesh = scene.to_mesh()

    # DAE 有时以毫米为单位，按包围盒尺寸自动判断并换算成米
    extent = mesh.extents
    if np.max(extent) > 10.0:
        mesh.apply_scale(0.001)
        extent = mesh.extents

    dst = DST_MESH_DIR / Path(rel_path).with_suffix(".stl").name
    dst.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(dst, file_type="stl")

    print(
        f"{rel_path:42s} -> {dst.name:28s} "
        f"extent(m)=[{extent[0]:.4f} {extent[1]:.4f} {extent[2]:.4f}] "
        f"faces={len(mesh.faces)}"
    )


def main() -> int:
    DST_MESH_DIR.mkdir(parents=True, exist_ok=True)
    for rel in MESH_FILES:
        convert_one(rel)
    print(f"\n共转换 {len(MESH_FILES)} 个网格 -> {DST_MESH_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
