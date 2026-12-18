#!/usr/bin/env python3
"""模型与渲染链路的自检脚本。

检查项:
    1. MJCF 能被 MuJoCo 加载，关节/执行器数量正确；
    2. 待机位姿下 TCP 位姿合理；
    3. 无窗口渲染 RGB-D 可用，深度数值与解析几何一致；
    4. 逆运动学能收敛到方块上方 10 cm 的位姿。

用法:
    MUJOCO_GL=egl python tools/smoke_test.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PKG_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG_ROOT))

from mycobot_vlm_grasp.env.mujoco_env import MujocoGraspEnv  # noqa: E402
from mycobot_vlm_grasp.pipeline import load_config  # noqa: E402
from mycobot_vlm_grasp.control.ik import ArmIK  # noqa: E402


def main() -> int:
    cfg = load_config()
    env = MujocoGraspEnv(cfg)
    print(f"模型: nq={env.model.nq} nv={env.model.nv} nu={env.model.nu} nbody={env.model.nbody}")
    print(f"臂关节 qpos 地址: {env.arm_qpos_adr}")
    print(f"夹爪 qpos 地址  : {env.gripper_qpos_adr}")
    print(f"物体: {env.object_names()}")

    env.reset()
    T_tcp = env.tcp_pose()
    print(f"待机 TCP 位置: {np.round(T_tcp[:3, 3], 4)}")
    print(f"待机 TCP 姿态(+Z): {np.round(T_tcp[:3, 2], 3)}")

    rgb, depth = env.render_rgbd()
    print(f"RGB {rgb.shape} {rgb.dtype} 均值={rgb.mean():.1f}")
    print(f"深度 min={depth.min():.4f} max={depth.max():.4f} 中位={np.median(depth):.4f}")

    # 用图像中心像素的解析射线-平面交点校验深度换算
    K = env.camera_intrinsics()
    T_wc = env.camera_pose()
    u, v = K["width"] // 2, K["height"] // 2
    ray_cam = np.array([(u - K["cx"]) / K["fx"], (v - K["cy"]) / K["fy"], 1.0])
    ray_world = T_wc[:3, :3] @ ray_cam
    origin = T_wc[:3, 3]
    if abs(ray_world[2]) > 1e-6:
        table = env.model.geom("table_top")
        table_z = env.data.geom_xpos[table.id, 2] + table.size[2]
        # ray_cam 的 z 分量为 1，射线参数等于相机 z 深度。
        expected = (table_z - origin[2]) / ray_world[2]
        print(f"图像中心解析深度(到桌面) = {expected:.4f} m, 渲染深度 = {depth[v, u]:.4f} m, "
              f"误差 {(depth[v, u] - expected) * 1000:.2f} mm")

    out_dir = Path("/tmp/vlm_smoke")
    out_dir.mkdir(parents=True, exist_ok=True)
    import cv2

    cv2.imwrite(str(out_dir / "rgb.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(out_dir / "depth.png"), np.clip(depth / 2.0 * 255, 0, 255).astype(np.uint8))

    ik = ArmIK(env, cfg)
    target = np.eye(4)
    target[:3, :3] = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=float)
    target[:3, 3] = env.object_position("cube_red") + np.array([0.0, 0.0, 0.10])
    q, ok, err = ik.solve(target)
    print(f"IK: 收敛={ok} 位置误差={err * 1000:.2f} mm q={np.round(q, 3)}")
    print(f"RGB/深度已保存到 {out_dir}")
    env.close()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
