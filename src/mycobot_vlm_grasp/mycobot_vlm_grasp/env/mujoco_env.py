"""MuJoCo 环境封装：加载模型、步进、渲染 RGB-D、关节与物体状态读写。

约定：
    * 世界坐标系 z 轴朝上，桌面在 z=0.75；
    * 相机固定安装在场景中（external_cam），外参由 data.cam_xpos / cam_xmat 实时给出；
    * 深度图统一转成米制，点云使用 OpenCV 相机约定（x 右、y 下、z 前）。
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Tuple

import numpy as np

import mujoco

ARM_JOINTS = [
    "joint2_to_joint1",
    "joint3_to_joint2",
    "joint4_to_joint3",
    "joint5_to_joint4",
    "joint6_to_joint5",
    "joint6output_to_joint6",
]
GRIPPER_MASTER = "gripper_controller"
MIMIC_JOINTS = [
    "gripper_base_to_gripper_left2",
    "gripper_left3_to_gripper_left1",
    "gripper_base_to_gripper_right3",
    "gripper_base_to_gripper_right2",
    "gripper_right3_to_gripper_right1",
]


def quat_wxyz_to_mat(quat: np.ndarray) -> np.ndarray:
    """四元数 (w,x,y,z) -> 旋转矩阵，直接用 MuJoCo 内置的 mju_quat2Mat。"""
    mat = np.zeros(9, dtype=np.float64)
    mujoco.mju_quat2Mat(mat, np.asarray(quat, dtype=np.float64))
    return mat.reshape(3, 3)


def mat_to_quat_wxyz(mat: np.ndarray) -> np.ndarray:
    """旋转矩阵 -> 四元数 (w,x,y,z)，直接用 MuJoCo 内置的 mju_mat2Quat。"""
    quat = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(quat, np.asarray(mat, dtype=np.float64).reshape(9))
    return quat


class MujocoGraspEnv:
    def __init__(self, cfg: dict, model_path: str | Path | None = None):
        self.cfg = cfg
        scene_cfg = cfg["scene"]
        model_file = Path(model_path) if model_path else self._resolve(scene_cfg["model_path"])
        self.model = mujoco.MjModel.from_xml_path(str(model_file))
        self.data = mujoco.MjData(self.model)

        self.width = int(scene_cfg["image_width"])
        self.height = int(scene_cfg["image_height"])
        self.camera_name = scene_cfg["camera"]

        self.arm_qpos_adr = np.array(
            [self.model.joint(n).qposadr[0] for n in ARM_JOINTS], dtype=int
        )
        self.arm_dof_adr = np.array(
            [self.model.joint(n).dofadr[0] for n in ARM_JOINTS], dtype=int
        )
        self.arm_act_ids = np.array(
            [self.model.actuator(f"act_{n}").id for n in ARM_JOINTS], dtype=int
        )
        self.gripper_qpos_adr = int(self.model.joint(GRIPPER_MASTER).qposadr[0])
        self.gripper_act_id = self.model.actuator("act_gripper").id
        self.mimic_qpos_adr = [int(self.model.joint(n).qposadr[0]) for n in MIMIC_JOINTS]

        self.tcp_site_id = self.model.site(cfg["robot"]["tcp_site"]).id
        self.camera_id = self.model.camera(self.camera_name).id

        # 近裁剪：手腕相机装在夹爪上方，需要裁掉自身几何，否则画面被夹爪挡住
        znear_m = float(scene_cfg.get("camera_znear_m", 0.0) or 0.0)
        if znear_m > 0:
            self.model.vis.map.znear = znear_m / float(self.model.stat.extent)

        self.renderer = mujoco.Renderer(self.model, self.height, self.width)
        self.step_observer = None  # 可选的物理步前只读回调

        # 可选的可视化窗口（mujoco.viewer.launch_passive），由 attach_viewer 注入
        self.viewer = None
        self._sync_every = 5
        self._steps_since_sync = 0
        self._realtime = False
        self._wall_start = None
        self._sim_start = 0.0

        self.reset()

    # ------------------------------------------------------------ 基础工具

    @staticmethod
    def _resolve(path: str | Path) -> Path:
        p = Path(path)
        if p.is_absolute():
            return p
        pkg_root = Path(__file__).resolve().parents[2]
        return pkg_root / p

    def reset(self, qpos: np.ndarray | None = None) -> None:
        mujoco.mj_resetData(self.model, self.data)
        home = np.array(qpos if qpos is not None else self.cfg["robot"]["home_qpos"], dtype=float)
        self.data.qpos[self.arm_qpos_adr] = home
        self.data.qpos[self.gripper_qpos_adr] = self.cfg["robot"]["gripper_open"]
        for adr, joint, mult in zip(
            self.mimic_qpos_adr, MIMIC_JOINTS, [1.0, -1.0, -1.0, -1.0, 1.0]
        ):
            self.data.qpos[adr] = mult * self.cfg["robot"]["gripper_open"]
        mujoco.mj_forward(self.model, self.data)
        self.set_arm_target(home)
        self.set_gripper_target(self.cfg["robot"]["gripper_open"])
        self.step(600)

    def step(self, n: int = 1) -> None:
        for _ in range(int(n)):
            if self.step_observer is not None:
                self.step_observer(self.model, self.data)
            mujoco.mj_step(self.model, self.data)
            if self.viewer is None:
                continue
            self._steps_since_sync += 1
            if self._steps_since_sync >= self._sync_every:
                self._steps_since_sync = 0
                self.viewer.sync()
                if self._realtime:
                    self._pace_to_realtime()

    def attach_viewer(self, viewer, realtime: bool = True, sync_every: int = 5) -> None:
        """挂上 mujoco 的可视化窗口，让 step() 边仿真边刷新画面。

        realtime=True 时按仿真时间对齐墙钟（否则仿真比实时快很多，画面一闪而过）。
        """
        self.viewer = viewer
        self._realtime = realtime
        self._sync_every = max(int(sync_every), 1)
        self._wall_start = time.time()
        self._sim_start = float(self.data.time)

    def _pace_to_realtime(self) -> None:
        target = self._wall_start + (float(self.data.time) - self._sim_start)
        delay = target - time.time()
        if delay > 0:
            time.sleep(delay)

    # ------------------------------------------------------------ 控制接口

    def set_arm_target(self, q: np.ndarray) -> None:
        self.data.ctrl[self.arm_act_ids] = q

    def set_gripper_target(self, value: float) -> None:
        self.data.ctrl[self.gripper_act_id] = float(
            np.clip(value, -0.45, 0.15)
        )

    def get_arm_qpos(self) -> np.ndarray:
        return self.data.qpos[self.arm_qpos_adr].copy()

    def get_arm_qvel(self) -> np.ndarray:
        return self.data.qvel[self.arm_dof_adr].copy()

    def get_gripper_qpos(self) -> float:
        return float(self.data.qpos[self.gripper_qpos_adr])

    def simulate(self, seconds: float, keep_target: bool = True) -> None:
        """按模型步长推进指定的仿真秒数（默认保持当前控制目标）。"""
        steps = int(round(seconds / self.model.opt.timestep))
        if keep_target:
            self.step(steps)
        else:
            for _ in range(steps):
                mujoco.mj_step(self.model, self.data)

    # ------------------------------------------------------------ 位姿查询

    def tcp_pose(self) -> np.ndarray:
        """返回 TCP site 的世界位姿 4x4（+Z 为夹爪接近方向）。"""
        T = np.eye(4)
        T[:3, :3] = self.data.site_xmat[self.tcp_site_id].reshape(3, 3)
        T[:3, 3] = self.data.site_xpos[self.tcp_site_id]
        return T

    def body_pose(self, name: str) -> np.ndarray:
        T = np.eye(4)
        T[:3, :3] = self.data.body(name).xmat.reshape(3, 3)
        T[:3, 3] = self.data.body(name).xpos
        return T

    def object_position(self, name: str) -> np.ndarray:
        return self.data.body(name).xpos.copy()

    # ------------------------------------------------------------ 相机与点云

    def camera_intrinsics(self) -> dict:
        fovy = float(self.model.cam_fovy[self.camera_id]) * math.pi / 180.0
        fy = (self.height / 2.0) / math.tan(fovy / 2.0)
        return {
            "fx": fy,
            "fy": fy,
            "cx": self.width / 2.0,
            "cy": self.height / 2.0,
            "width": self.width,
            "height": self.height,
        }

    def camera_pose(self) -> np.ndarray:
        """返回 T_wc：相机(OpenCV 约定，x 右 y 下 z 前) -> 世界。"""
        T = np.eye(4)
        R_mj = self.data.cam_xmat[self.camera_id].reshape(3, 3)
        # MuJoCo 相机是 OpenGL 约定（x 右, y 上, -z 前），绕 x 轴翻 180° 转到 OpenCV 约定
        T[:3, :3] = R_mj @ np.diag([1.0, -1.0, -1.0])
        T[:3, 3] = self.data.cam_xpos[self.camera_id]
        return T

    def render_rgbd(self, camera: str | None = None) -> Tuple[np.ndarray, np.ndarray]:
        """渲染一帧 RGB 与米制深度。

        camera 为空时用配置里的主相机；传其他相机名可渲染对照视角。
        深度渲染开关是渲染器上的全局状态，必须每帧显式开/关，
        否则第二次调用拿到的“RGB”其实是深度图。
        """
        mujoco.mj_forward(self.model, self.data)
        self.renderer.update_scene(self.data, camera=camera or self.camera_name)
        self.renderer.disable_depth_rendering()
        rgb = self.renderer.render().copy()

        self.renderer.enable_depth_rendering()
        depth_raw = self.renderer.render().copy()
        self.renderer.disable_depth_rendering()
        depth = self._depth_to_meters(depth_raw)
        return rgb, depth

    def _depth_to_meters(self, depth_raw: np.ndarray) -> np.ndarray:
        """MuJoCo 的深度缓冲本身就是米制（无几何处为远平面 50 m），直接使用。"""
        depth = depth_raw.astype(np.float32)
        depth[~np.isfinite(depth)] = 0.0
        depth[depth >= 49.9] = 0.0  # 天空/背景归零，避免当成有效点云
        return depth

    def depth_to_world(self, depth: np.ndarray) -> np.ndarray:
        """把深度图反投影成世界坐标点云 (H, W, 3)。"""
        K = self.camera_intrinsics()
        T_wc = self.camera_pose()
        u, v = np.meshgrid(np.arange(self.width), np.arange(self.height))
        x = (u - K["cx"]) * depth / K["fx"]
        y = (v - K["cy"]) * depth / K["fy"]
        pts_cam = np.stack([x, y, depth], axis=-1)
        R, t = T_wc[:3, :3], T_wc[:3, 3]
        return pts_cam @ R.T + t

    # ------------------------------------------------------------ 物体操作

    def set_object_pose(self, name: str, xyz, yaw: float = 0.0) -> None:
        jid = self.model.body(name).jntadr[0]
        if jid < 0 or self.model.jnt_type[jid] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError(f"{name} 不是自由物体，无法设置位姿")
        adr = self.model.jnt_qposadr[jid]
        quat = np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])
        self.data.qpos[adr : adr + 3] = np.asarray(xyz, dtype=float)
        self.data.qpos[adr + 3 : adr + 7] = quat
        self.data.qvel[self.model.jnt_dofadr[jid] : self.model.jnt_dofadr[jid] + 6] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def object_names(self) -> list[str]:
        """所有可抓取的自由物体（方块、苹果……），按 MuJoCo body 顺序。"""
        names = []
        for i in range(self.model.nbody):
            body = self.model.body(i)
            if body.jntnum[0] == 0:
                continue
            jid = int(body.jntadr[0])
            if self.model.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE:
                names.append(body.name)
        return names

    def close(self) -> None:
        self.renderer.close()
