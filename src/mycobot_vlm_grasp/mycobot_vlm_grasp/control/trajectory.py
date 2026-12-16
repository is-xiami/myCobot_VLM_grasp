"""轨迹执行：关节空间五点式插值、直线笛卡尔运动、夹爪开合。

参考项目的做法是「关节空间五次多项式 + 笛卡尔直线 + 逐步闭合夹爪」，
这里保持同样的结构，只是把求解器换成 MuJoCo 的逆运动学。
"""

from __future__ import annotations

import numpy as np

from ..env.mujoco_env import MujocoGraspEnv, mat_to_quat_wxyz, quat_wxyz_to_mat
from .ik import ArmIK


def quintic_scale(t: float) -> float:
    """归一化时间 t∈[0,1] 的五次多项式位置曲线（起止速度、加速度均为 0）。"""
    t = float(np.clip(t, 0.0, 1.0))
    return 10 * t**3 - 15 * t**4 + 6 * t**5


def slerp(R_start: np.ndarray, R_goal: np.ndarray, s: float) -> np.ndarray:
    """旋转矩阵球面插值。"""
    q0 = mat_to_quat_wxyz(R_start)
    q1 = mat_to_quat_wxyz(R_goal)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    dot = min(dot, 1.0)
    if dot > 0.9995:
        q = q0 + s * (q1 - q0)
        q /= np.linalg.norm(q)
        return quat_wxyz_to_mat(q)
    theta = np.arccos(dot)
    sin_theta = np.sin(theta)
    a = np.sin((1 - s) * theta) / sin_theta
    b = np.sin(s * theta) / sin_theta
    return quat_wxyz_to_mat(a * q0 + b * q1)


class TrajectoryExecutor:
    def __init__(self, env: MujocoGraspEnv, ik: ArmIK, cfg: dict):
        self.env = env
        self.ik = ik
        self.cfg = cfg
        self.dt = float(env.model.opt.timestep)
        self.movej_duration = float(cfg["motion"]["movej_duration"])
        self.cartesian_speed = float(cfg["motion"]["cartesian_speed"])

    # ------------------------------------------------------------ 关节空间

    def move_joints(self, q_goal: np.ndarray, duration: float | None = None, log=None) -> np.ndarray:
        q_start = self.env.get_arm_qpos()
        duration = float(duration or self.movej_duration)
        steps = max(int(round(duration / self.dt)), 1)
        q_goal = np.asarray(q_goal, dtype=float)
        for i in range(1, steps + 1):
            s = quintic_scale(i / steps)
            q = q_start + s * (q_goal - q_start)
            self.env.set_arm_target(q)
            self.env.step(1)
        self.env.simulate(0.3)
        if log is not None:
            log(f"    关节运动完成，终点误差 {np.abs(self.env.get_arm_qpos() - q_goal).max():.4f} rad")
        return self.env.get_arm_qpos()

    # ------------------------------------------------------------ 笛卡尔直线

    def move_cartesian(
        self,
        T_goal: np.ndarray,
        speed: float | None = None,
        max_step: float = 0.004,
        log=None,
    ) -> bool:
        """沿直线从当前 TCP 位姿运动到 T_goal，逐点逆解并下发关节目标。"""
        speed = float(speed or self.cartesian_speed)
        T_start = self.env.tcp_pose()
        dist = float(np.linalg.norm(T_goal[:3, 3] - T_start[:3, 3]))
        n_steps = max(int(np.ceil(dist / max_step)), 1)
        duration = max(dist / speed, 1e-3)
        steps_per_waypoint = max(int(round(duration / n_steps / self.dt)), 1)

        q_seed = self.env.get_arm_qpos()
        ok_all = True
        for i in range(1, n_steps + 1):
            s = i / n_steps
            T_i = np.eye(4)
            T_i[:3, 3] = T_start[:3, 3] + s * (T_goal[:3, 3] - T_start[:3, 3])
            T_i[:3, :3] = slerp(T_start[:3, :3], T_goal[:3, :3], s)
            q, ok, err = self.ik.solve(T_i, q_seed=q_seed)
            if not ok:
                ok_all = False
            q_seed = q
            self.env.set_arm_target(q)
            self.env.step(steps_per_waypoint)
        self.env.simulate(0.2)

        final_err = float(np.linalg.norm(self.env.tcp_pose()[:3, 3] - T_goal[:3, 3]))
        if log is not None:
            log(f"    直线运动 {dist * 1000:.1f} mm 完成，末端位置误差 {final_err * 1000:.1f} mm")
        return ok_all and final_err < 0.01

    # ------------------------------------------------------------ 夹爪

    def set_gripper(self, value: float, settle_steps: int | None = None) -> None:
        self.env.set_gripper_target(value)
        self.env.step(int(settle_steps or self.cfg["robot"]["gripper_settle_steps"]))

    def close_gripper(self, target: float | None = None) -> None:
        target = float(target if target is not None else self.cfg["robot"]["gripper_close"])
        self.set_gripper(target)

    def open_gripper(self) -> None:
        self.set_gripper(float(self.cfg["robot"]["gripper_open"]))
