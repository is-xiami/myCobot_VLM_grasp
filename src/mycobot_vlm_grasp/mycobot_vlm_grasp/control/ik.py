"""6 轴机械臂的数值逆运动学（阻尼最小二乘）。

只对 6 个臂关节求解，夹爪关节与 mimic 约束不参与。求解过程中会临时改写
data.qpos，结束后恢复原状，避免影响正在运行的仿真状态。
"""

from __future__ import annotations

import numpy as np

import mujoco

from ..env.mujoco_env import ARM_JOINTS, MujocoGraspEnv


def _rotation_error(R_current: np.ndarray, R_target: np.ndarray) -> np.ndarray:
    """两个旋转矩阵之间的误差轴角向量（世界坐标系）。"""
    R_err = R_target @ R_current.T
    cos_theta = np.clip((np.trace(R_err) - 1.0) / 2.0, -1.0, 1.0)
    theta = np.arccos(cos_theta)
    if theta < 1e-8:
        return np.zeros(3)
    axis = np.array(
        [
            R_err[2, 1] - R_err[1, 2],
            R_err[0, 2] - R_err[2, 0],
            R_err[1, 0] - R_err[0, 1],
        ]
    )
    return axis / (2.0 * np.sin(theta)) * theta


class ArmIK:
    def __init__(self, env: MujocoGraspEnv, cfg: dict):
        self.env = env
        self.model = env.model
        self.data = env.data
        self.max_iter = int(cfg["motion"]["ik_max_iter"])
        self.tol_pos = float(cfg["motion"]["ik_tol_pos"])
        self.tol_rot = float(cfg["motion"]["ik_tol_rot"])
        self.damping = 0.08
        self.max_step = 0.20  # rad/step
        self.cfg_home = list(cfg["robot"]["home_qpos"])

        self.lower = self.model.jnt_range[self._arm_joint_ids, 0]
        self.upper = self.model.jnt_range[self._arm_joint_ids, 1]

    @property
    def _arm_joint_ids(self) -> np.ndarray:
        return np.array([self.model.joint(name).id for name in ARM_JOINTS])

    def solve(
        self,
        T_target: np.ndarray,
        q_seed: np.ndarray | None = None,
        max_iter: int | None = None,
    ) -> tuple[np.ndarray, bool, float]:
        """求解 TCP 位姿 T_target（世界系 4x4）。

        返回 (q, 是否收敛, 位置误差)。
        """
        model, data = self.model, self.data
        max_iter = max_iter or self.max_iter
        q = (q_seed if q_seed is not None else self.env.get_arm_qpos()).astype(float).copy()
        q = np.clip(q, self.lower, self.upper)

        qpos_backup = data.qpos.copy()
        qvel_backup = data.qvel.copy()

        jacp = np.zeros((3, model.nv))
        jacr = np.zeros((3, model.nv))
        target_pos = T_target[:3, 3]
        target_rot = T_target[:3, :3]

        ok = False
        err_norm = float("inf")
        try:
            for _ in range(max_iter):
                data.qpos[self.env.arm_qpos_adr] = q
                mujoco.mj_forward(model, data)

                site_pos = data.site_xpos[self.env.tcp_site_id]
                site_rot = data.site_xmat[self.env.tcp_site_id].reshape(3, 3)

                err_pos = target_pos - site_pos
                err_rot = _rotation_error(site_rot, target_rot)
                err_norm = float(np.linalg.norm(err_pos))
                if err_norm < self.tol_pos and np.linalg.norm(err_rot) < self.tol_rot:
                    ok = True
                    break

                jacp[:] = 0.0
                jacr[:] = 0.0
                mujoco.mj_jacSite(model, data, jacp, jacr, self.env.tcp_site_id)
                J = np.vstack([jacp[:, self.env.arm_dof_adr], jacr[:, self.env.arm_dof_adr]])
                err = np.concatenate([err_pos, err_rot])

                A = J @ J.T + (self.damping**2) * np.eye(6)
                dq = J.T @ np.linalg.solve(A, err)
                step = np.linalg.norm(dq)
                if step > self.max_step:
                    dq *= self.max_step / step
                q = np.clip(q + dq, self.lower, self.upper)
        finally:
            data.qpos[:] = qpos_backup
            data.qvel[:] = qvel_backup
            mujoco.mj_forward(model, data)

        return q, ok, err_norm

    def solve_multi(
        self,
        T_target: np.ndarray,
        q_seed: np.ndarray | None = None,
        attempts: int = 8,
    ) -> tuple[np.ndarray, bool, float]:
        """多初值求解：阻尼最小二乘容易落到局部极小，用多个种子重试取最优。"""
        rng = np.random.default_rng(0)
        seeds = [q_seed, self.env.get_arm_qpos()]
        home = np.array(self.cfg_home, dtype=float)
        seeds.append(home)
        for _ in range(max(attempts - len(seeds), 0)):
            seeds.append(home + rng.uniform(-0.6, 0.6, size=len(home)))

        best_q, best_ok, best_err = None, False, float("inf")
        for seed in seeds:
            if seed is None:
                continue
            q, ok, err = self.solve(T_target, q_seed=np.asarray(seed, dtype=float))
            if ok:
                return q, True, err
            if err < best_err:
                best_q, best_ok, best_err = q, ok, err
        return best_q if best_q is not None else self.env.get_arm_qpos(), best_ok, best_err
