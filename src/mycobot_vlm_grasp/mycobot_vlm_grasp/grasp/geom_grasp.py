"""回退用的几何抓取检测（接口对齐 GraspNet 输出格式）。

默认检测器是 GraspNet-baseline（见 graspnet_adapter.py）；当机器没有 GPU、
CUDA 扩展未编译或权重缺失时，由 `grasp.create_detector()` 自动回退到本模块，
用「深度点云 + PCA 主轴」直接给出等价结构的抓取候选：

    GraspCandidate.translation      —— 抓取中心（相机系）
    GraspCandidate.rotation_matrix  —— 相机系 3x3，第 3 列(+Z)为接近方向
    GraspCandidate.width            —— 需要的夹爪开口
    GraspCandidate.score            —— 候选得分

两种检测器的下游执行代码完全一致。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np

from ..pointcloud import backproject, clip_outliers, remove_table, voxel_downsample


@dataclass
class GraspCandidate:
    translation: np.ndarray       # 相机系下的抓取中心
    rotation_matrix: np.ndarray   # 相机系下的旋转，列为 [第三轴, 闭合, 接近]
    width: float
    score: float

    def world_pose(self, T_wc: np.ndarray) -> np.ndarray:
        """换算成世界系 TCP 位姿（4x4，+Z 为接近方向）。"""
        T_ct = np.eye(4)
        T_ct[:3, :3] = self.rotation_matrix
        T_ct[:3, 3] = self.translation
        return T_wc @ T_ct


class GeometricGraspDetector:
    """基于单物体掩码 + 深度点云的顶抓候选生成器。"""

    name = "geometric"

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.fallback_reason = ""      # GraspNet 不可用而回退时由工厂填入原因
        grasp_cfg = cfg["grasp"]
        self.vertical_limit = np.deg2rad(float(grasp_cfg["vertical_angle_limit_deg"]))
        self.max_width = float(grasp_cfg["max_gripper_width"])
        self.min_width = float(grasp_cfg["min_gripper_width"])
        self.opening_clearance = float(grasp_cfg.get("opening_clearance", 0.0))

        cloud_cfg = cfg.get("pointcloud", {}) or {}
        self.voxel_size = float(cloud_cfg.get("voxel_size", 0.0))
        self.table_margin = float(cloud_cfg.get("table_margin", 0.004))
        outliers = cloud_cfg.get("outlier_percentile")
        self.outlier_percentile = tuple(outliers) if outliers else None

    # ------------------------------------------------------------ 点云工具

    @staticmethod
    def mask_to_points(depth: np.ndarray, mask: np.ndarray, K: dict, T_wc: np.ndarray):
        """返回 (世界系点云 Nx3, 掩码像素坐标 Nx2)，实现见 pointcloud 模块。"""
        return backproject(depth, mask, K, T_wc)

    # ------------------------------------------------------------ 主入口

    def detect(
        self,
        depth: np.ndarray,
        mask: np.ndarray,
        K: dict,
        T_wc: np.ndarray,
        table_z: float,
        points: np.ndarray | None = None,
    ) -> List[GraspCandidate]:
        if points is None:
            pts_world, _ = self.mask_to_points(depth, mask, K, T_wc)
            if len(pts_world) < 30:
                return []
            # 去掉桌面与背景（只保留物体本体），再按配置降采样与去离群点
            pts_world = remove_table(pts_world, table_z, self.table_margin)
            if self.voxel_size > 0:
                pts_world = voxel_downsample(pts_world, self.voxel_size)
            if self.outlier_percentile is not None:
                pts_world = clip_outliers(pts_world, *self.outlier_percentile)
        else:
            pts_world = np.asarray(points, dtype=np.float64)
        if len(pts_world) < 30:
            return []

        centroid = np.median(pts_world, axis=0)
        xy = pts_world[:, :2] - centroid[:2]

        # 角度扫描求最小投影宽度，作为夹爪闭合方向。
        # 这里不能用 PCA：正方体、球体的水平投影接近各向同性，协方差两个特征值
        # 几乎相等，主轴会随机落到对角线方向 —— 30 mm 方块被量成 43 mm，
        # 夹爪于是只夹到两条棱，抬升时打滑。
        minor_axis = np.array([1.0, 0.0])
        minor_span = np.inf
        max_span = 0.0
        for deg in range(0, 180, 5):
            theta = np.deg2rad(deg)
            axis = np.array([np.cos(theta), np.sin(theta)])
            span = self._percentile_span(xy @ axis)
            if span < minor_span:
                minor_axis, minor_span = axis, span
            max_span = max(max_span, span)
        major_axis = np.array([-minor_axis[1], minor_axis[0]])
        major_span = self._percentile_span(xy @ major_axis)

        # 单视角点云只看到物体朝相机的两个面，直接取可见点中位数会让抓取中心
        # 偏向相机一侧；改用投影范围的几何中心 + 高度范围中点。
        u_min = np.percentile(xy @ minor_axis, 2.0)
        u_max = np.percentile(xy @ minor_axis, 98.0)
        v_min = np.percentile(xy @ major_axis, 2.0)
        v_max = np.percentile(xy @ major_axis, 98.0)
        xy_center = (
            minor_axis * (u_min + u_max) / 2.0 + major_axis * (v_min + v_max) / 2.0 + centroid[:2]
        )
        # 物体坐在桌面上，底面就是桌面高度；球面等曲面物体从上方只能看到上半部分，
        # 若用可见最低点当底面，抓取高度会整体偏高（苹果实测偏高 12 mm）。
        z_low = float(table_z)
        z_high = float(np.percentile(pts_world[:, 2], 98.0))
        z_center = 0.5 * (z_low + z_high)

        candidates: List[GraspCandidate] = []
        T_wc_inv = np.linalg.inv(T_wc)

        # 开口估计：方盒取最小外接宽度；近圆形轮廓（球/圆柱）取外接圆直径，
        # 因为 2%–98% 分位跨度会削掉两侧的曲率边缘（Ø36 mm 苹果只量到 31.5 mm）。
        center_xy = xy_center[:2] - centroid[:2]
        radius = float(np.percentile(np.linalg.norm(xy - center_xy, axis=1), 99.0))
        if max_span < 1.1 * minor_span:
            # 近圆形轮廓（球/圆柱）：闭合轴对形状没有意义，但夹爪指面是斜的，
            # 斜着闭合时球体会沿指面滚出去（实测闭合轴 35° 时抬升即掉落，
            # 90° 时稳定），所以只在与世界轴对齐的两个方向生成候选。
            directions = (
                (np.array([1.0, 0.0]), 2.0 * radius),
                (np.array([0.0, 1.0]), 2.0 * radius),
            )
        else:
            directions = ((minor_axis, minor_span), (major_axis, major_span))

        for yaw_axis, raw_width in directions:
            width = float(raw_width) + self.opening_clearance
            if not (self.min_width <= width <= self.max_width):
                continue
            for offset in (0.0, -0.004, 0.004):
                grasp_center = np.array([xy_center[0], xy_center[1], z_center + offset])
                T_wt = self._build_tcp_pose(grasp_center, yaw_axis)
                approach = T_wt[:3, :3][:, 2]
                vertical_err = abs(
                    float(np.arccos(np.clip(-approach @ np.array([0.0, 0.0, 1.0]), -1.0, 1.0)))
                )
                if vertical_err > self.vertical_limit:
                    continue

                T_ct = T_wc_inv @ T_wt
                score = self._score(width, z_high - z_low, float(np.linalg.norm(approach)))
                candidates.append(
                    GraspCandidate(
                        translation=T_ct[:3, 3].copy(),
                        rotation_matrix=T_ct[:3, :3].copy(),
                        width=width,
                        score=score,
                    )
                )

        candidates.sort(key=lambda c: c.score, reverse=True)
        return candidates

    # ------------------------------------------------------------ 内部工具

    @staticmethod
    def _percentile_span(values: np.ndarray, low: float = 2.0, high: float = 98.0) -> float:
        if len(values) == 0:
            return 0.0
        lo, hi = np.percentile(values, [low, high])
        return float(hi - lo)

    @staticmethod
    def _build_tcp_pose(center_world: np.ndarray, closing_axis_xy: np.ndarray) -> np.ndarray:
        """构造 TCP 位姿：+Z 竖直向下接近，+Y 沿夹爪闭合方向。"""
        z_axis = np.array([0.0, 0.0, -1.0])
        y_axis = np.array([closing_axis_xy[0], closing_axis_xy[1], 0.0])
        y_norm = np.linalg.norm(y_axis)
        if y_norm < 1e-8:
            y_axis = np.array([1.0, 0.0, 0.0])
        else:
            y_axis = y_axis / y_norm
        x_axis = np.cross(y_axis, z_axis)
        x_axis /= np.linalg.norm(x_axis)
        T = np.eye(4)
        T[:3, :3] = np.column_stack([x_axis, y_axis, z_axis])
        T[:3, 3] = center_world
        return T

    def _score(self, width: float, z_span: float, _norm: float) -> float:
        """开口越接近方块宽度、物体越矮（越适合顶抓），分数越高。"""
        ideal = 0.03
        width_score = 1.0 - min(abs(width - ideal) / max(self.max_width, 1e-6), 1.0)
        height_score = 1.0 - min(abs(z_span - ideal) / 0.05, 1.0)
        return float(0.6 * width_score + 0.4 * height_score)
