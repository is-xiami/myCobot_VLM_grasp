"""端到端流水线：自然语言指令 -> 目标选择 -> 抓取位姿 -> MuJoCo 执行。

流程与参考项目 VLM_Grasp_Interactive 对齐：
    VLM 选目标(bbox) -> 掩码 -> 6-DoF 抓取候选 -> 笛卡尔接近 -> 夹爪闭合 -> 抬升验证
差别只在两点：
    1. 仿真后端是 MuJoCo（不是 Gazebo/MoveIt），执行器是本包内的 IK + 轨迹；
    2. 抓取检测默认用 GraspNet（GPU），没有 GPU / 权重时自动回退几何检测。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from secrets import randbits

import numpy as np
import yaml

from .control.ik import ArmIK
from .control.trajectory import TrajectoryExecutor
from .env.mujoco_env import MujocoGraspEnv
from .grasp import create_detector
from .perception import bbox_to_mask, depth_valid_mask
from .pointcloud import build_cloud, compute_stats, save_ply
from .sam_segmenter import SamSegmenter
from .vlm.offline_parser import OfflineParser
from .vlm.vlm_client import VlmClient
from .visualization import resolve_dir, save_bbox, save_mask, save_pointcloud, save_rgb

PKG_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPAWN_REGION = {"x": (0.145, 0.220), "y": (-0.080, 0.080)}


def load_config(path: str | Path | None = None) -> dict:
    cfg_path = Path(path) if path else PKG_ROOT / "configs" / "pipeline.yaml"
    with open(cfg_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


@dataclass
class TrialResult:
    command: str
    target: str = ""
    success: bool = False
    failure_reason: str = ""
    object_name: str = ""
    grasp_width: float = 0.0
    lift_delta_m: float = 0.0
    placement_error_m: float = 0.0
    wall_time_s: float = 0.0
    steps: dict = field(default_factory=dict)
    seed: int | None = None
    camera: str = ""
    sampled_positions: dict = field(default_factory=dict)
    observed_positions: dict = field(default_factory=dict)


class VlmGraspPipeline:
    def __init__(self, cfg: dict | None = None):
        self.cfg = cfg or load_config()
        self.env = MujocoGraspEnv(self.cfg)
        self.ik = ArmIK(self.env, self.cfg)
        self.executor = TrajectoryExecutor(self.env, self.ik, self.cfg)
        self.detector = create_detector(self.cfg)
        self.sam = SamSegmenter(self.cfg)
        self.vlm = VlmClient(self.cfg)
        self.offline = OfflineParser(self.cfg)
        self.table_z = float(self._table_z())

        vis_cfg = self.cfg.get("images", {}) or {}
        self.images_enabled = bool(vis_cfg.get("enabled", False))
        self.image_dir = resolve_dir(vis_cfg.get("dir", "images"))

    # ------------------------------------------------------------ 场景工具

    def _table_z(self) -> float:
        table = self.env.model.geom("table_top")
        return float(self.env.data.geom_xpos[table.id, 2] + table.size[2])

    @property
    def spawn_bounds(self) -> np.ndarray:
        region = self.cfg["experiment"].get("spawn_region_m", DEFAULT_SPAWN_REGION)
        bounds = np.array([region["x"], region["y"]], dtype=float)
        if bounds.shape != (2, 2) or not np.isfinite(bounds).all() or np.any(bounds[:, 0] >= bounds[:, 1]):
            raise ValueError("spawn_region_m 的 x 和 y 均需给出递增的有限边界")
        return bounds

    def randomize_objects(self, rng: np.random.Generator) -> dict:
        """在共用的可达区域内采样物体中心，留出水平净距后再写入仿真。"""
        cfg = self.cfg["experiment"]
        clearance = float(cfg.get("spawn_clearance_m", 0.015))
        if not np.isfinite(clearance) or clearance < 0:
            raise ValueError("spawn_clearance_m 必须是有限的非负值")
        yaw_limit = np.deg2rad(cfg.get("randomize_yaw_deg", 12)) if cfg.get("randomize_yaw", True) else 0.0
        names = self.env.object_names()
        model = self.env.model
        sizes = [model.geom(f"{name}_geom").size for name in names]
        # 用水平外接圆检查净距，方块旋转后也不会重叠。
        radii = np.array([size[0] if name == "apple" else np.linalg.norm(size[:2])
                          for name, size in zip(names, sizes)])
        table = model.geom("table_top")
        table_xy = self.env.data.geom_xpos[table.id, :2]
        bounds = self.spawn_bounds
        lower = np.maximum(bounds[:, 0], table_xy - table.size[:2] + radii[:, None])
        upper = np.minimum(bounds[:, 1], table_xy + table.size[:2] - radii[:, None])
        if np.any(lower >= upper):
            raise ValueError("生成区域与桌面的交集不足以容纳物体")

        for _ in range(32):
            xy = np.empty((len(names), 2))
            for i, radius in enumerate(radii):
                # 一次抽取多个候选，保留第一个与已放物体有足够净距的位置。
                candidates = rng.uniform(lower[i], upper[i], size=(64, 2))
                distances = np.linalg.norm(candidates[:, None, :] - xy[None, :i, :], axis=-1)
                available = candidates[np.all(distances >= radius + radii[:i] + clearance, axis=1)]
                if not len(available):
                    break
                xy[i] = available[0]
            else:
                positions = {}
                for name, center, size in zip(names, xy, sizes):
                    half_height = size[0] if name == "apple" else size[2]
                    pos = [*center.tolist(), self.table_z + float(half_height)]
                    self.env.set_object_pose(name, pos, rng.uniform(-yaw_limit, yaw_limit))
                    positions[name] = pos
                return positions
        raise RuntimeError("生成区域无法容纳满足最小净距的全部物体")

    def prepare_scene(self, seed: int | None = None, log=print) -> tuple[int, dict]:
        """复位并生成布局，在拍摄首帧前等待稳定。"""
        seed = randbits(32) if seed is None else seed
        self.env.reset()
        positions = self.randomize_objects(np.random.default_rng(seed))
        self.executor.open_gripper()
        self.env.simulate(0.3)
        layout = "，".join(f"{name}=({pos[0]:.3f}, {pos[1]:.3f})" for name, pos in positions.items())
        log(f"[布局] seed={seed}，物体 XY（m）{layout}")
        return seed, positions

    def _nearest_object(self, point: np.ndarray) -> tuple[str, float]:
        names = self.env.object_names()
        dists = [float(np.linalg.norm(self.env.object_position(n) - point)) for n in names]
        idx = int(np.argmin(dists))
        return names[idx], dists[idx]

    # ------------------------------------------------------------ 主流程

    def run(self, command: str, log=print, tag: str = "", *, seed: int | None = None) -> TrialResult:
        t0 = time.time()
        seed, positions = self.prepare_scene(seed, log)
        result = TrialResult(command=command, seed=seed, camera=self.env.camera_name,
                             sampled_positions=positions)

        fallback = getattr(self.detector, "fallback_reason", "")
        log(f"[检测器] {self.detector.name}"
            + (f"（GraspNet 不可用：{fallback}）" if fallback else ""))

        # 2. 采集一帧 RGB-D
        rgb, depth = self.env.render_rgbd()
        result.observed_positions = {
            name: self.env.object_position(name).tolist() for name in self.env.object_names()
        }
        k = self.env.camera_intrinsics()
        T_wc = self.env.camera_pose()
        log(f"[感知] {result.camera} 图像 {rgb.shape[1]}x{rgb.shape[0]}，"
            f"深度范围 {np.nanmin(depth):.3f}~{np.nanmax(depth):.3f} m")

        # 3. 语义解析：优先多模态模型，失败退化为颜色规则
        selection = self.vlm.select(rgb, command)
        source = "VLM"
        if selection is None:
            selection = self.offline.select(rgb, command)
            source = "离线规则"
        if selection is None:
            result.failure_reason = "未能在画面中定位目标物体"
            result.wall_time_s = time.time() - t0
            log(f"[失败] {result.failure_reason}")
            return result

        result.target = selection.name
        log(f"[语义] ({source}) {selection.response} -> {selection.name} bbox={selection.bbox}")
        if self.images_enabled:
            # 标签用 ASCII，避免 PIL 默认字体渲染中文出现方块
            label = f"{'VLM' if source == 'VLM' else 'offline'} target"
            path = save_bbox(rgb, selection.bbox, label,
                             self.image_dir / f"{tag}01_target_bbox.png")
            log(f"[图片] {path}")

        # 4. 掩码：优先 SAM 精修轮廓，失败退回 bbox 外扩 ∩ 深度有效区
        pad = float(self.cfg["perception"]["bbox_padding_ratio"])
        valid = depth_valid_mask(
            depth,
            float(self.cfg["perception"]["depth_min"]),
            float(self.cfg["perception"]["depth_max"]),
        )
        mask = self.sam.segment(rgb, selection.bbox, valid)
        mask_source = "SAM"
        if mask is None:
            mask = bbox_to_mask(selection.bbox, depth.shape, pad) & valid
            mask_source = "bbox∩深度"
        if mask.sum() < 30:
            result.failure_reason = "目标区域内没有有效深度点"
            result.wall_time_s = time.time() - t0
            log(f"[失败] {result.failure_reason}")
            return result
        log(f"[分割] {mask_source} 掩码 {int(mask.sum())} 像素")
        if self.images_enabled:
            path = save_mask(rgb, mask, self.image_dir / f"{tag}02_{mask_source}_mask.png")
            log(f"[图片] {path}")

        # 5. 点云：反投影 -> 去桌面 -> 降采样 -> 去离群点
        cloud_cfg = self.cfg.get("pointcloud", {}) or {}
        cloud, _ = build_cloud(
            depth,
            mask,
            k,
            T_wc,
            self.table_z,
            voxel=float(cloud_cfg.get("voxel_size", 0.0)),
            table_margin=float(cloud_cfg.get("table_margin", 0.004)),
            outlier_percentile=tuple(cloud_cfg["outlier_percentile"])
            if cloud_cfg.get("outlier_percentile")
            else None,
        )
        if len(cloud) == 0:
            result.failure_reason = f"目标框 {selection.bbox} 内没有高于桌面的物体点（{source}，{mask_source}）"
            result.wall_time_s = time.time() - t0
            log(f"[失败] {result.failure_reason}")
            return result
        log(f"[点云] {compute_stats(cloud)}")
        if self.images_enabled:
            path = save_pointcloud(cloud, self.image_dir / f"{tag}03_pointcloud.png")
            log(f"[图片] {path}")
        save_dir = str(cloud_cfg.get("save_dir") or "")
        if save_dir:
            path = save_ply(cloud, Path(save_dir) / f"cloud_{int(time.time() * 1000)}.ply")
            log(f"[点云] 已保存 {path}")

        # 6. 生成抓取候选
        candidates = self.detector.detect(depth, mask, k, T_wc, self.table_z, points=cloud)
        if not candidates:
            result.failure_reason = "没有满足夹爪开口约束的抓取候选"
            result.wall_time_s = time.time() - t0
            log(f"[失败] {result.failure_reason}")
            return result

        # 逐个检查预抓取、抓取和抬升位姿，再移动机械臂。
        best, T_grasp, q_pre = None, None, None
        for cand in candidates:
            T_cand = cand.world_pose(T_wc)
            pre = T_cand.copy()
            pre[:3, 3] -= T_cand[:3, 2] * float(self.cfg["grasp"]["pregrasp_height"])
            q, pre_ok, _ = self.ik.solve_multi(pre)
            if not pre_ok:
                continue
            q_grasp, grasp_ok, _ = self.ik.solve(T_cand, q_seed=q)
            lift_target = T_cand.copy()
            lift_target[2, 3] += float(self.cfg["grasp"]["lift_height"])
            if grasp_ok and self.ik.solve(lift_target, q_seed=q_grasp)[1]:
                best, T_grasp, q_pre = cand, T_cand, q
                break
        if best is None:
            result.failure_reason = "没有候选同时满足预抓取、抓取和抬升的逆运动学"
            result.wall_time_s = time.time() - t0
            log(f"[失败] {result.failure_reason}")
            return result

        result.grasp_width = best.width
        yaw = float(np.degrees(np.arctan2(T_grasp[1, 1], T_grasp[0, 1])))
        log(f"[抓取] 候选 {len(candidates)} 个，选用得分 {best.score:.2f}，"
            f"开口 {best.width * 1000:.1f} mm，闭合轴 {yaw:+.0f}°，"
            f"TCP 目标 {np.round(T_grasp[:3, 3], 4)}")
        if self.images_enabled:
            # 抓取候选叠加在点云上：GraspNet 接入后输出结构相同，可直接复用
            path = save_pointcloud(
                cloud,
                self.image_dir / f"{tag}04_grasp_on_cloud.png",
                tcp_world=T_grasp[:3, 3],
                candidates=candidates,
                T_wc=T_wc,
            )
            log(f"[图片] {path}")

        object_name, dist = self._nearest_object(T_grasp[:3, 3])
        result.object_name = object_name
        log(f"[对象] 最近物体 {object_name}，距离 {dist * 1000:.1f} mm")
        if dist > 0.03:
            result.failure_reason = f"抓取点与最近物体相距 {dist * 1000:.0f} mm，定位偏差过大"
            result.wall_time_s = time.time() - t0
            log(f"[失败] {result.failure_reason}")
            return result

        z_before = float(self.env.object_position(object_name)[2])

        # 7. 执行：待机 -> 预抓取 -> 直线下探 -> 闭合 -> 抬升
        t_step = time.time()
        self.executor.move_joints(q_pre, log=log)
        result.steps["move_to_pregrasp_s"] = time.time() - t_step

        t_step = time.time()
        descend_ok = self.executor.move_cartesian(T_grasp, log=log)
        result.steps["descend_s"] = time.time() - t_step
        if not descend_ok:
            result.failure_reason = "下探未到达目标位姿"
            result.wall_time_s = time.time() - t0
            log(f"[失败] {result.failure_reason}")
            return result

        t_step = time.time()
        self._close_gripper_gradually(log=log)
        result.steps["close_gripper_s"] = time.time() - t_step

        t_step = time.time()
        lift_ok = self.executor.move_cartesian(lift_target, log=log)
        self.env.simulate(0.4)
        result.steps["lift_s"] = time.time() - t_step

        # 8. 抓取判定：物体随夹爪抬起
        if self.images_enabled:
            # 允许独立配置抬升记录视角。
            lift_cam = str(self.cfg.get("images", {}).get("lift_camera") or "external_cam")
            lift_rgb, _ = self.env.render_rgbd(camera=lift_cam)
            path = save_rgb(lift_rgb, self.image_dir / f"{tag}05_lifted_in_air.png")
            log(f"[图片] {path}")
        z_after = float(self.env.object_position(object_name)[2])
        result.lift_delta_m = z_after - z_before
        result.success = lift_ok and result.lift_delta_m > 0.02
        log(f"[判定] 物体抬升 {result.lift_delta_m * 1000:.1f} mm -> "
            f"{'成功' if result.success else '失败'}")
        if not lift_ok:
            result.failure_reason = "抬升未到达目标位姿"
        elif not result.success:
            result.failure_reason = "夹爪闭合后物体未被抬起（滑落或未夹住）"

        # 9. 回待机
        home = np.array(self.cfg["robot"]["home_qpos"], dtype=float)
        self.executor.move_joints(home, duration=1.5)
        result.wall_time_s = time.time() - t0
        return result

    def _close_gripper_gradually(self, steps: int = 12, log=print) -> None:
        """从张开位逐步逼近闭合位，模拟原项目逐帧增大夹爪控制量。"""
        start = float(self.cfg["robot"]["gripper_open"])
        end = float(self.cfg["robot"]["gripper_close"])
        settle = max(int(self.cfg["robot"]["gripper_settle_steps"]) // steps, 20)
        for i in range(1, steps + 1):
            value = start + (end - start) * i / steps
            self.executor.set_gripper(value, settle_steps=settle)
        log(f"    夹爪闭合到 {self.env.get_gripper_qpos():.3f} rad")

    def close(self) -> None:
        self.env.close()


def run_trials(cfg: dict, trials: int, output_path: Path, command: str, seed: int | None = None, log=print):
    """随机化场景批量试验，返回结果列表并写入 JSON。"""
    import json

    seed = randbits(32) if seed is None else seed
    pipeline = VlmGraspPipeline(cfg)
    results: list[TrialResult] = []
    try:
        for i in range(trials):
            log(f"\n===== 试验 {i + 1}/{trials} =====")
            res = pipeline.run(command, log=log, tag=f"trial_{i + 1:02d}_", seed=seed + i)
            log(f"[结果] success={res.success} {res.failure_reason} 用时 {res.wall_time_s:.1f}s")
            results.append(res)
    finally:
        pipeline.close()

    records = [res.__dict__ for res in results]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")

    ok = sum(1 for r in results if r.success)
    log(f"\n===== 汇总: {ok}/{len(results)} 成功 ({ok / max(len(results), 1) * 100:.1f}%) =====")
    for r in results:
        if not r.success:
            log(f"  失败: {r.failure_reason}")
    return results
