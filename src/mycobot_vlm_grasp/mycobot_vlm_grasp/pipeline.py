"""端到端流水线：自然语言指令 -> 目标选择 -> 抓取位姿 -> MuJoCo 执行。

流程与参考项目 VLM_Grasp_Interactive 对齐：
    VLM 选目标(bbox) -> 掩码 -> 6-DoF 抓取候选 -> 笛卡尔接近 -> 夹爪闭合 -> 抬升验证
差别只在两点：
    1. 仿真后端是 MuJoCo（不是 Gazebo/MoveIt），执行器是本包内的 IK + 轨迹；
    2. 抓取检测默认用 GraspNet（GPU），没有 GPU / 权重时自动回退几何检测。
"""

from __future__ import annotations

import math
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
from .perception import bbox_to_mask, depth_valid_mask, hsv_color_mask
from .pointcloud import backproject, build_cloud, compute_stats, save_ply
from .sam_segmenter import SamSegmenter
from .vlm.offline_parser import OfflineParser
from .vlm.vlm_client import VlmClient
from .visualization import resolve_dir, save_bboxes, save_mask, save_pointcloud, save_rgb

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
    placed: bool = False
    placement_error_m: float = 0.0
    place_zone: str = ""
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

        place_cfg = dict(self.cfg.get("place", {}) or {})
        self.place_cfg = place_cfg
        self.default_place = bool(place_cfg.get("enabled", False))
        self.zone_geom_name = str(place_cfg.get("zone_geom", "blue_zone"))
        # 本次运行的生效放置区（视觉估计），None 表示用场景 geom
        self.active_zone: tuple[np.ndarray, np.ndarray] | None = None
        self.zone_source = "场景 geom"
        self.motion_phase = ""
        self.motion_goal = None

    def _trace_stage(self, phase, goal=None):
        self.motion_phase = phase
        self.motion_goal = goal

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

    # ------------------------------------------------------------ 放置区与放置轨迹

    def scene_zone_geometry(self) -> tuple[np.ndarray, np.ndarray]:
        """场景里 blue_zone geom 的世界系中心 xy 与半边长（固定基准）。"""
        try:
            geom = self.env.model.geom(self.zone_geom_name)
        except KeyError as exc:
            raise RuntimeError(
                f"场景里没有放置区 geom {self.zone_geom_name}，请先运行 tools/build_mjcf.py"
            ) from exc
        center = np.array(self.env.data.geom_xpos[geom.id, :2], dtype=float)
        half = np.array(self.env.model.geom_size[geom.id][:2], dtype=float)
        return center, half

    def zone_geometry(self) -> tuple[np.ndarray, np.ndarray]:
        """当前生效的放置区：优先用视觉估计结果，没有则回退场景 geom。"""
        if self.active_zone is not None:
            return self.active_zone
        return self.scene_zone_geometry()

    def _object_half_size(self, name: str) -> np.ndarray:
        return np.array(self.env.model.geom(f"{name}_geom").size, dtype=float)

    def _zone_from_selection(self, rgb, depth, selection, k, T_wc, log=print):
        """把放置区框落成世界系矩形：掩码反投影后取贴桌面点的分位范围。

        注意：这里不能像抓取物那样"去桌面"——区域本身就在桌面上。
        """
        valid = depth_valid_mask(
            depth,
            float(self.cfg["perception"]["depth_min"]),
            float(self.cfg["perception"]["depth_max"]),
        )
        # 区域是有颜色的平面标记：能从名字解析出颜色时，用颜色掩码把框收紧；
        # 否则退回 SAM / bbox。这里不加 padding，避免把框外的桌面算进区域尺寸。
        mask = None
        color = self.offline.resolve_color(selection.name or "")
        hsv_range = self.offline.hsv_ranges.get(color) if color else None
        if hsv_range:
            mask = hsv_color_mask(rgb, hsv_range) & bbox_to_mask(selection.bbox, depth.shape, 0.0) & valid
            if mask.sum() < 40:
                mask = None
        if mask is None:
            mask = self.sam.segment(rgb, selection.bbox, valid)
        if mask is None:
            mask = bbox_to_mask(selection.bbox, depth.shape, 0.0) & valid
        cloud, _ = backproject(depth, mask, k, T_wc)
        if len(cloud) < 40:
            log(f"[放置区] 框 {selection.bbox} 内只有 {len(cloud)} 个有效点，视觉估计不可用")
            return None
        max_height = float(self.place_cfg.get("zone_max_height_m", 0.012))
        on_plane = cloud[np.abs(cloud[:, 2] - self.table_z) < max_height]
        if len(on_plane) < 40:
            log("[放置区] 框内没有贴着桌面的点（可能框到了立体物体），视觉估计不可用")
            return None
        lo = np.percentile(on_plane[:, :2], 2, axis=0)
        hi = np.percentile(on_plane[:, :2], 98, axis=0)
        center, half = (lo + hi) / 2, np.maximum((hi - lo) / 2, 1e-4)
        min_half = float(self.place_cfg.get("zone_min_half_m", 0.02))
        max_half = float(self.place_cfg.get("zone_max_half_m", 0.15))
        if np.any(half < min_half) or np.any(half > max_half):
            log(f"[放置区] 视觉估计尺寸异常 {np.round(half * 2000, 1)} mm，改用场景基准")
            return None
        log(f"[放置区] 视觉估计 中心=({center[0]:.3f}, {center[1]:.3f})，"
            f"尺寸 {half[0] * 2000:.1f}×{half[1] * 2000:.1f} mm，来自 bbox={selection.bbox}")
        return center, half

    def _select_targets(self, rgb, depth, k, T_wc, command, want_place, log=print):
        """一次解析出抓取物与（可选）放置区：VLM 双角色优先，离线规则兜底。"""
        task = self.vlm.select_task(rgb, command)
        if task is not None and task.pick is not None:
            return task.pick, (task.place if want_place else None), "VLM"

        pick_cmd, place_cmd = self.offline.split_roles(command)
        place_sel = self.offline.select_place(
            rgb, place_cmd, depth=depth, K=k, T_wc=T_wc
        ) if (want_place and place_cmd) else None
        pick = self.offline.select(
            rgb, pick_cmd, exclude_bbox=place_sel.bbox if place_sel is not None else None,
            depth=depth, K=k, T_wc=T_wc,
        )
        if pick is not None:
            return pick, place_sel, "离线规则"
        return None, None, ""

    def _estimate_object_center(self, cloud, name: str) -> np.ndarray:
        """放置用的物体中心估计：只用抓取前的点云与几何先验（桌面 + 半高）。

        默认不读仿真真值；`place.use_ground_truth_offset: true` 时才用真值做对照。
        """
        if bool(self.place_cfg.get("use_ground_truth_offset", False)):
            return self.env.object_position(name).copy()
        size = self._object_half_size(name)
        half_height = float(size[0] if name == "apple" else size[2])
        if cloud is None or len(cloud) < 20:
            return self.env.tcp_pose()[:3, 3].copy()
        lo = np.percentile(cloud[:, :2], 2, axis=0)
        hi = np.percentile(cloud[:, :2], 98, axis=0)
        return np.array([*(lo + hi) / 2, self.table_z + half_height])

    def _object_in_zone(self, name: str) -> tuple[bool, float]:
        """物体的水平投影是否完整落在放置区内，同时返回中心偏差（米）。"""
        zone_xy, zone_half = self.zone_geometry()
        pose = self.env.body_pose(name)
        size = self._object_half_size(name)
        extent = np.full(2, float(size[0])) if name == "apple" else np.abs(pose[:2, :3]) @ size
        inside = bool(np.all(np.abs(pose[:2, 3] - zone_xy) + extent <= zone_half + 1e-6))
        return inside, float(np.linalg.norm(pose[:2, 3] - zone_xy))

    def _place_pose_candidates(self, T_grasp: np.ndarray, name: str, object_center: np.ndarray):
        """以抓取姿态为基准绕世界 z 旋转若干角度，生成放置位姿候选。"""
        zone_xy, _ = self.zone_geometry()
        size = self._object_half_size(name)
        half_height = float(size[0] if name == "apple" else size[2])
        support_z = self.table_z + half_height + float(self.place_cfg.get("support_clearance", 0.002))
        # 持物偏移：物体中心相对抓取 TCP 的位姿，用抓取前点云估计（不读仿真真值）
        local_offset = T_grasp[:3, :3].T @ (np.asarray(object_center, dtype=float) - T_grasp[:3, 3])
        poses = []
        for deg in self.place_cfg.get("yaw_candidates_deg", [0, 90, -90, 180]):
            c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
            rotation = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
            T = np.eye(4)
            T[:3, :3] = rotation @ T_grasp[:3, :3]
            T[:3, 3] = np.array([*zone_xy, support_z]) - T[:3, :3] @ local_offset
            T[2, 3] = max(T[2, 3], self.table_z + 0.008)
            poses.append((deg, T))
        return poses

    def _place_object(self, T_grasp: np.ndarray, name: str, object_center: np.ndarray,
                      log=print, tag: str = ""):
        """专家放置：稳定持物 -> (可选)回待机 -> 预放置 -> 直线下降 -> 松爪 -> 撤离 -> 待机。

        返回 (是否成功放置, 物体中心与区中心偏差, 各段耗时)。
        """
        cfg = self.place_cfg
        steps: dict[str, float] = {}
        zone_xy, _ = self.zone_geometry()
        size = self._object_half_size(name)
        half_height = float(size[0] if name == "apple" else size[2])
        home = np.array(self.cfg["robot"]["home_qpos"], dtype=float)

        self.env.simulate(float(cfg.get("settle_s", 0.4)))
        candidates = self._place_pose_candidates(T_grasp, name, object_center)
        offset = np.asarray(object_center, dtype=float) - T_grasp[:3, 3]
        log(f"[放置] 持物偏移估计 ({offset[0] * 1000:+.1f}, {offset[1] * 1000:+.1f}, "
            f"{offset[2] * 1000:+.1f}) mm")

        # 1) 带物回待机位：验证"抓取 -> 初始位置 -> 放置"这条路线
        if bool(cfg.get("via_home", True)):
            self._trace_stage("VIA_HOME")
            t0 = time.time()
            self.executor.move_joints(home, duration=float(cfg.get("via_home_duration", 2.0)), log=log)
            steps["place_via_home_s"] = time.time() - t0
            height = float(self.env.object_position(name)[2])
            if height < self.table_z + 0.02:
                log("[放置] 带物回待机途中物体掉落")
                return False, float("nan"), steps
            log(f"[放置] 已带物回到待机位，物体高度 {height * 1000:.0f} mm")

        # 2) 选一个预放置位与放置位都可达的朝向
        chosen = None
        for deg, T_place in candidates:
            T_pre = T_place.copy()
            T_pre[2, 3] += float(cfg.get("approach_height", 0.06))
            q, ok, _ = self.ik.solve_multi(T_pre)
            if ok and self.ik.solve(T_place, q_seed=q)[1]:
                chosen = (deg, T_place, T_pre, q)
                break
        if chosen is None:
            log("[放置] 所有放置朝向都无逆解")
            return False, float("nan"), steps
        deg, T_place, T_pre, q_pre = chosen
        log(f"[放置] 朝向 {deg:+d}°，预放置 TCP {np.round(T_pre[:3, 3], 4)}，"
            f"放置 TCP {np.round(T_place[:3, 3], 4)}")

        # 3) 预放置
        self._trace_stage("TRANSFER", T_pre)
        t0 = time.time()
        self.executor.move_joints(q_pre, log=log)
        steps["place_transfer_s"] = time.time() - t0

        # 4) 直线下降
        self._trace_stage("LOWER", T_place)
        t0 = time.time()
        lower_ok = self.executor.move_cartesian(
            T_place, speed=float(cfg.get("lower_speed", 0.02)), log=log
        )
        steps["place_lower_s"] = time.time() - t0
        if not lower_ok:
            log("[放置] 下降未到位，放弃松爪")
            return False, float("nan"), steps

        # 5) 松爪并等待物体落稳
        self._trace_stage("RELEASE", T_place)
        t0 = time.time()
        self._open_gripper_gradually(log=log)
        self.env.simulate(float(cfg.get("settle_s", 0.6)))
        steps["place_release_s"] = time.time() - t0
        inside, error = self._object_in_zone(name)
        z = float(self.env.object_position(name)[2])
        on_table = abs(z - (self.table_z + half_height)) < 0.006
        released = self.env.get_gripper_qpos() > 0.0
        log(f"[放置] 物体中心偏离区中心 {error * 1000:.1f} mm，高度 {z * 1000:.1f} mm，"
            f"夹爪{'已张开' if released else '仍闭合'} -> {'入区' if inside else '未完全入区'}")

        # 6) 撤离并回待机
        self._trace_stage("RETREAT", T_pre)
        t0 = time.time()
        self.executor.move_cartesian(
            T_pre, speed=float(cfg.get("lower_speed", 0.02)) * 1.5, log=log
        )
        self._trace_stage("HOME")
        self.executor.move_joints(home, duration=float(cfg.get("via_home_duration", 2.0)), log=log)
        self.env.simulate(0.4)
        steps["place_retreat_s"] = time.time() - t0

        if self.images_enabled:
            # 撤离之后再拍：画面里只剩物体、蓝区和其他干扰物，便于人工核对落点
            place_cam = str(self.cfg.get("images", {}).get("place_camera") or "external_cam")
            place_rgb, _ = self.env.render_rgbd(camera=place_cam)
            path = save_rgb(place_rgb, self.image_dir / f"{tag}06_placed_in_zone.png")
            log(f"[图片] {path}")

        inside_final, error_final = self._object_in_zone(name)
        log(f"[放置] 撤离后{'仍在区内' if inside_final else '已离开区'}，"
            f"偏差 {error_final * 1000:.1f} mm")
        return bool(inside and inside_final and on_table and released), error_final, steps

    # ------------------------------------------------------------ 主流程

    def run(self, command: str, log=print, tag: str = "", *, seed: int | None = None,
            place: bool | None = None) -> TrialResult:
        t0 = time.time()
        self._trace_stage("")
        self.active_zone = None
        self.zone_source = "场景 geom"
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

        # 3. 语义解析：一次请求拿「抓取物 + 放置区」两个角色，VLM 优先、离线规则兜底
        #    place=None 时按指令自动判断：句子里有区域描述就顺带做完整抓放
        auto_place = place is None and not self.default_place
        ask_place = self._place_enabled(place) or auto_place
        selection, zone_selection, source = self._select_targets(
            rgb, depth, k, T_wc, command, ask_place, log
        )
        want_place = self._place_enabled(place) or (auto_place and zone_selection is not None)
        if selection is None:
            result.failure_reason = "未能在画面中定位目标物体"
            result.wall_time_s = time.time() - t0
            log(f"[失败] {result.failure_reason}")
            return result

        result.target = selection.name
        log(f"[语义] ({source}) {selection.response} -> {selection.name} bbox={selection.bbox}")
        if zone_selection is not None:
            log(f"[语义] 放置区 {zone_selection.name} bbox={zone_selection.bbox}")
        if self.images_enabled:
            # 标签用 ASCII，避免 PIL 默认字体渲染中文出现方块；
            # 有放置区时同框画出两个角色：绿色=目标物体，橙色=放置区域（蓝色框会和蓝区混在一起）
            prefix = "VLM" if source == "VLM" else "offline"
            items = [(selection.bbox, f"{prefix} target", (0, 255, 0))]
            if zone_selection is not None:
                items.append((zone_selection.bbox, f"{prefix} place", (255, 140, 0)))
            path = save_bboxes(rgb, items, self.image_dir / f"{tag}01_target_bbox.png")
            log(f"[图片] {path}")

        # 3b. 放置区：优先用视觉框估计世界系矩形，失败回退场景里的 blue_zone
        if want_place:
            if zone_selection is not None and str(self.place_cfg.get("zone_source", "vision")) != "scene":
                zone = self._zone_from_selection(rgb, depth, zone_selection, k, T_wc, log)
                if zone is not None:
                    self.active_zone, self.zone_source = zone, "视觉估计"
            if self.active_zone is None:
                self.active_zone = self.scene_zone_geometry()
                self.zone_source = "场景 geom"
            center, half = self.active_zone
            log(f"[放置区] 生效来源={self.zone_source} 中心=({center[0]:.3f}, {center[1]:.3f}) "
                f"半边长={half[0] * 1000:.1f}×{half[1] * 1000:.1f} mm")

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

        # 放置用的物体中心估计：只用抓取前点云与几何先验
        object_center_est = self._estimate_object_center(cloud, object_name) if want_place else None

        z_before = float(self.env.object_position(object_name)[2])

        # 7. 执行：待机 -> 预抓取 -> 直线下探 -> 闭合 -> 抬升
        pregrasp = T_grasp.copy()
        pregrasp[:3, 3] -= T_grasp[:3, 2] * float(self.cfg["grasp"]["pregrasp_height"])
        self._trace_stage("PREGRASP", pregrasp)
        t_step = time.time()
        self.executor.move_joints(q_pre, log=log)
        result.steps["move_to_pregrasp_s"] = time.time() - t_step

        self._trace_stage("APPROACH", T_grasp)
        t_step = time.time()
        descend_ok = self.executor.move_cartesian(T_grasp, log=log)
        result.steps["descend_s"] = time.time() - t_step
        if not descend_ok:
            result.failure_reason = "下探未到达目标位姿"
            result.wall_time_s = time.time() - t0
            log(f"[失败] {result.failure_reason}")
            return result

        self._trace_stage("CLOSE", T_grasp)
        t_step = time.time()
        self._close_gripper_gradually(log=log)
        result.steps["close_gripper_s"] = time.time() - t_step

        self._trace_stage("LIFT", lift_target)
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

        # 8b. 完整抓放：抬升成功后再搬运到蓝色放置区
        if result.success and want_place:
            result.place_zone = self.zone_source
            t_step = time.time()
            placed, error, stage_times = self._place_object(
                T_grasp, object_name, object_center_est, log=log, tag=tag
            )
            result.steps.update(stage_times)
            result.placed = placed
            result.placement_error_m = error
            if not placed:
                result.failure_reason = "放置后物体没有稳定落在目标区域内"
            result.success = result.success and placed

        # 9. 回待机
        self._trace_stage("HOME")
        home = np.array(self.cfg["robot"]["home_qpos"], dtype=float)
        self.executor.move_joints(home, duration=1.5)
        result.wall_time_s = time.time() - t0
        return result

    def _place_enabled(self, place: bool | None) -> bool:
        if place is not None:
            return bool(place)
        return self.default_place

    def _open_gripper_gradually(self, steps: int = 12, log=print) -> None:
        """从闭合位逐步张开，避免瞬间释放把物体弹开。"""
        start = float(self.env.get_gripper_qpos())
        end = float(self.cfg["robot"]["gripper_open"])
        settle = max(int(self.cfg["robot"]["gripper_settle_steps"]) // steps, 20)
        for i in range(1, steps + 1):
            value = start + (end - start) * i / steps
            self.executor.set_gripper(value, settle_steps=settle)
        log(f"    夹爪张开到 {self.env.get_gripper_qpos():.3f} rad")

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


def run_trials(cfg: dict, trials: int, output_path: Path, command: str, seed: int | None = None,
               log=print, place: bool | None = None):
    """随机化场景批量试验，返回结果列表并写入 JSON。"""
    import json

    seed = randbits(32) if seed is None else seed
    pipeline = VlmGraspPipeline(cfg)
    results: list[TrialResult] = []
    try:
        for i in range(trials):
            log(f"\n===== 试验 {i + 1}/{trials} =====")
            res = pipeline.run(command, log=log, tag=f"trial_{i + 1:02d}_", seed=seed + i, place=place)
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
