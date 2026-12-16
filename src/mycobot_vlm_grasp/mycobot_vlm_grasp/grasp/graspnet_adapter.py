"""GraspNet-baseline 检测器：调用官方网络在 GPU 上预测 6-DoF 抓取。

与参考项目 VLM_Grasp_Interactive 一致，推理直接复用 third_party/graspnet-baseline
的 `GraspNet` / `pred_decode`，不重写网络、不重写算子。运行时要求：
    1. NVIDIA GPU + 与 torch 匹配的 CUDA；
    2. pointnet2 / knn 两个 CUDA 扩展已编译（见 README 的安装步骤）；
    3. checkpoints/checkpoint-rs.tar 已就位。

三者任一不满足时 `available` 为 False，由 `grasp.create_detector` 自动回退到
GeometricGraspDetector（本机现有的传统方法），主流程不受影响。

坐标约定
    GraspNet（与 collision_detector 里的 targets @ R 一致）：
        R 的第 1 列 = 接近方向，第 2 列 = 夹爪开合方向，第 3 列 = 指高方向
    本项目 GraspCandidate：
        R 的第 3 列 = 接近方向(+Z)，第 2 列 = 开合方向(+Y)，第 1 列 = 第三轴
    因此 R_local = R_graspnet @ A，A 见 _GN_TO_LOCAL。
    另外 GraspNet 的 translation 落在物体可见表面，沿接近方向前进 depth 才是
    两指之间的抓取中心，这里按 t + depth * approach 作为 TCP。
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List

import numpy as np

from .geom_grasp import GraspCandidate

PKG_ROOT = Path(__file__).resolve().parents[2]        # src/mycobot_vlm_grasp
WORKSPACE_ROOT = PKG_ROOT.parents[1]                  # vlm_grasp_ws

# 列重排：本项目的 [X, Y, Z] = GraspNet 的 [-Z, Y, X]
_GN_TO_LOCAL = np.array(
    [[0.0, 0.0, 1.0],
     [0.0, 1.0, 0.0],
     [-1.0, 0.0, 0.0]],
    dtype=np.float64,
)


def _resolve_path(value: str) -> Path:
    """相对路径依次按 工作空间根 / 包根 解析。"""
    path = Path(value)
    if path.is_absolute():
        return path
    for base in (WORKSPACE_ROOT, PKG_ROOT):
        cand = base / path
        if cand.exists():
            return cand
    return WORKSPACE_ROOT / path


class GraspNetDetector:
    name = "graspnet"

    def __init__(self, cfg: dict):
        gn = cfg.get("graspnet", {}) or {}
        self.cfg = cfg
        self.root = _resolve_path(gn.get("root", "third_party/graspnet-baseline"))
        self.checkpoint = _resolve_path(gn.get("checkpoint", "third_party/graspnet-baseline/checkpoints/checkpoint-rs.tar"))
        self.num_point = int(gn.get("num_point", 20000))
        self.num_view = int(gn.get("num_view", 300))
        self.min_score = float(gn.get("min_score", 0.1))
        self.nms_translation = float(gn.get("nms_translation_m", 0.03))
        self.nms_rotation = np.deg2rad(float(gn.get("nms_rotation_deg", 30.0)))
        self.target_margin = float(gn.get("target_margin_m", 0.02))
        self.max_candidates = int(gn.get("max_candidates", 20))

        grasp_cfg = cfg["grasp"]
        self.max_width = float(grasp_cfg["max_gripper_width"])
        self.min_width = float(grasp_cfg["min_gripper_width"])
        self.vertical_limit = np.deg2rad(float(grasp_cfg["vertical_angle_limit_deg"]))

        cloud_cfg = cfg.get("perception", {}) or {}
        self.depth_min = float(cloud_cfg.get("depth_min", 0.1))
        self.depth_max = float(cloud_cfg.get("depth_max", 2.0))

        self._rng = np.random.default_rng(int(gn.get("seed", 0)))
        self._net = None
        self._torch = None
        self._pred_decode = None
        self._device = None
        self.unavailable_reason = ""
        self.fallback_reason = ""
        self._load()

    # ------------------------------------------------------------ 加载

    def _load(self) -> None:
        """尝试把网络搬上 GPU；失败只记录原因，不抛异常。"""
        try:
            import torch
        except ImportError as exc:  # pragma: no cover - 依赖缺失
            self.unavailable_reason = f"未安装 torch（{exc}）"
            return
        if not torch.cuda.is_available():
            self.unavailable_reason = "torch 检测不到 CUDA 设备"
            return
        if not self.root.is_dir():
            self.unavailable_reason = f"缺少官方仓库 {self.root}"
            return
        if not self.checkpoint.is_file():
            self.unavailable_reason = f"缺少权重 {self.checkpoint}"
            return

        try:
            for sub in ("models", "utils", "pointnet2", "dataset", "knn"):
                path = str(self.root / sub)
                if path not in sys.path:
                    sys.path.append(path)
            from graspnet import GraspNet, pred_decode
        except Exception as exc:  # noqa: BLE001 - 可能是 _ext 未编译
            self.unavailable_reason = (
                f"导入 GraspNet 失败（{type(exc).__name__}: {exc}），"
                "需在 GPU 机器上编译 pointnet2 / knn 扩展"
            )
            return

        device = torch.device("cuda:0")
        net = GraspNet(
            input_feature_dim=0,
            num_view=self.num_view,
            num_angle=12,
            num_depth=4,
            cylinder_radius=0.05,
            hmin=-0.02,
            hmax_list=[0.01, 0.02, 0.03, 0.04],
            is_training=False,
        )
        net.to(device)
        checkpoint = torch.load(str(self.checkpoint), map_location=device, weights_only=False)
        net.load_state_dict(checkpoint["model_state_dict"])
        net.eval()

        self._torch = torch
        self._pred_decode = pred_decode
        self._net = net
        self._device = device

    @property
    def available(self) -> bool:
        return self._net is not None

    # ------------------------------------------------------------ 主入口

    def detect(
        self,
        depth: np.ndarray,
        mask: np.ndarray,
        K: dict,
        T_wc: np.ndarray,
        table_z: float,
        points: np.ndarray | None = None,
        rgb: np.ndarray | None = None,
    ) -> List[GraspCandidate]:
        """对整幅 RGB-D 场景推理，再筛出落在目标物体上的抓取。

        与几何检测不同，GraspNet 看的是整个场景（桌面 + 所有物体），
        mask 只用来定位目标物体，`points` 是目标物体点云（世界系）。
        """
        if not self.available:
            raise RuntimeError(f"GraspNet 不可用：{self.unavailable_reason}")

        torch = self._torch
        scene = self._scene_points(depth, K)
        if len(scene) < 100:
            return []
        sampled = self._sample(scene)

        end_points = {
            "point_clouds": torch.from_numpy(sampled[None].astype(np.float32)).to(self._device),
        }
        with torch.no_grad():
            end_points = self._net(end_points)
            preds = self._pred_decode(end_points)
        grasp_array = preds[0].detach().cpu().numpy()   # (M, 17)
        if len(grasp_array) == 0:
            return []

        score = grasp_array[:, 0]
        width = grasp_array[:, 1]
        grasp_depth = grasp_array[:, 3]
        rotation = grasp_array[:, 4:13].reshape(-1, 3, 3)
        translation = grasp_array[:, 13:16]

        # translation 在物体表面，沿接近方向前进 depth 才到两指之间的 TCP
        tcp = translation + grasp_depth[:, None] * rotation[:, :, 0]

        keep = score >= self.min_score
        keep &= (width >= self.min_width) & (width <= self.max_width)
        keep &= self._is_vertical(rotation, T_wc)
        if points is not None and len(points) > 0:
            keep &= self._near_target(translation, points, T_wc)

        if not keep.any():
            return []
        idx = np.nonzero(keep)[0]
        idx = idx[self._nms(score[idx], translation[idx], rotation[idx])]

        candidates: List[GraspCandidate] = []
        for i in idx[np.argsort(-score[idx])][: self.max_candidates]:
            candidates.append(
                GraspCandidate(
                    translation=tcp[i].astype(np.float64),
                    rotation_matrix=rotation[i] @ _GN_TO_LOCAL,
                    width=float(width[i]),
                    score=float(score[i]),
                )
            )
        return candidates

    # ------------------------------------------------------------ 内部工具

    def _scene_points(self, depth: np.ndarray, K: dict) -> np.ndarray:
        """整幅深度图反投影到相机系，去掉无效深度与过近/过远的点。"""
        height, width = depth.shape
        us, vs = np.meshgrid(np.arange(width), np.arange(height))
        z = depth.astype(np.float64)
        valid = np.isfinite(z) & (z > self.depth_min) & (z < self.depth_max)
        z = z[valid]
        x = (us[valid] - K["cx"]) * z / K["fx"]
        y = (vs[valid] - K["cy"]) * z / K["fy"]
        return np.stack([x, y, z], axis=-1)

    def _sample(self, scene: np.ndarray) -> np.ndarray:
        """按官方 demo 的方式采样固定点数（不足时有放回重采样）。"""
        if len(scene) >= self.num_point:
            idx = self._rng.choice(len(scene), self.num_point, replace=False)
        else:
            idx = np.concatenate([
                np.arange(len(scene)),
                self._rng.choice(len(scene), self.num_point - len(scene), replace=True),
            ])
        return scene[idx]

    def _is_vertical(self, rotation: np.ndarray, T_wc: np.ndarray) -> np.ndarray:
        """只保留接近方向朝下（世界系 -Z）的候选，限制夹角。"""
        approach_world = rotation[:, :, 0] @ T_wc[:3, :3].T      # (M,3)
        cos = np.clip(-approach_world @ np.array([0.0, 0.0, 1.0]), -1.0, 1.0)
        return np.arccos(cos) <= self.vertical_limit

    def _near_target(self, translation: np.ndarray, points: np.ndarray, T_wc: np.ndarray) -> np.ndarray:
        """抓取接触点必须贴着目标物体（`points` 为世界系目标点云）。"""
        obj = (points - T_wc[:3, 3]) @ T_wc[:3, :3]              # 世界 -> 相机
        keep = np.zeros(len(translation), dtype=bool)
        for start in range(0, len(translation), 512):
            block = translation[start:start + 512]
            dist = np.linalg.norm(block[:, None, :] - obj[None, :, :], axis=-1)
            keep[start:start + 512] = dist.min(axis=1) <= self.target_margin
        return keep

    def _nms(
        self, score: np.ndarray, translation: np.ndarray, rotation: np.ndarray
    ) -> np.ndarray:
        """与 graspnetAPI 相同的 NMS：位置接近且姿态接近时只留高分。"""
        order = np.argsort(-score)
        keep: List[int] = []
        for i in order:
            duplicated = False
            for j in keep:
                if np.linalg.norm(translation[i] - translation[j]) >= self.nms_translation:
                    continue
                trace = np.trace(rotation[i].T @ rotation[j])
                angle = np.arccos(np.clip((trace - 1.0) / 2.0, -1.0, 1.0))
                if angle < self.nms_rotation:
                    duplicated = True
                    break
            if not duplicated:
                keep.append(int(i))
        return np.asarray(keep, dtype=np.int64)
