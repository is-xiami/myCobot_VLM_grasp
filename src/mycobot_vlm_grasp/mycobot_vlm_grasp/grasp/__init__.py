"""抓取检测器：默认走 GraspNet（GPU），跑不起来时回退到几何法。"""

from .geom_grasp import GraspCandidate, GeometricGraspDetector
from .graspnet_adapter import GraspNetDetector

__all__ = ["GraspCandidate", "GeometricGraspDetector", "GraspNetDetector", "create_detector"]


def create_detector(cfg: dict):
    """按配置构造检测器；GraspNet 不可用（无 CUDA / 未编译扩展 / 缺权重）时回退。"""
    detector_cfg = cfg.get("detector", {}) or {}
    kind = str(detector_cfg.get("type", "graspnet")).lower()
    if kind == "graspnet":
        detector = GraspNetDetector(cfg)
        if detector.available:
            return detector
        if not bool(detector_cfg.get("fallback_to_geometric", True)):
            raise RuntimeError(f"GraspNet 不可用：{detector.unavailable_reason}")
        geometric = GeometricGraspDetector(cfg)
        geometric.fallback_reason = detector.unavailable_reason
        return geometric
    return GeometricGraspDetector(cfg)
