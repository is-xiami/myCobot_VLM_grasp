"""SAM 精细分割：把 VLM 给的 bbox 精修成贴合物体轮廓的掩码。

原项目用 ultralytics 的 SAM 做这一步，这里保持同一后端，但权重换成轻量的
MobileSAM（约 40 MB），以便在没有 GPU 的机器上也能跑。ultralytics 未安装或
模型加载失败时自动返回 None，上层会退回 bbox 掩码。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

PKG_ROOT = Path(__file__).resolve().parents[1]


class SamSegmenter:
    def __init__(self, cfg: dict):
        sam_cfg = cfg.get("sam", {}) or {}
        self.enabled = bool(sam_cfg.get("enabled", False))
        self.model_name = str(sam_cfg.get("model", "mobile_sam.pt"))
        self.device = str(sam_cfg.get("device", "cpu"))
        self.min_area_ratio = float(sam_cfg.get("min_area_ratio", 0.002))
        self._model = None
        self._failed = False

    def _resolve_model(self) -> str:
        """相对路径优先按包根解析，避免受当前工作目录影响。"""
        path = Path(self.model_name)
        if path.is_absolute():
            return str(path)
        candidate = PKG_ROOT / path
        return str(candidate) if candidate.is_file() else self.model_name

    @property
    def available(self) -> bool:
        if not self.enabled or self._failed:
            return False
        try:
            import ultralytics  # noqa: F401
        except ImportError:
            return False
        return True

    def _load(self):
        if self._model is None:
            from ultralytics import SAM

            self._model = SAM(self._resolve_model())
        return self._model

    def segment(self, rgb: np.ndarray, bbox, depth_valid: np.ndarray | None = None):
        """用 bbox 作为提示做分割，返回 (H,W) 布尔掩码；不可用时返回 None。"""
        if not self.available:
            return None
        try:
            model = self._load()
            # ultralytics 约定输入为 BGR，这里从 RGB 翻转一次
            image = np.ascontiguousarray(rgb[:, :, ::-1])
            results = model(
                image,
                bboxes=[list(map(float, bbox))],
                device=self.device,
                verbose=False,
            )
        except Exception as exc:  # 权重下载失败、显存不足等
            print(f"[分割] SAM 调用失败，改用 bbox 掩码：{exc}")
            self._failed = True
            return None

        if not results or results[0].masks is None or results[0].masks.data is None:
            return None

        mask = results[0].masks.data[0].cpu().numpy() > 0.5
        if mask.shape != rgb.shape[:2]:
            return None
        if mask.sum() / mask.size < self.min_area_ratio:
            return None
        if depth_valid is not None:
            mask = mask & depth_valid
        return mask if mask.any() else None
