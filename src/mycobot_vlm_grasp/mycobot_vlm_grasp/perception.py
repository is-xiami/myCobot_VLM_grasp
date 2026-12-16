"""轻量图像处理：由 VLM 框 / 颜色关键字生成目标掩码。"""

from __future__ import annotations

import numpy as np


def clamp_bbox(bbox, width: int, height: int, padding_ratio: float = 0.0) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = [float(v) for v in bbox]
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1

    pad_x = (x2 - x1) * padding_ratio
    pad_y = (y2 - y1) * padding_ratio
    x1 = int(max(0, np.floor(x1 - pad_x)))
    y1 = int(max(0, np.floor(y1 - pad_y)))
    x2 = int(min(width, np.ceil(x2 + pad_x)))
    y2 = int(min(height, np.ceil(y2 + pad_y)))
    return x1, y1, x2, y2


def bbox_to_mask(bbox, shape: tuple[int, int], padding_ratio: float = 0.0) -> np.ndarray:
    height, width = shape
    x1, y1, x2, y2 = clamp_bbox(bbox, width, height, padding_ratio)
    mask = np.zeros((height, width), dtype=bool)
    mask[y1:y2, x1:x2] = True
    return mask


def depth_valid_mask(depth: np.ndarray, dmin: float, dmax: float) -> np.ndarray:
    return np.isfinite(depth) & (depth > dmin) & (depth < dmax)


def hsv_color_mask(rgb: np.ndarray, hsv_range) -> np.ndarray:
    """按 HSV 阈值提取颜色掩码（输入为 RGB uint8，避免依赖 cv2 的 BGR 约定）。"""
    import cv2

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    lower = np.array(hsv_range[0], dtype=np.uint8)
    upper = np.array(hsv_range[1], dtype=np.uint8)
    return cv2.inRange(hsv, lower, upper) > 0


def largest_component_bbox(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    """取掩码中最大连通域的外接框。"""
    import cv2

    m = (mask.astype(np.uint8)) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < 40:
        return None
    x, y, w, h = cv2.boundingRect(contour)
    return int(x), int(y), int(x + w), int(y + h)
