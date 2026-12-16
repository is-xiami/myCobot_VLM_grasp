"""无 API Key 时的离线指令解析：按颜色关键字 + HSV 分割确定目标。

作用与参考项目的 SAM + VLM 组合相同——把自然语言指令落成一个目标掩码区域，
只是用颜色先验代替大模型，保证整条流水线在离网/无额度时依然可复现。
"""

from __future__ import annotations

import numpy as np

from ..perception import hsv_color_mask, largest_component_bbox
from .vlm_client import VlmResult

COLOR_CN = {"red": "红色", "green": "绿色", "blue": "蓝色"}


class OfflineParser:
    def __init__(self, cfg: dict):
        self.cfg = cfg.get("offline_parser", {})
        self.keywords: dict[str, str] = self.cfg.get("color_keywords", {})
        self.hsv_ranges: dict[str, list] = self.cfg.get("hsv_ranges", {})

    def resolve_color(self, command: str) -> str | None:
        """从指令里找颜色关键字，返回 red/green/blue。"""
        for keyword, color in sorted(self.keywords.items(), key=lambda kv: -len(kv[0])):
            if keyword in command:
                return color
        return None

    def select(self, rgb: np.ndarray, command: str) -> VlmResult | None:
        color = self.resolve_color(command)
        if color is None:
            print("[离线解析] 指令中没有可识别的颜色关键字，无法定位目标")
            return None

        hsv_range = self.hsv_ranges.get(color)
        if not hsv_range:
            return None

        mask = hsv_color_mask(rgb, hsv_range)
        bbox = largest_component_bbox(mask)
        if bbox is None:
            print(f"[离线解析] 画面中未找到{COLOR_CN.get(color, color)}目标")
            return None

        response = f"好的，我来抓取画面中的{COLOR_CN.get(color, color)}方块。"
        print(f"[离线解析] 颜色={color} bbox={bbox}")
        return VlmResult(response=response, name=f"{color}_cube", bbox=bbox, raw="offline")
