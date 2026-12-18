"""无 API Key 时的离线指令解析：按颜色关键字 + HSV 分割确定目标与放置区。

作用与参考项目的 SAM + VLM 组合相同——把自然语言指令落成目标掩码区域，
只是用颜色先验代替大模型，保证整条流水线在离网/无额度时依然可复现。

双角色处理：
    1. 先用「放到 / 放进 / 夹取到 …」这类连接词把指令拆成「抓取描述 | 放置描述」；
    2. 放置描述按颜色找画面里最大、且贴桌面的同色块（放置区是平面标记）；
    3. 抓取描述找同色块时排除放置区 bbox，并用深度跨度滤掉平面区域，只留立体物体。
"""

from __future__ import annotations

import re

import numpy as np

from ..perception import hsv_color_mask
from ..pointcloud import backproject
from .vlm_client import VlmResult

COLOR_CN = {"red": "红色", "green": "绿色", "blue": "蓝色"}

# 「抓取描述 + 放置描述」的角色连接词：动词(可选) + 到/进/入/在
# 覆盖：放到、放进、放入、夹取到、抓取到、移到、搬到、放在、装进、送入 …
ROLE_CONNECTOR = re.compile(
    r"(?:夹取|抓取|放置|移动|搬动|抓|夹|放|移|搬|装|送|拿|取)?(?:到|进|入|在)"
)


def component_bboxes(mask: np.ndarray, min_area: int = 40) -> list[tuple[int, int, int, int, int]]:
    """返回掩码里各连通域的外接框，元素为 (x1, y1, x2, y2, 面积)。"""
    import cv2

    m = (mask.astype(np.uint8)) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    count, _, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    boxes = []
    for i in range(1, count):
        x, y, w, h, area = stats[i]
        if area >= min_area:
            boxes.append((int(x), int(y), int(x + w), int(y + h), int(area)))
    return boxes


def _overlap_ratio(box, other) -> float:
    x1, y1 = max(box[0], other[0]), max(box[1], other[1])
    x2, y2 = min(box[2], other[2]), min(box[3], other[3])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    area = max((box[2] - box[0]) * (box[3] - box[1]), 1)
    return inter / area


class OfflineParser:
    def __init__(self, cfg: dict):
        self.cfg = cfg.get("offline_parser", {})
        self.keywords: dict[str, str] = self.cfg.get("color_keywords", {})
        self.hsv_ranges: dict[str, list] = self.cfg.get("hsv_ranges", {})
        self.place_keywords = list(self.cfg.get("place_keywords", ["区域", "区", "托盘", "盒子", "台面"]))
        self.default_place_color = str(self.cfg.get("place_color", "blue"))

    def resolve_color(self, command: str) -> str | None:
        """从指令里找颜色关键字，返回 red/green/blue。"""
        for keyword, color in sorted(self.keywords.items(), key=lambda kv: -len(kv[0])):
            if keyword in command:
                return color
        return None

    def split_roles(self, command: str) -> tuple[str, str]:
        """把指令拆成 (抓取描述, 放置描述)；没有放置连接词时后者为空串。"""
        match = ROLE_CONNECTOR.search(command)
        if match is None:
            return command, ""
        pick = command[: match.start()].strip(" ，,。.")
        place = command[match.end():].strip(" ，,。.的")
        return pick, place

    @staticmethod
    def blob_height(box, depth: np.ndarray, K: dict, T_wc: np.ndarray) -> float:
        """连通域内点云的高度跨度（米）：立体物体约等于自身高度，平面标记接近 0。"""
        mask = np.zeros(depth.shape, dtype=bool)
        mask[box[1]:box[3], box[0]:box[2]] = True
        points, _ = backproject(depth, mask, K, T_wc)
        if len(points) < 20:
            return 0.0
        return float(np.percentile(points[:, 2], 98) - np.percentile(points[:, 2], 2))

    def select(self, rgb: np.ndarray, command: str,
               exclude_bbox: tuple[int, int, int, int] | None = None,
               depth: np.ndarray | None = None, K: dict | None = None,
               T_wc: np.ndarray | None = None) -> VlmResult | None:
        """按颜色选抓取目标；exclude_bbox 排除放置区，depth 用来滤掉平面区域。"""
        color = self.resolve_color(command)
        if color is None:
            print("[离线解析] 指令中没有可识别的颜色关键字，无法定位目标")
            return None

        hsv_range = self.hsv_ranges.get(color)
        if not hsv_range:
            return None

        boxes = component_bboxes(hsv_color_mask(rgb, hsv_range))
        if exclude_bbox is not None:
            boxes = [b for b in boxes if _overlap_ratio(b, exclude_bbox) < 0.5]
        if depth is not None and K is not None and T_wc is not None:
            solid = [b for b in boxes if self.blob_height(b, depth, K, T_wc) >= 0.02]
            boxes = solid or boxes
        if not boxes:
            print(f"[离线解析] 画面中未找到{COLOR_CN.get(color, color)}目标")
            return None

        x1, y1, x2, y2 = max(boxes, key=lambda b: b[4])[:4]
        response = f"好的，我来抓取画面中的{COLOR_CN.get(color, color)}方块。"
        print(f"[离线解析] 抓取颜色={color} bbox={(x1, y1, x2, y2)}")
        return VlmResult(response=response, name=f"{color}_cube", bbox=(x1, y1, x2, y2), raw="offline")

    def select_place(self, rgb: np.ndarray, text: str,
                     depth: np.ndarray | None = None, K: dict | None = None,
                     T_wc: np.ndarray | None = None) -> VlmResult | None:
        """从放置描述里定位区域；区域是画面里最大的"贴桌面"同色块。"""
        if not text:
            return None
        color = self.resolve_color(text) or self.default_place_color
        hsv_range = self.hsv_ranges.get(color)
        if not hsv_range:
            return None
        boxes = component_bboxes(hsv_color_mask(rgb, hsv_range))
        if depth is not None and K is not None and T_wc is not None:
            flat = [b for b in boxes if self.blob_height(b, depth, K, T_wc) < 0.02]
            boxes = flat or boxes
        if not boxes:
            print(f"[离线解析] 画面中未找到{COLOR_CN.get(color, color)}放置区")
            return None
        # 区域是平铺在桌面上的标记：俯视时 y 方向被压缩，但宽度明显大于同色方块
        x1, y1, x2, y2 = max(boxes, key=lambda b: b[2] - b[0])[:4]
        keyword = next((word for word in self.place_keywords if word in text), "")
        name = f"{COLOR_CN.get(color, color)}{keyword or '区域'}"
        response = f"好的，放置区取画面里的{name}。"
        print(f"[离线解析] 放置颜色={color} bbox={(x1, y1, x2, y2)}")
        return VlmResult(response=response, name=name, bbox=(x1, y1, x2, y2), raw="offline")
