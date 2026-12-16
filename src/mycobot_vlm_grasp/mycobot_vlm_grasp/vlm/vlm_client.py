"""多模态大模型（OpenAI 兼容接口）语义解析：自然语言指令 -> 目标物体 bbox。

与原项目 VLM_Grasp_Interactive/vlm_process.py 的做法一致：
把当前视角图像和中文指令一起发给 Qwen-VL 一类的多模态模型，
要求模型先给出自然语言回应，再给出一行严格 JSON: {"name": ..., "bbox": [x1,y1,x2,y2]}。
"""

from __future__ import annotations

import base64
import json
import os
import re
import textwrap
from dataclasses import dataclass

import cv2
import numpy as np

SYSTEM_PROMPT = textwrap.dedent(
    """\
    你是一个精密机械臂视觉控制系统，具备先进的多模态感知能力。请严格按照以下步骤执行任务：

    【图像分析阶段】
    1. 分析输入图像，识别画面中所有可见的方块类物体，记录每个物体的类别名称与边界框
       （左上角点、右下角点，像素坐标）。

    【指令解析阶段】
    2. 根据用户的自然语言指令，从识别到的物体中筛选出最匹配的目标物体。
       如果指令中提到了颜色，颜色必须完全匹配。

    【响应生成阶段】
    3. 输出格式必须严格如下：
    - 先输出一句自然语言回应（说明为什么选择该物体，可以简短俏皮，但只能提到被选中的物体）；
    - 紧接其后换行，输出一个标准 JSON 对象，不要输出 ```json 之类的标记：
    {"name": "物体名称", "bbox": [左上角x, 左上角y, 右下角x, 右下角y]}

    【注意事项】
    - bbox 坐标必须是整数，且落在图像范围内；
    - JSON 之后不要再有任何文字。
    """
)


@dataclass
class VlmResult:
    response: str
    name: str
    bbox: tuple[int, int, int, int]
    raw: str = ""


class VlmClient:
    def __init__(self, cfg: dict):
        self.cfg = cfg["vlm"]
        self.enabled = bool(self.cfg.get("enabled", True))
        self.api_key = os.environ.get(self.cfg.get("api_key_env", ""), "").strip()
        self._client = None

    @property
    def available(self) -> bool:
        return self.enabled and bool(self.api_key)

    def _ensure_client(self):
        if self._client is None:
            from openai import OpenAI

            self._client = OpenAI(
                api_key=self.api_key,
                base_url=self.cfg["base_url"],
                timeout=float(self.cfg.get("timeout_s", 30.0)),
            )
        return self._client

    @staticmethod
    def _encode_image(rgb: np.ndarray) -> str:
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", bgr)
        if not ok:
            raise RuntimeError("图像编码失败")
        return base64.b64encode(buf).decode("utf-8")

    def select(self, rgb: np.ndarray, command: str) -> VlmResult | None:
        """调用多模态模型选择目标；不可用或失败时返回 None，由上层退化到离线解析。"""
        if not self.available:
            return None

        client = self._ensure_client()
        image_b64 = self._encode_image(rgb)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"},
                    },
                    {"type": "text", "text": command},
                ],
            },
        ]
        try:
            completion = client.chat.completions.create(
                model=self.cfg["model"],
                messages=messages,
                temperature=float(self.cfg.get("temperature", 0.1)),
            )
            content = completion.choices[0].message.content
        except Exception as exc:  # 网络/额度问题都退化成离线模式
            print(f"[VLM] 请求失败，退化为离线解析: {exc}")
            return None

        return self._parse(content, rgb.shape[1], rgb.shape[0])

    @staticmethod
    def _normalize_bbox(bbox, width: int, height: int) -> tuple[int, int, int, int]:
        """把 bbox 统一换成图像像素坐标。

        Qwen-VL 系列的 grounding 输出通常使用 0~1000 的归一化坐标，
        也有的模型直接给像素或 0~1 比例，这里按数值范围自适应判断。
        """
        x1, y1, x2, y2 = [float(v) for v in bbox]
        peak = max(abs(x1), abs(y1), abs(x2), abs(y2))
        if peak <= 1.0:                      # 0~1 比例
            x1, x2 = x1 * width, x2 * width
            y1, y2 = y1 * height, y2 * height
        elif peak <= 1000.0 and (x2 > width or y2 > height):   # 0~1000 归一化
            x1, x2 = x1 / 1000.0 * width, x2 / 1000.0 * width
            y1, y2 = y1 / 1000.0 * height, y2 / 1000.0 * height
        x1, x2 = sorted((x1, x2))
        y1, y2 = sorted((y1, y2))
        return (
            int(np.clip(round(x1), 0, width - 1)),
            int(np.clip(round(y1), 0, height - 1)),
            int(np.clip(round(x2), 0, width - 1)),
            int(np.clip(round(y2), 0, height - 1)),
        )

    @classmethod
    def _parse(cls, content: str, width: int, height: int) -> VlmResult | None:
        print(f"[VLM] 原始响应: {content}")
        match = re.search(r"(\{.*\})", content, re.DOTALL)
        if not match:
            return None
        try:
            payload = json.loads(match.group(1))
        except json.JSONDecodeError:
            return None

        bbox = payload.get("bbox")
        if not bbox or len(bbox) != 4:
            return None
        coords = cls._normalize_bbox(bbox, width, height)
        return VlmResult(
            response=content[: match.start()].strip(),
            name=str(payload.get("name", "object")),
            bbox=coords,
            raw=content,
        )
