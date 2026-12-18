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
    1. 在输入图像中定位用户指定的物体，例如苹果或彩色方块。边界框应紧贴物体轮廓。

    【指令解析阶段】
    2. 根据用户的自然语言指令，从识别到的物体中筛选出最匹配的目标物体。
       如果指令中提到了颜色，颜色必须完全匹配。

    【响应生成阶段】
    3. 输出格式必须严格如下：
    - 先输出一句自然语言回应（说明为什么选择该物体，可以简短俏皮，但只能提到被选中的物体）；
    - 紧接其后换行，输出一个标准 JSON 对象，不要输出 ```json 之类的标记：
    {"name": "物体名称", "bbox": [左上角x, 左上角y, 右下角x, 右下角y]}

    【注意事项】
    - {bbox_instruction}
    - 找不到指定物体时，返回 {"name": null, "bbox": null}。
    - JSON 之后不要再有任何文字。
    """
)

BBOX_INSTRUCTIONS = {
    "normalized_1000_xyxy": "bbox 使用相对整张图像的 0～999 整数坐标，原点在左上角。",
    "pixel_xyxy": "bbox 使用输入原图的像素坐标，原点在左上角，坐标为整数。",
}

TASK_SYSTEM_PROMPT = textwrap.dedent(
    """\
    你是一个精密机械臂视觉控制系统。用户会给出一句中文指令，里面可能同时包含
    「要抓取的物体」和「要放置到的区域」两个角色。请按以下步骤执行：

    【图像分析阶段】
    1. 在输入图像中定位要被抓取的物体（苹果、彩色方块等），边界框紧贴物体轮廓；
    2. 如果指令里还指定了放置位置（例如"蓝色区域""蓝色托盘"），也定位这个区域，
       边界框紧贴区域边界；没有提到放置位置时 place 返回 null。

    【响应生成阶段】
    3. 先输出一句自然语言回应（简短说明你的选择）；
    4. 紧接其后换行，输出一个标准 JSON 对象，不要加 ```json 之类的标记：
    {"pick": {"name": "物体名称", "bbox": [x1, y1, x2, y2]},
     "place": {"name": "区域名称", "bbox": [x1, y1, x2, y2]}}
    找不到某个角色时把该角色写成 null，例如 "place": null。

    【注意事项】
    - {bbox_instruction}
    - 不要把"蓝色区域"的蓝色当成被抓物体；角色必须按语义对应。
    - JSON 之后不要再有任何文字。
    """
)


@dataclass
class TaskSelection:
    """一条指令的完整语义结果：抓取物 + 可选的放置区。"""

    response: str
    pick: "VlmResult | None"
    place: "VlmResult | None" = None
    raw: str = ""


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
        model = self.cfg.get("model", "")
        default_format = "normalized_1000_xyxy" if model.startswith("qwen3-vl") else "pixel_xyxy"
        self.bbox_format = self.cfg.get("bbox_format", default_format)
        if self.bbox_format not in BBOX_INSTRUCTIONS:
            raise ValueError(f"不支持的 vlm.bbox_format: {self.bbox_format}")
        self.system_prompt = SYSTEM_PROMPT.replace(
            "{bbox_instruction}", BBOX_INSTRUCTIONS[self.bbox_format]
        )
        self.task_prompt = TASK_SYSTEM_PROMPT.replace(
            "{bbox_instruction}", BBOX_INSTRUCTIONS[self.bbox_format]
        )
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
        content = self._chat(self.system_prompt, rgb, command)
        if content is None:
            return None
        return self._parse(content, rgb.shape[1], rgb.shape[0], self.bbox_format)

    def select_task(self, rgb: np.ndarray, command: str) -> TaskSelection | None:
        """一次请求同时拿「抓取物 + 放置区」两个角色；模型退化时按单目标处理。"""
        if not self.available:
            return None
        content = self._chat(self.task_prompt, rgb, command)
        if content is None:
            return None
        return self._parse_task(content, rgb.shape[1], rgb.shape[0], self.bbox_format)

    def _chat(self, prompt: str, rgb: np.ndarray, command: str) -> str | None:
        client = self._ensure_client()
        messages = [
            {"role": "system", "content": prompt},
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{self._encode_image(rgb)}"},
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
            return completion.choices[0].message.content
        except Exception as exc:  # 网络/额度问题都退化成离线模式
            print(f"[VLM] 请求失败，退化为离线解析: {exc}")
            return None

    @staticmethod
    def _bbox_to_pixels(bbox, width: int, height: int, bbox_format: str) -> tuple[int, int, int, int] | None:
        """按提示词中指定的坐标制解码，输出原图像素边界。"""
        if not isinstance(bbox, list) or len(bbox) != 4:
            return None
        if any(type(value) not in (int, float) for value in bbox):
            return None

        x1, y1, x2, y2 = bbox
        if bbox_format == "normalized_1000_xyxy":
            if not (0 <= x1 < x2 <= 999 and 0 <= y1 < y2 <= 999):
                return None
            x1, x2 = x1 * width / 1000, x2 * width / 1000
            y1, y2 = y1 * height / 1000, y2 * height / 1000
        elif not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            return None
        left, top, right, bottom = map(round, (x1, y1, x2, y2))
        return (left, top, right, bottom) if left < right and top < bottom else None

    @classmethod
    def _result_from_payload(cls, payload, width: int, height: int, bbox_format: str,
                             response: str, raw: str) -> "VlmResult | None":
        """把单个角色 {"name", "bbox"} 校验成 VlmResult。"""
        if not isinstance(payload, dict):
            return None
        coords = cls._bbox_to_pixels(payload.get("bbox"), width, height, bbox_format)
        name = payload.get("name")
        if coords is None or not isinstance(name, str) or not name.strip():
            return None
        print(f"[VLM] {bbox_format} -> {name} 像素框 {coords}")
        return VlmResult(response=response, name=name.strip(), bbox=coords, raw=raw)

    @classmethod
    def _parse(cls, content: str | None, width: int, height: int, bbox_format: str) -> VlmResult | None:
        if not content:
            return None
        print(f"[VLM] 原始响应: {content}")
        match = re.search(r"(\{.*\})", content, re.DOTALL)
        if not match:
            return None
        try:
            payload = json.loads(match.group(1))
        except json.JSONDecodeError:
            return None
        result = cls._result_from_payload(
            payload, width, height, bbox_format, content[: match.start()].strip(), content
        )
        if result is None:
            print(f"[VLM] 未返回有效目标框（坐标制 {bbox_format}）")
        return result

    @classmethod
    def _parse_task(cls, content: str | None, width: int, height: int,
                    bbox_format: str) -> TaskSelection | None:
        """解析双角色输出；模型退化成单目标格式时仍按 pick 处理。"""
        if not content:
            return None
        print(f"[VLM] 原始响应: {content}")
        match = re.search(r"(\{.*\})", content, re.DOTALL)
        if not match:
            return None
        try:
            payload = json.loads(match.group(1))
        except json.JSONDecodeError:
            return None
        response = content[: match.start()].strip()
        if "pick" not in payload and "place" not in payload:
            pick = cls._result_from_payload(payload, width, height, bbox_format, response, content)
            return TaskSelection(response=response, pick=pick, place=None, raw=content) if pick else None
        pick = cls._result_from_payload(payload.get("pick"), width, height, bbox_format, response, content)
        place = cls._result_from_payload(payload.get("place"), width, height, bbox_format, response, content)
        if pick is None and place is None:
            print(f"[VLM] 双角色输出里没有有效框（坐标制 {bbox_format}）")
            return None
        return TaskSelection(response=response, pick=pick, place=place, raw=content)
