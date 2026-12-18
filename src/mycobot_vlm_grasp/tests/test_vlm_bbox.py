"""复现 Qwen3-VL 返回值小于图像尺寸时的定位错误。"""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from mycobot_vlm_grasp.pipeline import VlmGraspPipeline, load_config
from mycobot_vlm_grasp.vlm.vlm_client import VlmClient

APPLE_RESPONSE = '找到了苹果。\n{"name": "苹果", "bbox": [473, 400, 527, 476]}'


class VlmBboxTest(unittest.TestCase):
    def test_pixel_model_keeps_pixel_coordinates(self):
        result = VlmClient._parse(APPLE_RESPONSE, 640, 480, "pixel_xyxy")
        self.assertEqual(result.bbox, (473, 400, 527, 476))

    def test_invalid_box_is_rejected(self):
        for bbox in ('[NaN, 400, 527, 476]', '[473, 400, 473, 476]', '[473, 400, 1000, 476]'):
            with self.subTest(bbox=bbox):
                content = '{"name": "苹果", "bbox": ' + bbox + '}'
                self.assertIsNone(VlmClient._parse(content, 640, 480, "normalized_1000_xyxy"))

    def test_recorded_response_grasps_apple(self):
        cfg = load_config()
        cfg["vlm"]["enabled"] = True
        cfg["sam"]["enabled"] = False
        cfg["images"]["enabled"] = False
        cfg["detector"]["type"] = "geometric"
        pipeline = VlmGraspPipeline(cfg)
        self.addCleanup(pipeline.close)

        message = SimpleNamespace(content=APPLE_RESPONSE)
        create = Mock(return_value=SimpleNamespace(choices=[SimpleNamespace(message=message)]))
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        # 录下的框对应 MJCF 参考布局，回放时固定相同场景。
        with (patch.object(pipeline.vlm, "api_key", "test"),
              patch.object(pipeline.vlm, "_client", client),
              patch.object(pipeline, "randomize_objects", return_value={})):
            result = pipeline.run("把苹果抓起来", log=lambda _: None)

        prompt = create.call_args.kwargs["messages"][0]["content"]
        self.assertIn("0～999", prompt)
        self.assertEqual(pipeline.vlm._parse(APPLE_RESPONSE, 640, 480, pipeline.vlm.bbox_format).bbox,
                         (303, 192, 337, 228))
        self.assertTrue(result.success, result.failure_reason)
        self.assertEqual(result.object_name, "apple")
