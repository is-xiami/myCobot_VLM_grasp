"""完整抓放专家示教的回归测试：抓 -> 带物回待机 -> 放入蓝色区域。"""

import unittest

import numpy as np

from mycobot_vlm_grasp.pipeline import VlmGraspPipeline, load_config
from mycobot_vlm_grasp.vlm.offline_parser import OfflineParser


class RoleSplitTest(unittest.TestCase):
    """离线解析的角色拆分：不能把"蓝色区域"的蓝色当成被抓物体。"""

    def setUp(self):
        cfg = load_config()
        self.parser = OfflineParser(cfg)

    def test_split_pick_and_place(self):
        cases = {
            "把红色的方块夹取到蓝色区域内": ("把红色的方块", "蓝色区域内"),
            "把苹果放进蓝色区域": ("把苹果", "蓝色区域"),
            "把苹果放在蓝色区域里": ("把苹果", "蓝色区域里"),
            "把紫色方块抓起来": ("把紫色方块抓起来", ""),
            "把离紫色方块最近的那个拿给我": ("把离紫色方块最近的那个拿给我", ""),
        }
        for command, expected in cases.items():
            self.assertEqual(self.parser.split_roles(command), expected, command)


class PlaceFlowTest(unittest.TestCase):
    def setUp(self):
        cfg = load_config()
        # 只用仿真内组件：不开 VLM、SAM 与图像落盘，避免依赖网络与权重
        cfg["vlm"]["enabled"] = False
        cfg["sam"]["enabled"] = False
        cfg["detector"]["type"] = "geometric"
        cfg["images"]["enabled"] = False
        cfg.setdefault("place", {})["enabled"] = True
        self.cfg = cfg
        self.pipeline = VlmGraspPipeline(cfg)
        self.addCleanup(self.pipeline.close)

    def test_zone_geometry_matches_scene(self):
        center, half = self.pipeline.scene_zone_geometry()
        np.testing.assert_allclose(center, [0.18, -0.15], atol=1e-6)
        np.testing.assert_allclose(half, [0.045, 0.045], atol=1e-6)

    def test_cube_is_placed_inside_zone(self):
        # 指令里没有放置角色：放置区回退场景 geom
        result = self.pipeline.run("把红色的方块抓起来", log=lambda *a, **k: None, seed=0)
        self.assertTrue(result.success, result.failure_reason)
        self.assertEqual(result.object_name, "cube_red")
        self.assertTrue(result.placed)
        self.assertEqual(result.place_zone, "场景 geom")
        self.assertLess(result.placement_error_m, 0.02)

    def test_dual_role_command_estimates_zone_from_vision(self):
        # 指令同时给出物体与区域：区域必须来自视觉估计，而不是场景 geom 的名字
        result = self.pipeline.run(
            "把红色的方块夹取到蓝色区域内", log=lambda *a, **k: None, seed=0
        )
        self.assertTrue(result.success, result.failure_reason)
        self.assertTrue(result.placed)
        self.assertEqual(result.place_zone, "视觉估计")
        self.assertLess(result.placement_error_m, 0.02)
        center, half = self.pipeline.zone_geometry()
        np.testing.assert_allclose(center, [0.18, -0.15], atol=0.005)
        np.testing.assert_allclose(half, [0.045, 0.045], atol=0.005)


if __name__ == "__main__":
    unittest.main()
