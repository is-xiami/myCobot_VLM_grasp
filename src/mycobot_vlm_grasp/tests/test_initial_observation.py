"""物体布局必须保留到 VLM 实际收到的第三视角首帧。"""

import unittest
from itertools import combinations
from unittest.mock import patch

import numpy as np

from mycobot_vlm_grasp.pipeline import VlmGraspPipeline, load_config


class InitialObservationTest(unittest.TestCase):
    def setUp(self):
        cfg = load_config()
        cfg["vlm"]["enabled"] = False
        cfg["sam"]["enabled"] = False
        cfg["images"]["enabled"] = False
        cfg["detector"]["type"] = "geometric"
        self.pipeline = VlmGraspPipeline(cfg)
        self.addCleanup(self.pipeline.close)

    def test_seed_controls_what_the_vlm_sees(self):
        frames = []

        def observe(rgb, _command):
            frames.append(rgb.copy())
            return None

        # 双角色接口下，VLM 拿到首帧的入口是 select_task
        with patch.object(self.pipeline.vlm, "select_task", side_effect=observe), \
                patch.object(self.pipeline.offline, "select", return_value=None):
            records = [
                self.pipeline.run("抓取紫色方块", seed=seed, log=lambda _: None)
                for seed in (*range(10), 0)
            ]

        for result in records:
            self.assertEqual(result.camera, "overview_cam")
            self.assertEqual(len(result.sampled_positions), 4)
            bounds = self.pipeline.spawn_bounds
            for name, sampled in result.sampled_positions.items():
                self.assertTrue(np.all(bounds[:, 0] <= sampled[:2]))
                self.assertTrue(np.all(bounds[:, 1] >= sampled[:2]))
                np.testing.assert_allclose(
                    result.observed_positions[name], sampled, atol=0.001
                )
            for (first, a), (second, b) in combinations(result.sampled_positions.items(), 2):
                r1 = 0.018 if first == "apple" else np.hypot(0.015, 0.015)
                r2 = 0.018 if second == "apple" else np.hypot(0.015, 0.015)
                gap = self.pipeline.cfg["experiment"]["spawn_clearance_m"]
                self.assertGreaterEqual(np.linalg.norm(np.subtract(a[:2], b[:2])), r1 + r2 + gap)
        self.assertEqual(len({frame.tobytes() for frame in frames[:10]}), 10)
        np.testing.assert_array_equal(frames[0], frames[-1])
        self.assertEqual(records[0].observed_positions, records[-1].observed_positions)

        # 把首帧像素反投影到世界系，确认使用的是第三视角标定。
        env = self.pipeline.env
        _, depth = env.render_rgbd()
        xyz = env.depth_to_world(depth)
        center = env.object_position("cube_purple")
        distances = np.linalg.norm(xyz - center, axis=-1)
        above_table = xyz[..., 2] > self.pipeline.table_z + 0.005
        self.assertGreater(np.count_nonzero((distances < 0.028) & above_table), 100)

    def test_unseeded_single_runs_choose_new_layouts(self):
        with (patch("mycobot_vlm_grasp.pipeline.randbits", side_effect=[7, 13]),
              patch.object(self.pipeline.offline, "select", return_value=None)):
            first, second = [
                self.pipeline.run("抓取紫色方块", log=lambda _: None) for _ in range(2)
            ]
        self.assertEqual((first.seed, second.seed), (7, 13))
        self.assertNotEqual(first.observed_positions, second.observed_positions)


if __name__ == "__main__":
    unittest.main()
