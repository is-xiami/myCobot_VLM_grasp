"""命令行入口。

示例:
    # 单次：让 VLM/离线解析选红色方块并完成抓取
    python -m mycobot_vlm_grasp.main --command "把红色的方块抓起来"

    # 批量随机化试验
    python -m mycobot_vlm_grasp.main --command "抓取绿色方块" --trials 10
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from .pipeline import VlmGraspPipeline, load_config, run_trials

PKG_ROOT = Path(__file__).resolve().parents[1]


def load_env_file() -> None:
    """读取可选的 .env（KEY=VALUE），用于放 API Key，避免写进仓库或命令行历史。

    查找顺序：当前目录 -> 包根 -> 工作空间根。已存在的环境变量优先。
    """
    candidates = [
        Path.cwd() / ".env",
        PKG_ROOT / ".env",
        PKG_ROOT.parents[1] / ".env",
    ]
    for path in candidates:
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("'\""))
        print(f"[配置] 已加载 {path}")
        break


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="myCobot 280 M5 VLM 指令抓取（MuJoCo）")
    parser.add_argument("--command", default="把红色的方块抓起来", help="自然语言指令")
    parser.add_argument("--trials", type=int, default=1, help="随机化试验次数")
    parser.add_argument("--seed", type=int, default=0, help="随机种子")
    parser.add_argument("--config", default=None, help="配置文件路径")
    parser.add_argument("--output", default=None, help="批量试验结果 JSON 路径")
    parser.add_argument("--save-frames", default=None, help="保存首帧图像/深度的目录")
    parser.add_argument("--viewer", action="store_true", help="弹出 MuJoCo 实时可视化窗口")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    load_env_file()
    args = parse_args(argv)
    cfg = load_config(args.config)

    if args.save_frames:
        _save_first_frame(cfg, Path(args.save_frames), args.command)
        return 0

    if args.trials > 1:
        out = args.output or cfg["experiment"]["output_path"]
        run_trials(cfg, args.trials, Path(out), args.command, seed=args.seed)
        return 0

    pipeline = VlmGraspPipeline(cfg)
    try:
        if args.viewer:
            import mujoco.viewer

            try:
                ctx = mujoco.viewer.launch_passive(pipeline.env.model, pipeline.env.data)
            except Exception as exc:
                print(f"[错误] 无法打开可视化窗口（需要图形显示，WSL2 请确认 WSLg 已启用、DISPLAY 正常）: {exc}")
                return 1
            with ctx as viewer:
                # 自由相机：以桌面工作区为注视点，可任意拖动旋转/缩放
                viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                viewer.cam.lookat[:] = [0.15, 0.0, 0.80]
                viewer.cam.distance = 0.85
                viewer.cam.azimuth = 135.0
                viewer.cam.elevation = -25.0
                pipeline.env.attach_viewer(viewer, realtime=True)
                print("[窗口] 已打开 MuJoCo 可视化（自由相机，实时播放），关闭窗口可提前退出")
                result = pipeline.run(args.command)
        else:
            result = pipeline.run(args.command)
    finally:
        pipeline.close()

    print("\n===== 单次结果 =====")
    print(f"指令      : {result.command}")
    print(f"目标      : {result.target} / {result.object_name}")
    print(f"抓取开口  : {result.grasp_width * 1000:.1f} mm")
    print(f"抬升高度  : {result.lift_delta_m * 1000:.1f} mm")
    print(f"结果      : {'成功' if result.success else '失败 ' + result.failure_reason}")
    print(f"墙钟时间  : {result.wall_time_s:.1f} s")
    return 0 if result.success else 1


def _save_first_frame(cfg: dict, out_dir: Path, command: str) -> None:
    """把首帧 RGB/深度和掩码落盘，便于离线检查感知链路。"""
    import cv2
    import numpy as np

    from .perception import bbox_to_mask, depth_valid_mask

    out_dir.mkdir(parents=True, exist_ok=True)
    pipeline = VlmGraspPipeline(cfg)
    try:
        rgb, depth = pipeline.env.render_rgbd()
        sel = pipeline.vlm.select(rgb, command) or pipeline.offline.select(rgb, command)
        cv2.imwrite(str(out_dir / "rgb.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        depth_mm = np.clip(depth * 1000.0, 0, 65535).astype(np.uint16)
        cv2.imwrite(str(out_dir / "depth_mm.png"), depth_mm)
        if sel is not None:
            mask = bbox_to_mask(sel.bbox, depth.shape, cfg["perception"]["bbox_padding_ratio"])
            mask &= depth_valid_mask(
                depth, cfg["perception"]["depth_min"], cfg["perception"]["depth_max"]
            )
            cv2.imwrite(str(out_dir / "mask.png"), (mask * 255).astype(np.uint8))
            halo = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR).copy()
            x1, y1, x2, y2 = sel.bbox
            cv2.rectangle(halo, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.imwrite(str(out_dir / "bbox.png"), halo)
            print(f"目标: {sel.name} bbox={sel.bbox} -> {out_dir}")
        else:
            print(f"未定位到目标，仅保存原始帧 -> {out_dir}")
    finally:
        pipeline.close()


if __name__ == "__main__":
    sys.exit(main())
