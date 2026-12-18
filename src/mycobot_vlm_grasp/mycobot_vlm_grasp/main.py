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

PKG_ROOT = Path(__file__).resolve().parents[1]

try:
    if __package__ in (None, ""):
        # 直接 `python main.py`（IDE 的运行按钮）时没有父包，相对导入会失败。
        # 这里把包的上一级加进 sys.path，改用绝对导入，两种启动方式都能跑。
        sys.path.insert(0, str(PKG_ROOT))
        from mycobot_vlm_grasp.pipeline import VlmGraspPipeline, load_config, run_trials
    else:
        from .pipeline import VlmGraspPipeline, load_config, run_trials
except ModuleNotFoundError as exc:
    # 最常见的坑：IDE 运行按钮用的是系统 python，而依赖装在 conda 环境里
    print(f"[错误] 当前解释器 {sys.executable} 缺少依赖 {exc.name!r}。", file=sys.stderr)
    print("       请把 IDE 的解释器切到装了依赖的环境（conda activate vlm_grasp 后的 python，", file=sys.stderr)
    print("       可用 `which python` 查看），或在当前解释器执行：", file=sys.stderr)
    print("       pip install -r requirements.txt", file=sys.stderr)
    raise SystemExit(1)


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
    parser.add_argument("--command", default="把苹果抓起来", help="自然语言指令")
    parser.add_argument("--trials", type=int, default=1, help="随机化试验次数")
    parser.add_argument("--seed", type=int, default=0, help="随机种子")
    parser.add_argument("--config", default=None, help="配置文件路径")
    parser.add_argument("--output", default=None, help="批量试验结果 JSON 路径")
    parser.add_argument("--save-frames", default=None, help="保存首帧图像/深度的目录")
    parser.add_argument(
        "--viewer", dest="viewer", action="store_true", default=True,
        help="弹出 MuJoCo 实时可视化窗口（默认开启）",
    )
    parser.add_argument(
        "--no-viewer", dest="viewer", action="store_false",
        help="不弹窗口（无显示器 / 批量试验 / 后台运行）",
    )
    return parser.parse_args(argv)


def _open_viewer(pipeline):
    """打开 MuJoCo 窗口；打不开就返回 None，让流程继续跑（不影响抓取与出图）。"""
    import mujoco.viewer

    try:
        return mujoco.viewer.launch_passive(pipeline.env.model, pipeline.env.data)
    except Exception as exc:  # 无 WSLg / 没有 DISPLAY / 缺 GL 库
        print(f"[窗口] 打开失败，改为无窗口继续（WSL2 需启用 WSLg；可用 --no-viewer 关掉）: {exc}")
        return None


def _configure_camera(viewer) -> None:
    """自由相机：以桌面工作区为注视点，可拖动旋转/缩放。"""
    import mujoco

    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    viewer.cam.lookat[:] = [0.15, 0.0, 0.80]
    viewer.cam.distance = 0.85
    viewer.cam.azimuth = 135.0
    viewer.cam.elevation = -25.0


def main(argv=None) -> int:
    load_env_file()
    args = parse_args(argv)
    cfg = load_config(args.config)

    if args.save_frames:
        _save_first_frame(cfg, Path(args.save_frames), args.command)
        return 0

    if args.trials > 1:
        out = args.output or cfg["experiment"]["output_path"]
        if args.viewer:
            print("[窗口] 批量试验不弹窗口（想看过程请用单次运行）")
        run_trials(cfg, args.trials, Path(out), args.command, seed=args.seed)
        return 0

    # 窗口默认开：没有图形显示（WSL2 没启 WSLg、纯 SSH）时自动降级为离屏渲染
    use_viewer = bool(args.viewer)
    if use_viewer and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        print("[窗口] 未检测到 DISPLAY/WAYLAND_DISPLAY，改为无窗口运行")
        use_viewer = False
    if use_viewer and os.environ.get("MUJOCO_GL") in ("", "egl"):
        # 窗口必须走 GLFW 后端（EGL 只能离屏）；用户显式设成 osmesa 等则不覆盖
        os.environ["MUJOCO_GL"] = "glfw"

    try:
        pipeline = VlmGraspPipeline(cfg)
    except Exception as exc:
        if not use_viewer:
            raise
        # 有 DISPLAY 但 GLFW 起不来（缺 GL 库、远程桌面等）：退回 EGL 离屏，保证抓取照常跑
        print(f"[窗口] GLFW 初始化失败（{exc}），回退 EGL 离屏渲染，本次不弹窗口")
        os.environ["MUJOCO_GL"] = "egl"
        use_viewer = False
        pipeline = VlmGraspPipeline(cfg)

    viewer_ctx = None
    try:
        if use_viewer:
            viewer_ctx = _open_viewer(pipeline)
        if viewer_ctx is None:
            result = pipeline.run(args.command)
        else:
            with viewer_ctx as viewer:
                _configure_camera(viewer)
                pipeline.env.attach_viewer(viewer, realtime=True)
                print("[窗口] 已打开 MuJoCo 可视化（自由相机，实时播放），关闭窗口可提前退出")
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
