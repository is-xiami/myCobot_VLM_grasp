"""过程可视化：把流水线各阶段的关键中间结果落成图片，便于逐段检查与写报告。

保存的内容对应参考项目的调试习惯：
    1. VLM/SAM 定位框与掩码      —— 检查目标选得对不对
    2. 点云俯视图                —— 检查反投影与去桌面是否干净
    3. 抓取候选叠加在点云上      —— 检查抓取位姿合理性
       （几何检测与将来的 GraspNet 输出结构一致，这里直接复用）
    4. 抬升瞬间整帧              —— 确认物体真的被夹住带离桌面
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

PKG_ROOT = Path(__file__).resolve().parents[1]


def resolve_dir(path: str | Path) -> Path:
    """相对路径按包根解析，绝对路径直接使用，并确保目录存在。"""
    p = Path(path)
    if not p.is_absolute():
        p = PKG_ROOT / p
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_rgb(rgb: np.ndarray, path: str | Path) -> Path:
    """直接保存一帧 RGB。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(rgb, dtype=np.uint8)).save(path)
    return path


def save_bboxes(rgb: np.ndarray, items, path: str | Path) -> Path:
    """在 RGB 上画多个框：items = [(bbox, label, color), ...]。

    生成"目标物体 + 放置区域"双角色语义时，用不同颜色区分两类框。
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.fromarray(np.asarray(rgb, dtype=np.uint8)).convert("RGB")
    draw = ImageDraw.Draw(image)
    for bbox, label, color in items:
        x1, y1, x2, y2 = [int(v) for v in bbox]
        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
        text = f"{label} [{x1},{y1},{x2},{y2}]"
        tw, th = draw.textbbox((0, 0), text)[2:]
        ty = max(0, y1 - th - 4)
        draw.rectangle([x1, ty, x1 + tw + 4, ty + th + 2], fill=(0, 0, 0))
        draw.text((x1 + 2, ty + 1), text, fill=color)
    image.save(path)
    return path


def save_mask(rgb: np.ndarray, mask: np.ndarray, path: str | Path) -> Path:
    """分割结果可视化：掩码区域填黑，其余保留原图。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    image = np.asarray(rgb, dtype=np.uint8).copy()
    image[mask] = 0

    # 1 像素白色描边，避免黑色区域与深色背景糊在一起
    eroded = mask.copy()
    eroded[1:, :] &= mask[:-1, :]
    eroded[:-1, :] &= mask[1:, :]
    eroded[:, 1:] &= mask[:, :-1]
    eroded[:, :-1] &= mask[:, 1:]
    image[mask & ~eroded] = 255

    pil_image = Image.fromarray(image).convert("RGB")
    draw = ImageDraw.Draw(pil_image)
    draw.text((4, 4), f"mask {int(mask.sum())} px", fill=(255, 255, 0))
    pil_image.save(path)
    return path


def save_pointcloud(
    points: np.ndarray,
    path: str | Path,
    tcp_world: np.ndarray | None = None,
    candidates: list | None = None,
    T_wc: np.ndarray | None = None,
) -> Path:
    """点云 3D 视图，可叠加抓取候选（接近方向 + TCP）。

    candidates 里每个元素需有 world_pose(T_wc) 方法与 score/width 属性，
    几何检测与 GraspNet 适配器的输出都满足这个约定，将来直接复用。
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(7, 6), dpi=110)
    ax = fig.add_subplot(111, projection="3d")
    pts = np.asarray(points, dtype=np.float64)
    z = pts[:, 2] if len(pts) else np.zeros(1)
    ax.scatter(pts[:, 0], pts[:, 1], z, c=z, cmap="viridis", s=4, alpha=0.85)

    if candidates and T_wc is not None:
        colors = ["#ff2d55", "#ff9500", "#34c759", "#00c7be", "#af52de", "#5856d6"]
        for idx, cand in enumerate(candidates[:6]):
            T = cand.world_pose(T_wc)
            origin = T[:3, 3]
            approach = T[:3, 2]          # 候选的 +Z 为接近方向
            tip = origin + approach * 0.015
            color = colors[idx % len(colors)]
            ax.plot([origin[0], tip[0]], [origin[1], tip[1]], [origin[2], tip[2]],
                    color=color, linewidth=2.0)
            ax.scatter([origin[0]], [origin[1]], [origin[2]], color=color, s=30,
                       marker="o" if idx else "*")

    if tcp_world is not None:
        ax.scatter([tcp_world[0]], [tcp_world[1]], [tcp_world[2]],
                   color="red", s=90, marker="x", linewidths=2, label="TCP")

    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.set_title(f"point cloud: {len(pts)} pts" + (" + grasp candidates" if candidates else ""))

    # 三轴取同样的半跨度，保持真实比例（否则窄范围会被拉伸成薄片）
    if len(pts):
        center = np.median(pts, axis=0)
        half = float(np.ptp(pts, axis=0).max()) * 0.62 + 0.004
        ax.set_xlim(center[0] - half, center[0] + half)
        ax.set_ylim(center[1] - half, center[1] + half)
        ax.set_zlim(center[2] - half, center[2] + half)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=28, azim=-125)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path
