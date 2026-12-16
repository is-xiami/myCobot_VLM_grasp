"""点云模块：深度图 + 掩码 -> 世界系点云，含去桌面、降采样、去离群点与保存。

与参考项目的点云步骤对应，但输入不是 GraspNet 自带的场景点云，而是我们
MuJoCo 渲染出来的 RGB-D。下游（抓取检测、GraspNet 适配器）只依赖这里的
( N,3 ) 世界系点云，不关心它怎么来的。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class CloudStats:
    """点云的基本几何统计，便于日志与调试。"""

    count: int
    centroid: np.ndarray      # 质心（世界系）
    extent: np.ndarray        # 包围盒尺寸 xyz
    z_min: float
    z_max: float

    def __str__(self) -> str:
        c = self.centroid
        e = self.extent
        return (
            f"点数={self.count} 质心=({c[0]:.3f},{c[1]:.3f},{c[2]:.3f}) "
            f"尺寸=({e[0]*1000:.1f},{e[1]*1000:.1f},{e[2]*1000:.1f})mm "
            f"z={self.z_min:.3f}~{self.z_max:.3f}"
        )


def backproject(
    depth: np.ndarray, mask: np.ndarray, K: dict, T_wc: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """把掩码内的深度像素反投影成世界系点云。

    参数
        depth: (H,W) 米制深度
        mask:  (H,W) 布尔/0-1 掩码
        K:     相机内参 dict（fx, fy, cx, cy）
        T_wc:  相机 -> 世界 的 4x4 变换

    返回
        points: (N,3) 世界系点
        pixels: (N,2) 对应的 (u,v) 像素坐标
    """
    vs, us = np.nonzero(mask)
    d = depth[vs, us].astype(np.float64)
    valid = np.isfinite(d) & (d > 0.0)
    us, vs, d = us[valid], vs[valid], d[valid]

    x = (us - K["cx"]) * d / K["fx"]
    y = (vs - K["cy"]) * d / K["fy"]
    pts_cam = np.stack([x, y, d], axis=-1)
    pts_world = pts_cam @ T_wc[:3, :3].T + T_wc[:3, 3]
    return pts_world, np.stack([us, vs], axis=-1)


def remove_table(points: np.ndarray, table_z: float, margin: float = 0.004) -> np.ndarray:
    """去掉桌面及以下（含桌面自身厚度带来的噪声）。"""
    return points[points[:, 2] > table_z + margin]


def voxel_downsample(points: np.ndarray, voxel: float) -> np.ndarray:
    """体素降采样：每个体素保留质心，点数大时显著降低计算量。"""
    if voxel <= 0 or len(points) == 0:
        return points
    keys = np.floor(points / voxel).astype(np.int64)
    _, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    sums = np.zeros((len(counts), 3))
    np.add.at(sums, inverse, points)
    return sums / counts[:, None]


def clip_outliers(points: np.ndarray, low: float = 1.0, high: float = 99.0) -> np.ndarray:
    """按到质心的距离做分位裁剪，去掉远处零散噪点。"""
    if len(points) < 10:
        return points
    centroid = np.median(points, axis=0)
    dist = np.linalg.norm(points - centroid, axis=1)
    lo, hi = np.percentile(dist, [low, high])
    return points[(dist >= lo) & (dist <= hi)]


def compute_stats(points: np.ndarray) -> CloudStats:
    """计算点数、质心、包围盒尺寸与高度范围。"""
    if len(points) == 0:
        return CloudStats(0, np.zeros(3), np.zeros(3), 0.0, 0.0)
    lo = np.percentile(points, 2.0, axis=0)
    hi = np.percentile(points, 98.0, axis=0)
    return CloudStats(
        count=int(len(points)),
        centroid=np.median(points, axis=0),
        extent=hi - lo,
        z_min=float(lo[2]),
        z_max=float(hi[2]),
    )


def build_cloud(
    depth: np.ndarray,
    mask: np.ndarray,
    K: dict,
    T_wc: np.ndarray,
    table_z: float,
    voxel: float = 0.0,
    table_margin: float = 0.004,
    outlier_percentile: tuple[float, float] | None = (1.0, 99.0),
) -> tuple[np.ndarray, np.ndarray]:
    """完整点云管线：反投影 -> 去桌面 -> 降采样 -> 去离群点。

    返回 (世界系点云, 与原始像素的对应关系会因降采样失效，故只返回点云本身
    和未降采样时的像素索引)。
    """
    points, pixels = backproject(depth, mask, K, T_wc)
    if len(points) == 0:
        return points, pixels

    keep = points[:, 2] > table_z + table_margin
    points, pixels = points[keep], pixels[keep]
    if len(points) == 0:
        return points, pixels

    if voxel > 0:
        # 降采样只影响点云，像素索引保留原始未降采样的结果供需要时使用
        points = voxel_downsample(points, voxel)
    if outlier_percentile is not None:
        points = clip_outliers(points, *outlier_percentile)
    return points, pixels


def save_ply(points: np.ndarray, path: str | Path, colors: np.ndarray | None = None) -> Path:
    """保存为 ASCII PLY，可用 MeshLab / Open3D / CloudCompare 直接打开。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    has_color = colors is not None and len(colors) == len(points)
    header = ["ply", "format ascii 1.0", f"element vertex {len(points)}"]
    header += ["property float x", "property float y", "property float z"]
    if has_color:
        header += ["property uchar red", "property uchar green", "property uchar blue"]
    header.append("end_header")

    with path.open("w", encoding="utf-8") as fh:
        fh.write("\n".join(header) + "\n")
        for i, p in enumerate(points):
            if has_color:
                r, g, b = colors[i]
                fh.write(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {int(r)} {int(g)} {int(b)}\n")
            else:
                fh.write(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n")
    return path
