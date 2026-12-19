# -*- coding: utf-8 -*-
"""标准化根系整体表型与径级分布算法（供 root_phenotype 与 root_phenotype_beta 共用）。

实现以下 8 项表型（参考 RhizoVision Explorer, GiA Roots, WinRHIZO, RPT, ChronoRoot 2.0）：
1. Total Root Length (TRL) — 骨架像素间的欧氏路径总长度
2. Network Area / Projected Area — 分割掩膜总前景像素面积
3. Surface Area (SA) — 按圆柱近似，沿骨架逐像素累加 2πr·l
4. Root Volume (RV) — 按圆柱近似，沿骨架逐像素累加 πr²·l
5. Perimeter — 分割掩膜外边界连接像素总长
6. Average / Median / Max Diameter — 骨架像素处距离变换值 × 2 的均值、中位数与最大值
7. Specific Root Length (SRL, 图像代理) — 总根长 / 估算根系体积（标定后 cm/cm³，未标定 px/px³）
8. Diameter-class Histograms — 按用户设定直径区间分别统计根长、投影面积、表面积与体积
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage

DEFAULT_DIAMETER_BINS_MM: Tuple[float, ...] = (0.2, 0.5, 1.0, 2.0)
DEFAULT_DIAMETER_BINS_PX: Tuple[float, ...] = (2.0, 5.0, 10.0, 20.0)

SCALE_MODES: Tuple[Tuple[str, str], ...] = (
    ("mm/px", "mm_per_px"),
    ("px/mm", "px_per_mm"),
    ("px/cm", "px_per_cm"),
    ("DPI (px/in)", "dpi"),
)


def mm_per_pixel_from_scale(value: Optional[float], mode: str = "mm_per_px") -> Optional[float]:
    """将用户输入的比例尺转换为每像素毫米数 (mm/px)。<=0 或 None 表示未标定。"""
    if value is None:
        return None
    v = float(value)
    if not math.isfinite(v) or v <= 0.0:
        return None
    if mode == "mm_per_px":
        return v
    if mode == "px_per_mm":
        return 1.0 / v
    if mode == "px_per_cm":
        return 10.0 / v
    if mode == "dpi":
        return 25.4 / v
    raise ValueError(f"未知比例尺模式: {mode}")


def scale_value_from_mm_per_pixel(mm_per_pixel: Optional[float], mode: str = "mm_per_px") -> float:
    """将内部 mm/px 转换为指定显示模式下的数值；未标定返回 0.0。"""
    if mm_per_pixel is None or not math.isfinite(mm_per_pixel) or mm_per_pixel <= 0.0:
        return 0.0
    if mode == "mm_per_px":
        return float(mm_per_pixel)
    if mode == "px_per_mm":
        return 1.0 / float(mm_per_pixel)
    if mode == "px_per_cm":
        return 10.0 / float(mm_per_pixel)
    if mode == "dpi":
        return 25.4 / float(mm_per_pixel)
    raise ValueError(f"未知比例尺模式: {mode}")


def parse_diameter_bins(
    raw: Any,
    *,
    calibrated: bool = False,
) -> Tuple[float, ...]:
    """解析用户输入的径级断点（逗号/空格/分号分隔的正数序列），返回升序去重元组。"""
    default_bins = DEFAULT_DIAMETER_BINS_MM if calibrated else DEFAULT_DIAMETER_BINS_PX
    if raw is None:
        return default_bins
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return default_bins
        tokens = [t for t in text.replace("；", ",").replace(";", ",").replace("，", ",").replace(" ", ",").split(",") if t]
        values: List[float] = []
        for tok in tokens:
            try:
                v = float(tok)
            except ValueError as exc:
                raise ValueError(f"径级断点包含非数字: {tok}") from exc
            if not math.isfinite(v) or v <= 0.0:
                raise ValueError("径级断点必须为正数")
            values.append(v)
        return tuple(sorted(set(values))) if values else default_bins
    if isinstance(raw, Iterable):
        values = []
        for item in raw:
            v = float(item)
            if not math.isfinite(v) or v <= 0.0:
                raise ValueError("径级断点必须为正数")
            values.append(v)
        return tuple(sorted(set(values))) if values else default_bins
    raise ValueError("径级断点格式无效")


def format_diameter_bins(bins: Optional[Sequence[float]]) -> str:
    if not bins:
        return ""
    return ", ".join(f"{float(b):g}" for b in bins)


def _bin_labels(edges: Tuple[float, ...], unit: str) -> List[str]:
    if not edges:
        return [f"≥ 0 {unit}"]
    labels: List[str] = [f"[0, {edges[0]:g}) {unit}"]
    for left, right in zip(edges[:-1], edges[1:]):
        labels.append(f"[{left:g}, {right:g}) {unit}")
    labels.append(f"≥ {edges[-1]:g} {unit}")
    return labels


def _skeleton_pixel_lengths(skel: np.ndarray) -> np.ndarray:
    """为每个骨架像素计算其局部欧氏路径长度贡献 l_i。

    对于任意一对 8-邻接骨架像素 (p, q)，其欧氏距离为 1（正交）或 sqrt(2)（对角），
    各分摊一半到 p 与 q，因此 sum(l_i) 精确等于骨架像素间的欧氏路径总长度 (TRL)。
    """
    sk = np.asarray(skel, dtype=bool)
    if sk.ndim != 2 or not sk.any():
        return np.zeros(sk.shape, dtype=np.float64)
    padded = np.pad(sk.astype(np.uint8), 1, mode="constant", constant_values=0)
    orth = (
        padded[:-2, 1:-1]
        + padded[2:, 1:-1]
        + padded[1:-1, :-2]
        + padded[1:-1, 2:]
    ).astype(np.float64)
    diag = (
        padded[:-2, :-2]
        + padded[:-2, 2:]
        + padded[2:, :-2]
        + padded[2:, 2:]
    ).astype(np.float64)
    lengths = 0.5 * (orth + math.sqrt(2.0) * diag)
    lengths[~sk] = 0.0
    return lengths


def compute_mask_area_and_perimeter(mask: np.ndarray) -> Tuple[float, float]:
    """计算二值分割掩膜的前景面积 (px²) 与外边界周长 (px)。

    - Network Area / Projected Area: 前景像素总数
    - Perimeter: 外边界连接像素总欧氏长度（cv2.RETR_EXTERNAL + CHAIN_APPROX_NONE）
    """
    binary = np.ascontiguousarray(np.asarray(mask) > 0, dtype=np.uint8)
    if binary.ndim != 2 or not binary.any():
        return 0.0, 0.0
    area = float(np.count_nonzero(binary))
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    perimeter = 0.0
    for cnt in contours:
        if len(cnt) >= 2:
            perimeter += float(cv2.arcLength(cnt, True))
        elif len(cnt) == 1:
            perimeter += 1.0
    return area, perimeter


@dataclass
class GlobalTraitsResult:
    metrics: Dict[str, Any]
    metrics_df: pd.DataFrame
    diameter_histogram_df: pd.DataFrame
    mm_per_pixel: Optional[float]
    diameter_bins: Tuple[float, ...]


def _build_metrics_table(metrics: Dict[str, Any], mm_per_pixel: Optional[float]) -> pd.DataFrame:
    calibrated = mm_per_pixel is not None and mm_per_pixel > 0
    u_len = "mm" if calibrated else "px"
    u_area = "mm²" if calibrated else "px²"
    u_vol = "mm³" if calibrated else "px³"
    u_srl = "cm/cm³" if calibrated else "px/px³"
    suf = "mm" if calibrated else "px"
    suf2 = "mm2" if calibrated else "px2"
    suf3 = "mm3" if calibrated else "px3"
    srl_key = "srl_cm_per_cm3" if calibrated else "srl_px"

    rows = [
        ("total_root_length", "Total Root Length (TRL)", "总根长", metrics.get(f"total_root_length_{suf}"), u_len),
        ("network_area", "Network Area / Projected Area", "投影面积 / 网络面积", metrics.get(f"network_area_{suf2}"), u_area),
        ("surface_area", "Surface Area (SA)", "根系表面积", metrics.get(f"surface_area_{suf2}"), u_area),
        ("root_volume", "Root Volume (RV)", "根系体积", metrics.get(f"root_volume_{suf3}"), u_vol),
        ("perimeter", "Perimeter", "轮廓周长", metrics.get(f"perimeter_{suf}"), u_len),
        ("avg_diameter", "Average Diameter", "平均直径", metrics.get(f"avg_diameter_{suf}"), u_len),
        ("median_diameter", "Median Diameter", "中位直径", metrics.get(f"median_diameter_{suf}"), u_len),
        ("max_diameter", "Max Diameter", "最大直径", metrics.get(f"max_diameter_{suf}"), u_len),
        ("srl", "Specific Root Length (SRL)", "比根长（体积代理）", metrics.get(srl_key), u_srl),
    ]
    return pd.DataFrame(rows, columns=["key", "en_name", "zh_name", "value", "unit"])


def _srl_values(trl_px: float, rv_px3: float, mm_per_pixel: Optional[float]) -> Tuple[Optional[float], Optional[float]]:
    srl_px = (trl_px / rv_px3) if rv_px3 > 0 else None
    if mm_per_pixel is not None and mm_per_pixel > 0:
        trl_mm = trl_px * mm_per_pixel
        rv_mm3 = rv_px3 * (mm_per_pixel ** 3)
        # cm / cm³ = (mm / 10) / (mm³ / 1000) = 100 * mm / mm³
        srl_cm = (100.0 * trl_mm / rv_mm3) if rv_mm3 > 0 else None
    else:
        srl_cm = None
    return srl_px, srl_cm


def _empty_histogram_df(edges: Tuple[float, ...], mm_per_pixel: Optional[float]) -> pd.DataFrame:
    calibrated = mm_per_pixel is not None and mm_per_pixel > 0
    unit = "mm" if calibrated else "px"
    labels = _bin_labels(edges, unit)
    lowers = [0.0, *edges]
    uppers: List[Optional[float]] = [*edges, None]
    rows = []
    for label, lo, hi in zip(labels, lowers, uppers):
        rows.append({
            "diameter_class": label,
            "min_diameter": lo,
            "max_diameter": hi,
            "length_px": 0.0,
            "length_ratio_pct": 0.0,
            "projected_area_px2": 0.0,
            "surface_area_px2": 0.0,
            "volume_px3": 0.0,
            "length_mm": 0.0 if calibrated else None,
            "projected_area_mm2": 0.0 if calibrated else None,
            "surface_area_mm2": 0.0 if calibrated else None,
            "volume_mm3": 0.0 if calibrated else None,
        })
    return pd.DataFrame(rows)


def compute_mask_skeleton_traits(
    mask: np.ndarray,
    skeleton: np.ndarray,
    *,
    mm_per_pixel: Optional[float] = None,
    diameter_bins: Optional[Sequence[float]] = None,
) -> GlobalTraitsResult:
    """从二值掩码与骨架提取全部 8 项标准化根系表型及径级分布直方图。"""
    scale = float(mm_per_pixel) if (mm_per_pixel is not None and mm_per_pixel > 0) else None
    calibrated = scale is not None
    edges = parse_diameter_bins(diameter_bins, calibrated=calibrated)

    binary = np.ascontiguousarray(np.asarray(mask) > 0, dtype=np.uint8)
    skel = np.asarray(skeleton) > 0 if skeleton is not None and np.asarray(skeleton).size else np.zeros_like(binary, dtype=bool)
    if binary.ndim != 2 or skel.shape != binary.shape:
        raise ValueError("mask 与 skeleton 必须为同尺寸二维数组")

    # 1. 掩膜面积与轮廓周长
    network_area_px2, perimeter_px = compute_mask_area_and_perimeter(binary)

    # 2. 边界填充后的欧氏距离变换（避免接触图像边缘的根被低估半径）
    if binary.any():
        dt = cv2.distanceTransform(np.pad(binary, 1, mode="constant", constant_values=0), cv2.DIST_L2, 5)[1:-1, 1:-1]
    else:
        dt = np.zeros(binary.shape, dtype=np.float32)

    # 3. 骨架逐像素欧氏步长贡献与半径/直径
    skel_lengths_map = _skeleton_pixel_lengths(skel)
    ys, xs = np.nonzero(skel)
    if ys.size == 0:
        metrics: Dict[str, Any] = {
            "mm_per_pixel": scale,
            "total_root_length_px": 0.0,
            "network_area_px2": network_area_px2,
            "surface_area_px2": 0.0,
            "root_volume_px3": 0.0,
            "perimeter_px": perimeter_px,
            "avg_diameter_px": 0.0,
            "median_diameter_px": 0.0,
            "max_diameter_px": 0.0,
            "srl_px": None,
            "total_root_length_mm": 0.0 if calibrated else None,
            "network_area_mm2": network_area_px2 * (scale ** 2) if calibrated else None,
            "surface_area_mm2": 0.0 if calibrated else None,
            "root_volume_mm3": 0.0 if calibrated else None,
            "perimeter_mm": perimeter_px * scale if calibrated else None,
            "avg_diameter_mm": 0.0 if calibrated else None,
            "median_diameter_mm": 0.0 if calibrated else None,
            "max_diameter_mm": 0.0 if calibrated else None,
            "srl_cm_per_cm3": None,
        }
        return GlobalTraitsResult(
            metrics=metrics,
            metrics_df=_build_metrics_table(metrics, scale),
            diameter_histogram_df=_empty_histogram_df(edges, scale),
            mm_per_pixel=scale,
            diameter_bins=edges,
        )

    radii_px = dt[ys, xs].astype(np.float64)
    # 骨架上若因断根连接产生位于掩膜外的极少数像素，兜底半径为 0.5 px
    radii_px = np.where(radii_px > 0.0, radii_px, 0.5)
    diameters_px = 2.0 * radii_px
    seg_len_px = skel_lengths_map[ys, xs]

    trl_px = float(np.sum(seg_len_px))
    sa_px2 = float(np.sum(2.0 * math.pi * radii_px * seg_len_px))
    rv_px3 = float(np.sum(math.pi * (radii_px ** 2) * seg_len_px))
    avg_d_px = float(np.mean(diameters_px))
    med_d_px = float(np.median(diameters_px))
    max_d_px = float(np.max(diameters_px))
    srl_px, srl_cm = _srl_values(trl_px, rv_px3, scale)

    metrics = {
        "mm_per_pixel": scale,
        "total_root_length_px": trl_px,
        "network_area_px2": network_area_px2,
        "surface_area_px2": sa_px2,
        "root_volume_px3": rv_px3,
        "perimeter_px": perimeter_px,
        "avg_diameter_px": avg_d_px,
        "median_diameter_px": med_d_px,
        "max_diameter_px": max_d_px,
        "srl_px": srl_px,
        "total_root_length_mm": trl_px * scale if calibrated else None,
        "network_area_mm2": network_area_px2 * (scale ** 2) if calibrated else None,
        "surface_area_mm2": sa_px2 * (scale ** 2) if calibrated else None,
        "root_volume_mm3": rv_px3 * (scale ** 3) if calibrated else None,
        "perimeter_mm": perimeter_px * scale if calibrated else None,
        "avg_diameter_mm": avg_d_px * scale if calibrated else None,
        "median_diameter_mm": med_d_px * scale if calibrated else None,
        "max_diameter_mm": max_d_px * scale if calibrated else None,
        "srl_cm_per_cm3": srl_cm,
    }

    # 4. 径级分布直方图（按当前单位下的直径断点分箱）
    # 投影面积通过最近骨架像素的 Voronoi 归属统计，使各径级投影面积之和精确等于 Network Area
    edges_px = np.asarray([e / scale for e in edges], dtype=np.float64) if calibrated else np.asarray(edges, dtype=np.float64)
    n_bins = len(edges) + 1
    skel_bin_idx = np.searchsorted(edges_px, diameters_px, side="right")

    len_bins_px = np.bincount(skel_bin_idx, weights=seg_len_px, minlength=n_bins).astype(np.float64)
    sa_bins_px2 = np.bincount(skel_bin_idx, weights=2.0 * math.pi * radii_px * seg_len_px, minlength=n_bins).astype(np.float64)
    rv_bins_px3 = np.bincount(skel_bin_idx, weights=math.pi * (radii_px ** 2) * seg_len_px, minlength=n_bins).astype(np.float64)

    # 在掩膜紧致包围盒内计算最近骨架像素归属，兼顾大图速度与精确度
    proj_bins_px2 = np.zeros(n_bins, dtype=np.float64)
    if binary.any():
        fg_ys, fg_xs = np.nonzero(binary)
        y0 = int(min(fg_ys.min(), ys.min()))
        y1 = int(max(fg_ys.max(), ys.max())) + 1
        x0 = int(min(fg_xs.min(), xs.min()))
        x1 = int(max(fg_xs.max(), xs.max())) + 1
        sub_skel = skel[y0:y1, x0:x1]
        sub_bin = binary[y0:y1, x0:x1] > 0
        bin_map = np.zeros(sub_skel.shape, dtype=np.int32)
        bin_map[ys - y0, xs - x0] = skel_bin_idx
        _, nearest_idx = ndimage.distance_transform_edt(~sub_skel, return_indices=True)
        fg_bins = bin_map[nearest_idx[0][sub_bin], nearest_idx[1][sub_bin]]
        proj_bins_px2 = np.bincount(fg_bins, minlength=n_bins).astype(np.float64)

    unit = "mm" if calibrated else "px"
    labels = _bin_labels(edges, unit)
    lowers = [0.0, *edges]
    uppers: List[Optional[float]] = [*edges, None]
    hist_rows = []
    for k in range(n_bins):
        l_px = float(len_bins_px[k])
        p_px2 = float(proj_bins_px2[k])
        s_px2 = float(sa_bins_px2[k])
        v_px3 = float(rv_bins_px3[k])
        hist_rows.append({
            "diameter_class": labels[k],
            "min_diameter": lowers[k],
            "max_diameter": uppers[k],
            "length_px": l_px,
            "length_ratio_pct": (100.0 * l_px / trl_px) if trl_px > 0 else 0.0,
            "projected_area_px2": p_px2,
            "surface_area_px2": s_px2,
            "volume_px3": v_px3,
            "length_mm": l_px * scale if calibrated else None,
            "projected_area_mm2": p_px2 * (scale ** 2) if calibrated else None,
            "surface_area_mm2": s_px2 * (scale ** 2) if calibrated else None,
            "volume_mm3": v_px3 * (scale ** 3) if calibrated else None,
        })

    return GlobalTraitsResult(
        metrics=metrics,
        metrics_df=_build_metrics_table(metrics, scale),
        diameter_histogram_df=pd.DataFrame(hist_rows),
        mm_per_pixel=scale,
        diameter_bins=edges,
    )


def compute_vector_global_traits(
    document: Any,
    *,
    diameter_bins: Optional[Sequence[float]] = None,
    mask: Optional[np.ndarray] = None,
) -> GlobalTraitsResult:
    """从矢量根系文档 (RootDocument) 计算全部 8 项整体表型与径级分布直方图。

    - TRL / SA / RV / Average, Median, Max Diameter / SRL / 径级分布：由当前矢量折线与节点直径实时计算，
      因此用户编辑节点、直径、删除根或修改标定后立即更新。
    - Network Area 与 Perimeter：优先使用掩膜实测值（SourceRef 中记录或传入 mask），
      若缺失源掩膜则投影面积退化为矢量投影积分 sum(d·l)，周长为 None。
    """
    scale = document.source.mm_per_pixel
    scale = float(scale) if (scale is not None and scale > 0) else None
    calibrated = scale is not None
    raw_bins = diameter_bins if diameter_bins is not None else getattr(document.config, "diameter_bins", None)
    edges = parse_diameter_bins(raw_bins, calibrated=calibrated)

    # 收集所有矢量折线段的长度与直径
    seg_lengths: List[float] = []
    seg_diameters: List[float] = []
    measured_diameters: List[float] = []
    trl_px = 0.0
    sa_px2 = 0.0
    rv_px3 = 0.0
    vector_proj_px2 = 0.0

    for root in document.roots:
        if getattr(document, "is_dicot_trace", False) and document.root_order(root.id) is None:
            continue
        nodes = root.nodes
        if len(nodes) < 2:
            continue
        for node in nodes:
            if node.diameter_px is not None and node.diameter_source in ("measured", "manual"):
                measured_diameters.append(float(node.diameter_px))
        for left, right in zip(nodes[:-1], nodes[1:]):
            seg_len = math.hypot(right.x - left.x, right.y - left.y)
            if seg_len <= 0.0:
                continue
            trl_px += seg_len
            if "bridge_end" in getattr(right, "tags", ()):
                continue
            d_left = left.diameter_px if (left.diameter_px is not None and left.diameter_source in ("measured", "manual")) else None
            d_right = right.diameter_px if (right.diameter_px is not None and right.diameter_source in ("measured", "manual")) else None
            if d_left is not None and d_right is not None:
                d_seg = 0.5 * (float(d_left) + float(d_right))
            elif d_left is not None:
                d_seg = float(d_left)
            elif d_right is not None:
                d_seg = float(d_right)
            else:
                d_seg = None
            if d_seg is not None and d_seg > 0.0:
                r_seg = 0.5 * d_seg
                sa_px2 += 2.0 * math.pi * r_seg * seg_len
                rv_px3 += math.pi * (r_seg ** 2) * seg_len
                vector_proj_px2 += d_seg * seg_len
                seg_lengths.append(seg_len)
                seg_diameters.append(d_seg)

    # 掩膜面积与周长
    network_area_px2: Optional[float] = getattr(document.source, "network_area_px2", None)
    perimeter_px: Optional[float] = getattr(document.source, "perimeter_px", None)
    if mask is not None and np.asarray(mask).size:
        network_area_px2, perimeter_px = compute_mask_area_and_perimeter(mask)
    if network_area_px2 is None:
        network_area_px2 = vector_proj_px2 if seg_lengths else 0.0

    if measured_diameters:
        d_arr = np.asarray(measured_diameters, dtype=np.float64)
        avg_d_px: Optional[float] = float(np.mean(d_arr))
        med_d_px: Optional[float] = float(np.median(d_arr))
        max_d_px: Optional[float] = float(np.max(d_arr))
    else:
        avg_d_px = None
        med_d_px = None
        max_d_px = None

    srl_px, srl_cm = _srl_values(trl_px, rv_px3, scale)

    metrics: Dict[str, Any] = {
        "mm_per_pixel": scale,
        "total_root_length_px": trl_px,
        "network_area_px2": network_area_px2,
        "surface_area_px2": sa_px2,
        "root_volume_px3": rv_px3,
        "perimeter_px": perimeter_px,
        "avg_diameter_px": avg_d_px,
        "median_diameter_px": med_d_px,
        "max_diameter_px": max_d_px,
        "srl_px": srl_px,
        "total_root_length_mm": trl_px * scale if calibrated else None,
        "network_area_mm2": network_area_px2 * (scale ** 2) if (calibrated and network_area_px2 is not None) else None,
        "surface_area_mm2": sa_px2 * (scale ** 2) if calibrated else None,
        "root_volume_mm3": rv_px3 * (scale ** 3) if calibrated else None,
        "perimeter_mm": perimeter_px * scale if (calibrated and perimeter_px is not None) else None,
        "avg_diameter_mm": avg_d_px * scale if (calibrated and avg_d_px is not None) else None,
        "median_diameter_mm": med_d_px * scale if (calibrated and med_d_px is not None) else None,
        "max_diameter_mm": max_d_px * scale if (calibrated and max_d_px is not None) else None,
        "srl_cm_per_cm3": srl_cm,
    }

    if not seg_lengths:
        return GlobalTraitsResult(
            metrics=metrics,
            metrics_df=_build_metrics_table(metrics, scale),
            diameter_histogram_df=_empty_histogram_df(edges, scale),
            mm_per_pixel=scale,
            diameter_bins=edges,
        )

    edges_px = np.asarray([e / scale for e in edges], dtype=np.float64) if calibrated else np.asarray(edges, dtype=np.float64)
    n_bins = len(edges) + 1
    d_seg_arr = np.asarray(seg_diameters, dtype=np.float64)
    l_seg_arr = np.asarray(seg_lengths, dtype=np.float64)
    r_seg_arr = 0.5 * d_seg_arr
    bin_idx = np.searchsorted(edges_px, d_seg_arr, side="right")

    len_bins_px = np.bincount(bin_idx, weights=l_seg_arr, minlength=n_bins).astype(np.float64)
    proj_bins_px2 = np.bincount(bin_idx, weights=d_seg_arr * l_seg_arr, minlength=n_bins).astype(np.float64)
    sa_bins_px2 = np.bincount(bin_idx, weights=2.0 * math.pi * r_seg_arr * l_seg_arr, minlength=n_bins).astype(np.float64)
    rv_bins_px3 = np.bincount(bin_idx, weights=math.pi * (r_seg_arr ** 2) * l_seg_arr, minlength=n_bins).astype(np.float64)

    unit = "mm" if calibrated else "px"
    labels = _bin_labels(edges, unit)
    lowers = [0.0, *edges]
    uppers: List[Optional[float]] = [*edges, None]
    hist_rows = []
    for k in range(n_bins):
        l_px = float(len_bins_px[k])
        p_px2 = float(proj_bins_px2[k])
        s_px2 = float(sa_bins_px2[k])
        v_px3 = float(rv_bins_px3[k])
        hist_rows.append({
            "diameter_class": labels[k],
            "min_diameter": lowers[k],
            "max_diameter": uppers[k],
            "length_px": l_px,
            "length_ratio_pct": (100.0 * l_px / trl_px) if trl_px > 0 else 0.0,
            "projected_area_px2": p_px2,
            "surface_area_px2": s_px2,
            "volume_px3": v_px3,
            "length_mm": l_px * scale if calibrated else None,
            "projected_area_mm2": p_px2 * (scale ** 2) if calibrated else None,
            "surface_area_mm2": s_px2 * (scale ** 2) if calibrated else None,
            "volume_mm3": v_px3 * (scale ** 3) if calibrated else None,
        })

    return GlobalTraitsResult(
        metrics=metrics,
        metrics_df=_build_metrics_table(metrics, scale),
        diameter_histogram_df=pd.DataFrame(hist_rows),
        mm_per_pixel=scale,
        diameter_bins=edges,
    )
