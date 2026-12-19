"""Adapters for current measurement results and tabular tool outputs."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import re

import numpy as np
import pandas as pd


def publish_vectors(store, document, tables, traits):
    crown = document.is_crown_trace
    source = "冠根识别" if crown else "根系表型beta"
    if document.is_dicot_trace:
        source = "双子叶根系"
    sample = document.source.mask_path or document.source.image_path or document.document_id
    unit = "mm" if document.source.mm_per_pixel else "px"
    length = "length_" + unit
    diameter = "mean_diameter_" + unit
    level = "级次"
    ids = {r.id: f"R{i}" for i, r in enumerate(document.visible_roots(), 1)}
    rows = {row["root_id"]: row for row in tables["roots"].to_dict("records")}
    attachments = {row["root_id"]: row for row in tables["attachments"].to_dict("records")}
    children = defaultdict(list)
    details = []
    analyzed = not crown or document.source.algorithm_version == "crown-laterals-1"
    if document.is_dicot_trace:
        analyzed = document.source.algorithm_version == "dicot-laterals-1"
    for key, label in ids.items():
        row = rows[key]
        parent = row["parent_root_id"]
        children[parent].append(row)
        a = attachments.get(key, {})
        details.append(
            {
                "根": label,
                level: row["order"],
                "父根": ids.get(parent),
                f"长度 ({unit})": row[length],
                f"平均直径 ({unit})": row[diameter],
                "状态": row["review_state"],
                "完整性": row["completeness"],
                "侧根数": row["direct_child_count"] if analyzed else None,
                f"附着位置 ({unit})": a.get("attachment_s_" + unit),
                "分支角 (°)": a.get("branch_angle_deg"),
                f"表面积 ({unit}²)": row["surface_area_" + unit + "2"],
                f"体积 ({unit}³)": row["volume_" + unit + "3"],
            }
        )
    result = {}
    if document.is_dicot_trace:
        result["主根汇总"] = tables["dicot_summary"]
        for detail, key in zip(details, ids):
            detail["直径可信度"] = rows[key]["diameter_quality"]
            detail[f"侧根间距 ({unit})"] = rows[key]["spacing_"+unit]
    if crown:
        summary = []
        for key, label in ids.items():
            row = rows[key]
            if row["order"] != 1:
                continue
            laterals = children[key]
            total = sum(r[length] for r in laterals)
            summary.append(
                {
                    "根": label,
                    f"冠根长度 ({unit})": row[length],
                    f"平均直径 ({unit})": row[diameter],
                    "状态": row["review_state"],
                    "侧根数": len(laterals) if analyzed else None,
                    f"侧根总长 ({unit})": total if analyzed else None,
                    f"平均侧根长 ({unit})": total / len(laterals) if laterals else None,
                    f"侧根密度 (1/{unit})": row["lateral_density_per_" + unit]
                    if analyzed
                    else None,
                    "待确认侧根数": sum(r["review_state"] == "pending" for r in laterals)
                    if analyzed
                    else None,
                }
            )
        result["冠根汇总"] = summary
    result["逐根明细"] = details
    groups = defaultdict(list)
    for key in ids:
        r = rows[key]
        order = r["order"]
        groups[None if pd.isna(order) else int(order)].append(r)
    stats = []
    for order, group in groups.items():
        total = sum(r[length] for r in group)
        coverage = sum(r[length] * r["diameter_coverage"] for r in group)
        weighted = sum(
            r[diameter] * r[length] * r["diameter_coverage"] for r in group if pd.notna(r[diameter])
        )
        stats.append(
            {
                level: order,
                "根数": len(group),
                f"总根长 ({unit})": total,
                f"平均根长 ({unit})": total / len(group),
                f"平均直径 ({unit})": weighted / coverage if coverage else None,
                "待确认": sum(r["review_state"] == "pending" for r in group),
            }
        )
    result["级次统计"] = stats
    if traits is not None:
        result["整体表型"] = traits.metrics_df
        result["径级分布"] = traits.diameter_histogram_df
    store.publish(source, sample, result, replace_group=True)


def publish_phenotype(store, path, result):
    if result is None or getattr(result, "error", None) or not path:
        return
    frames = {
        name: getattr(result, key, None)
        for name, key in (
            ("整体表型", "global_traits_df"),
            ("级次统计", "summary_df"),
            ("逐根明细", "detail_df"),
            ("径级分布", "diameter_histogram_df"),
        )
    }
    per_root = []
    for i, root in enumerate(getattr(result, "roots", ()) or (), 1):
        frame = root.get("summary_df")
        if frame is not None and not frame.empty:
            per_root.append(frame.assign(根=f"R{i}"))
    if per_root:
        frames["分根统计"] = pd.concat(per_root, ignore_index=True)
    scale = getattr(result, "mm_per_pixel", None)
    for kind in ("级次统计", "分根统计", "逐根明细"):
        frame = frames.get(kind)
        if frame is None or frame.empty:
            continue
        frame = frame.copy()
        zscore = frame.attrs.get("zscore", False)
        unit = "Z" if zscore else ("mm" if scale else "px")
        for col in ("total_length", "avg_length", "avg_diameter", "length", "diameter"):
            if col in frame:
                if scale and not zscore:
                    frame[col] *= scale
                frame.rename(columns={col: f"{col} ({unit})"}, inplace=True)
        frames[kind] = frame
    if any(f is not None and not f.empty for f in frames.values()):
        store.publish("根系表型", path, frames, replace_group=True)


def publish_mask(store, source, path, mask, classes=None):
    if path and mask is not None and mask.size:
        count = int(np.count_nonzero(mask))
        tables = {"掩码统计": [{
            "宽度 (px)": mask.shape[1],
            "高度 (px)": mask.shape[0],
            "前景像素数": count,
            "前景占比 (%)": 100 * count / mask.size,
        }]}
        if classes:
            ids, counts = np.unique(mask, return_counts=True)
            pixels = dict(zip(ids.tolist(), counts.tolist()))
            tables["类别用量"] = [
                {"类别编号": c.id, "类别名称": c.name, "像素数": pixels.get(c.id, 0),
                 "占比 (%)": 100 * pixels.get(c.id, 0) / mask.size}
                for c in classes
            ]
        store.publish(source, path, tables, replace_group=classes is not None)


_EPOCH = re.compile(
    r"Epoch\s*\[(\d+)/\d+\]\s+train_loss=(\S+)\s+val_loss=(\S+)\s+val_dice=(\S+)\s+val_iou=(\S+)\s+lr=(\S+)"
)


def publish_task(store, state):
    """Collect explicit table artifacts and numeric reports, never raw logs or tool inputs."""
    if not state.result or state.status not in ("success", "cancelled"):
        return
    source = {
        "training": "模型训练",
        "segmentation": "图像分割",
        "annotation": "数据标注",
        "datasets": "数据集",
    }.get(state.tool_id.partition(".")[0], state.title)
    metrics = state.result.metrics or {}
    tables = {}
    sample = str(metrics.get("dataset_id") or state.id)
    if state.tool_id in ("training.local_train", "training.ssh_train"):
        history = []
        for line in state.logs:
            match = _EPOCH.search(line)
            if match:
                history.append([int(match[1]), *map(float, match.groups()[1:])])
        if history:
            tables["训练指标"] = pd.DataFrame(
                history, columns=["Epoch", "Train loss", "Val loss", "Val Dice", "Val IoU", "LR"]
            )
    elif state.status == "success":
        if state.tool_id == "segmentation.batch_predict":
            tables["分割统计"] = [
                {"成功数": metrics.get("success"), "失败数": metrics.get("failed_count")}
            ]
        elif state.tool_id == "annotation.tile_directory":
            tables["切片统计"] = [{"图像数": metrics.get("image_count")}]
        elif source == "数据集":
            report = metrics.get("report") or {}
            counts = {k: v for k, v in {**metrics, **report}.items() if isinstance(v, (int, float))}
            if metrics.get("splits"):
                counts.update(metrics["splits"])
            if counts:
                tables[state.title] = [counts]
            if metrics.get("issues"):
                tables["检查结果"] = metrics["issues"]
        for artifact in state.result.artifacts:
            if artifact.kind == "table":
                if artifact.data is not None:
                    tables[artifact.id] = artifact.data
                elif artifact.path:
                    path = Path(artifact.path)
                    if path.suffix.lower() in (".csv", ".tsv"):
                        tables[artifact.id] = pd.read_csv(
                            path, sep="\t" if path.suffix.lower() == ".tsv" else ","
                        )
                    elif path.suffix.lower() == ".xlsx":
                        tables[artifact.id] = pd.read_excel(path)
            elif artifact.id in ("masks_dir", "tiles_root") and artifact.path:
                sample = str(artifact.path)
    if tables:
        store.publish(source, sample, tables)
