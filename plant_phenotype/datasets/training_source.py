# -*- coding: utf-8 -*-
"""训练读取接口：从数据集目录给出明确的 (原图, 掩码) 列表。"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

from plant_phenotype.datasets.schema import DATASET_FILE, SPLITS, LabelClass
from plant_phenotype.datasets.store import DatasetError, DatasetProtectedError, DatasetStore

Pair = tuple[str, str]


@dataclass(frozen=True)
class TrainingEntry:
    """训练样本条目：携带状态与可选概率图路径，便于伪标签过滤与分池采样。"""

    image: str
    mask: str
    status: str = "annotated"
    prob_mask: str | None = None
    uncertainty: float | None = None

    @property
    def pair(self) -> Pair:
        return (self.image, self.mask)


def is_dataset_dir(path: str | Path) -> bool:
    return (Path(path) / DATASET_FILE).is_file()


def dataset_tile_size(path: str | Path) -> int | None:
    """Read just the tiling metadata, without scanning raw image folders or the sample list."""
    if not is_dataset_dir(path):
        return None
    with (Path(path) / DATASET_FILE).open(encoding="utf-8") as f:
        origin = json.load(f).get("provenance") or {}
    size = origin.get("tile_size")
    if origin.get("kind") == "tiles" and type(size) is int and size > 0:
        return size
    return None


def semantic_training_entries(dataset_dir: str | Path, include_predicted: bool = False,
                              *, binary_only: bool = False) -> tuple[dict[str, list[TrainingEntry]], list[LabelClass]]:
    """返回各划分的训练条目（含状态与概率图路径）和前景类别。

    验证集在存在已标注样本时始终只使用已标注样本，避免用未复核预测虚高或污染验证指标。
    """
    dataset_dir = Path(dataset_dir).resolve()
    ds = DatasetStore(dataset_dir.parent).load_from_path(dataset_dir)
    if ds.meta.task_type != "semantic":
        raise DatasetProtectedError("请先将实例数据集转换为语义数据集再训练。")
    classes = sorted(ds.meta.foreground_classes, key=lambda c: c.id)
    if not classes:
        raise DatasetError("数据集没有前景类别，请先在标签管理中添加类别。")
    if binary_only:
        ds.binary_foreground_class()
    statuses = {"annotated", "predicted"} if include_predicted else {"annotated"}
    groups: dict[str, list[TrainingEntry]] = {"": [], **{s: [] for s in SPLITS}}
    for s in ds.samples:
        if s.mask and s.status in statuses and not s.exclude_from_training:
            img, mask = ds.abs(s.image), ds.abs(s.mask)
            if img.is_file() and mask.is_file():
                prob = None
                if s.prob_mask:
                    p = ds.abs(s.prob_mask)
                    if p.is_file():
                        prob = str(p)
                groups[s.split or ""].append(
                    TrainingEntry(str(img), str(mask), s.status, prob, s.uncertainty)
                )
    # 验证集若已有人工标注样本，绝不混入未复核的预测样本
    val_annotated = [e for e in groups["val"] if e.status == "annotated"]
    if val_annotated:
        groups["val"] = val_annotated
    if not any(groups.values()):
        if any(s.mask and s.status in statuses and s.exclude_from_training for s in ds.samples):
            raise DatasetError(f"数据集「{ds.name}」没有可训练的切块，请检查前景比例阈值。")
        hint = "" if include_predicted else "（预测/候选状态的样本默认不参与训练）"
        raise DatasetError(f"数据集「{ds.name}」中没有可用于训练的已标注样本{hint}")
    return groups, classes


def semantic_training_data(dataset_dir: str | Path, include_predicted: bool = False,
                           *, binary_only: bool = False) -> tuple[dict[str, list[Pair]], list[LabelClass]]:
    """返回已配对的各划分和前景类别。通道顺序固定，背景始终为 0。"""
    entry_groups, classes = semantic_training_entries(
        dataset_dir, include_predicted=include_predicted, binary_only=binary_only
    )
    groups = {k: [e.pair for e in v] for k, v in entry_groups.items()}
    return groups, classes


def binary_training_splits(dataset_dir: str | Path, include_predicted: bool = False) -> dict[str, list[Pair]]:
    """保留仅接受单前景数据的旧接口。"""
    return semantic_training_data(dataset_dir, include_predicted, binary_only=True)[0]


def binary_training_pairs(dataset_dir: str | Path, include_predicted: bool = False) -> list[Pair]:
    """二值语义训练使用的全部配对（不区分划分）。"""
    groups = binary_training_splits(dataset_dir, include_predicted)
    return [p for k in ("", *SPLITS) for p in groups[k]]


def describe_splits(groups: dict[str, list[Pair]]) -> str:
    """训练时各划分的用法说明，如 “训练集 70 + 未划分 3 用于训练，验证集 20 用于验证，测试集 10 不参与训练”。"""
    train, extra, val, test = (len(groups.get(k, [])) for k in ("train", "", "val", "test"))
    if not (train or val or test):
        return f"未划分 {extra} 对，训练时按比例随机划出验证集"
    used = f"训练集 {train}" + (f" + 未划分 {extra}" if extra else "") + " 用于训练"
    used += f"，验证集 {val} 用于验证" if val else "，无验证集，从训练样本中按比例随机划出"
    if test:
        used += f"，测试集 {test} 不参与训练"
    return used
