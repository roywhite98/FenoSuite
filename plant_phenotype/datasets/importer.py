# -*- coding: utf-8 -*-
"""导入：把外部原图/掩码复制到软件数据目录，并按映射统一为类别编号图。"""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Callable, Iterable, Mapping

from PIL import Image

from plant_phenotype.datasets import mask_io
from plant_phenotype.datasets.pairing import PairingRules, discover_pairs, index_masks
from plant_phenotype.datasets.schema import BACKGROUND_ID, LabelClass, default_color
from plant_phenotype.datasets.store import Dataset, DatasetProtectedError, DatasetStore, ProgressFn, now_iso

CancelFn = Callable[[], bool]


def _check_cancel(cancel: CancelFn | None, *, pending: Dataset | None = None) -> None:
    if cancel and cancel():
        # Files are copied incrementally. Keep the index consistent on Stop.
        if pending is not None:
            pending.save()
        raise RuntimeError("cancelled")


@dataclass
class MaskScan:
    """掩码中出现的像素值/颜色统计。"""

    keys: dict[str, dict[str, int]] = field(default_factory=dict)
    is_color: bool = False
    errors: list[tuple[str, str]] = field(default_factory=list)
    n_files: int = 0

    @property
    def kind(self) -> str:
        if self.is_color:
            return "color"
        vals = {int(k) for k in self.keys}
        if vals <= {0, 255} or vals <= {0, 1}:
            return "binary"
        return "index"


def scan_mask_values(masks: Iterable[Path], progress: ProgressFn | None = None,
                     cancel: CancelFn | None = None) -> MaskScan:
    masks = list(masks)
    scan = MaskScan(n_files=len(masks))
    for i, path in enumerate(masks):
        _check_cancel(cancel)
        if progress:
            progress(i, len(masks), path.name)
        try:
            raw = mask_io.read_raw_mask(path)
            keys = mask_io.unique_keys(raw)
        except Exception as e:
            scan.errors.append((str(path), str(e)))
            continue
        if raw.ndim == 3:
            scan.is_color = True
        for k, n in keys.items():
            entry = scan.keys.setdefault(k, {"pixels": 0, "files": 0})
            entry["pixels"] += n
            entry["files"] += 1
    if scan.is_color:
        # 混合灰度与彩色掩码时，把灰度值统一表示为灰色键
        scan.keys = {
            (k if mask_io.is_color_key(k) else mask_io.color_key((int(k),) * 3)): v for k, v in scan.keys.items()
        }
    if progress:
        progress(len(masks), len(masks), "扫描完成")
    return scan


def suggest_mapping(scan: MaskScan) -> tuple[dict[str, int], list[LabelClass]]:
    """根据扫描结果给出默认映射：二值 → 背景/根；编号 → 原值为类别 ID；彩色 → 黑色为背景，其余按像素数排序。"""
    classes = [LabelClass(BACKGROUND_ID, "背景", default_color(BACKGROUND_ID))]
    mapping: dict[str, int] = {}
    if not scan.keys:
        classes.append(LabelClass(1, "根", default_color(1)))
        return {"0": 0, "255": 1, "1": 1}, classes
    if scan.is_color:
        next_id = 1
        for key, _ in sorted(scan.keys.items(), key=lambda kv: -kv[1]["pixels"]):
            if key == "#000000":
                mapping[key] = BACKGROUND_ID
                continue
            mapping[key] = next_id
            classes.append(LabelClass(next_id, f"类别{next_id}", mask_io.parse_color_key(key)))
            next_id += 1
        return mapping, classes
    if scan.kind == "binary":
        classes.append(LabelClass(1, "根", default_color(1)))
        for key in scan.keys:
            mapping[key] = 0 if int(key) == 0 else 1
        return mapping, classes
    for key in sorted(scan.keys, key=int):
        v = int(key)
        mapping[key] = v
        if v != BACKGROUND_ID:
            classes.append(LabelClass(v, f"类别{v}", default_color(v)))
    return mapping, classes


@dataclass
class ImportOptions:
    name: str
    rules: PairingRules = field(default_factory=PairingRules)
    mapping: dict[str, int] = field(default_factory=dict)
    classes: list[LabelClass] = field(default_factory=list)
    task_type: str = "semantic"
    mask_status: str = "annotated"
    include_unpaired: bool = True
    description: str = ""
    keep_splits: bool = True


def _validate_mapping(mapping: Mapping[str, int], classes: list[LabelClass]) -> None:
    ids = {c.id for c in classes}
    bad = sorted({v for v in mapping.values() if v not in ids})
    if bad:
        raise ValueError(f"映射指向未定义的类别 ID: {bad}")


def import_dataset(store: DatasetStore, source: str | Path, options: ImportOptions,
                   progress: ProgressFn | None = None, cancel: CancelFn | None = None,
                   log: Callable[[str], None] | None = None) -> tuple[Dataset, dict[str, Any]]:
    """扫描源目录、建立新数据集并复制文件。存在未映射像素值的掩码不写入，记入失败报告。"""
    source = Path(source)
    if options.task_type != "semantic":
        raise ValueError("目录导入目前只生成语义分割数据集；实例数据可由语义数据集转换得到")
    classes = options.classes or suggest_mapping(MaskScan())[1]
    _validate_mapping(options.mapping, classes)
    result = discover_pairs(source, options.rules)
    if log:
        log(f"布局: {result.layout}；原图 {len(result.pairs)} 张，已配对 {result.n_paired} 张，"
            f"未匹配掩码 {len(result.orphan_masks)} 个")
        if result.split_counts:
            log(f"源目录划分: {result.split_counts}" + ("" if options.keep_splits else "（不保留）"))
    pairs = result.pairs if options.include_unpaired else [p for p in result.pairs if p.mask is not None]
    if not pairs:
        raise ValueError(f"源目录中未找到可导入的图像: {source}")
    ds = store.create(
        options.name, task_type="semantic", classes=classes, description=options.description,
        value_mapping=options.mapping,
        provenance={
            "kind": "import", "source": str(source), "time": now_iso(),
            "rules": options.rules.to_dict(), "layout": result.layout,
            "source_splits": result.split_counts, "keep_splits": options.keep_splits,
        },
    )
    report: dict[str, Any] = {
        "source": str(source), "layout": result.layout, "dataset_id": ds.id,
        "images": 0, "masks": 0, "unpaired_images": [], "orphan_masks": [str(p) for p in result.orphan_masks],
        "conflicts": result.conflicts, "failed": [], "size_mismatch": [],
    }
    name_counts = Counter(p.image.name.lower() for p in pairs)
    try:
        for i, pair in enumerate(pairs):
            _check_cancel(cancel)
            if progress:
                progress(i, len(pairs), pair.image.name)
            preferred = pair.image.name
            if pair.group and name_counts[pair.image.name.lower()] > 1:
                preferred = f"{pair.group}_{pair.image.name}"
            try:
                sample = ds.add_image(pair.image, preferred_name=preferred,
                                      split=pair.split if options.keep_splits else None)
            except Exception as e:
                report["failed"].append({"file": str(pair.image), "error": f"复制原图失败: {e}"})
                continue
            report["images"] += 1
            if pair.mask is None:
                report["unpaired_images"].append(str(pair.image))
                continue
            try:
                unknown = ds.assign_mask_file(sample, pair.mask, options.mapping, status=options.mask_status)
            except Exception as e:
                report["failed"].append({"file": str(pair.mask), "error": f"读取掩码失败: {e}"})
                continue
            if unknown:
                report["failed"].append({"file": str(pair.mask), "error": f"存在未映射的像素值: {sorted(unknown)}"})
                continue
            report["masks"] += 1
            if sample.width is not None:
                try:
                    mw, mh = mask_io.read_image_size(pair.mask)
                    if (mw, mh) != (sample.width, sample.height):
                        report["size_mismatch"].append(
                            {"sample": sample.id, "image": [sample.width, sample.height], "mask": [mw, mh]}
                        )
                except Exception:
                    pass
            if i % 50 == 49:
                ds.save()
    finally:
        ds.add_history("import", f"{source}；原图 {report['images']}，掩码 {report['masks']}，失败 {len(report['failed'])}")
        ds.save()
    if ds.has_splits:
        report["splits"] = ds.split_counts()
    report_path = ds.write_report("import", report)
    report["report_path"] = str(report_path)
    if progress:
        progress(len(pairs), len(pairs), "导入完成")
    return ds, report


def add_images(ds: Dataset, files: Iterable[Path], progress: ProgressFn | None = None,
               cancel: CancelFn | None = None, splits: Mapping[str, str | None] | None = None) -> list[str]:
    """splits 以原文件路径（str）为键指定样本划分，未列出的为未划分。"""
    files = list(files)
    splits = splits or {}
    added = []
    for i, f in enumerate(files):
        _check_cancel(cancel, pending=ds if added else None)
        if progress:
            progress(i, len(files), Path(f).name)
        added.append(ds.add_image(Path(f), split=splits.get(str(f))).id)
    ds.add_history("add_images", f"{len(added)} 张")
    ds.save()
    return added


def _load_uncertainty_map(mask_dir: Path) -> dict[str, float]:
    """读取批量预测同目录生成的 uncertainty.json（stem -> float）。"""
    for candidate in (mask_dir / "uncertainty.json", mask_dir.parent / "uncertainty.json"):
        if candidate.is_file():
            try:
                raw = json.loads(candidate.read_text(encoding="utf-8"))
                if isinstance(raw, Mapping):
                    return {str(k).lower(): float(v) for k, v in raw.items() if v is not None}
            except Exception:
                return {}
    return {}


def _find_prob_file(prob_dir: Path | None, stem: str) -> Path | None:
    if prob_dir is None or not prob_dir.is_dir():
        return None
    for name in (f"{stem}_prob.png", f"{stem}.png"):
        p = prob_dir / name
        if p.is_file():
            return p
    return None


@contextmanager
def _aligned_predictions(image_path: Path, mask: Path, prob: Path | None):
    """Undo legacy OpenCV EXIF transforms only when the swapped axes prove a mismatch."""
    size = mask_io.read_image_size(image_path)
    mask_size = mask_io.read_image_size(mask)
    prob_size = mask_io.read_image_size(prob) if prob else size
    if mask_size == prob_size == size:
        yield mask, prob
        return
    with Image.open(image_path) as image:
        orientation = image.getexif().get(274)
    # Invert the display transform. Mirrored diagonals are self-inverse.
    ops = getattr(Image, "Transpose", Image)
    inverse = {5: ops.TRANSPOSE, 6: ops.ROTATE_90, 7: ops.TRANSVERSE, 8: ops.ROTATE_270}.get(orientation)
    for actual, label in ((mask_size, "预测掩码"), (prob_size, "概率图")):
        if actual != size and (actual != size[::-1] or inverse is None):
            raise ValueError(f"{label}与原图尺寸不一致：{actual[0]}×{actual[1]} / {size[0]}×{size[1]}")
    # Keep the cache intact and validate both files before replacing any dataset annotation.
    with TemporaryDirectory(prefix="prediction-") as temp:
        def restore(path, name):
            target = Path(temp) / name
            with Image.open(path) as src:
                src.transpose(inverse).save(target, compress_level=1)
            return target

        yield (restore(mask, "mask.png") if mask_size != size else mask,
               restore(prob, "prob.png") if prob_size != size else prob)


def pair_masks_from_dir(ds: Dataset, mask_dir: str | Path, mask_suffix: str = "_mask", recursive: bool = True,
                        mapping: Mapping[str, int] | None = None, overwrite: bool = False,
                        only_preview: bool = False, progress: ProgressFn | None = None,
                        cancel: CancelFn | None = None, status: str = "annotated",
                        protect_annotated: bool = False, history_kind: str = "pair_masks",
                        prediction_index: Mapping[str, Path] | None = None,
                        prob_dir: str | Path | None = None,
                        uncertainty_map: Mapping[str, float] | None = None) -> dict[str, Any]:
    """按规则把外部掩码目录批量配对到已有样本（按样本图像名或来源文件名匹配）。

    overwrite 允许覆盖已有掩码；protect_annotated 时人工标注（状态为已标注）的样本始终跳过。
    """
    mask_dir_p = Path(mask_dir)
    resolved_prob_dir = Path(prob_dir) if prob_dir is not None else (
        mask_dir_p.parent / "probs" if (mask_dir_p.parent / "probs").is_dir() else None
    )
    unc_map = (
        {str(k).lower(): float(v) for k, v in uncertainty_map.items() if v is not None}
        if uncertainty_map is not None
        else (_load_uncertainty_map(mask_dir_p) if status == "predicted" else {})
    )
    conflicts: list[str] = []
    index = prediction_index if prediction_index is not None else index_masks(mask_dir_p, mask_suffix, recursive, conflicts)
    matches: list[tuple[str, Path]] = []
    skipped = 0
    unmatched = 0
    for s in ds.samples:
        keys = [s.stem.lower()]
        if s.source and prediction_index is None:
            keys.append(Path(s.source).stem.lower())
        m = next((index[k] for k in keys if k in index), None)
        if m is None:
            unmatched += 1
            continue
        manual = s.has_annotation and s.status == "annotated"
        if (s.has_annotation and not overwrite) or (protect_annotated and manual):
            skipped += 1
            continue
        matches.append((s.id, m))
    report: dict[str, Any] = {
        "mask_dir": str(mask_dir), "matched": len(matches), "conflicts": conflicts,
        "skipped_annotated": skipped, "unmatched_samples": unmatched,
        "failed": [], "written": 0, "overwritten": 0, "overwritten_annotated": 0,
    }
    if only_preview:
        report["preview"] = [{"sample": sid, "mask": str(p)} for sid, p in matches[:500]]
        return report
    for i, (sid, path) in enumerate(matches):
        _check_cancel(cancel, pending=ds if report["written"] else None)
        if progress:
            progress(i, len(matches), path.name)
        sample = ds.sample(sid)
        had_mask = bool(sample.mask and ds.abs(sample.mask).is_file())
        was_annotated = sample.status == "annotated"
        prob_file = None
        unc = None
        if status == "predicted":
            stem_key = sample.stem.lower()
            src_stem = Path(sample.source).stem.lower() if sample.source else None
            unc = unc_map.get(stem_key, unc_map.get(src_stem) if src_stem else None)
            prob_file = _find_prob_file(resolved_prob_dir, sample.stem)
            if prob_file is None and sample.source:
                prob_file = _find_prob_file(resolved_prob_dir, Path(sample.source).stem)
        try:
            files = (_aligned_predictions(ds.abs(sample.image), path, prob_file)
                     if prediction_index is not None else nullcontext((path, prob_file)))
            with files as (mask_src, prob_src):
                unknown = ds.assign_mask_file(sample, mask_src, mapping, status=status)
                if not unknown and (unc is not None or prob_src is not None):
                    ds.set_prediction_metadata(sample, uncertainty=unc, prob_src=prob_src)
        except Exception as e:
            report["failed"].append({"file": str(path), "error": str(e)})
            continue
        if unknown:
            report["failed"].append({"file": str(path), "error": f"存在未映射的像素值: {sorted(unknown)}"})
            continue
        report["written"] += 1
        if had_mask:
            report["overwritten"] += 1
            if was_annotated:
                report["overwritten_annotated"] += 1
    ds.add_history(history_kind, f"{mask_dir}；写入 {report['written']}，失败 {len(report['failed'])}")
    ds.save()
    report["report_path"] = str(ds.write_report("pair" if history_kind == "pair_masks" else history_kind, report))
    return report


def _prediction_files(mask_dir: str | Path, suffix: str, images: Iterable[str | Path],
                      cancel: CancelFn | None) -> tuple[dict[str, Path], list[LabelClass]]:
    """Read only the selected batch, even when an output folder was reused."""
    files = index_masks(Path(mask_dir), suffix, recursive=True)
    selected = {}
    classes = None
    for image in images:
        _check_cancel(cancel)
        stem = Path(image).stem.lower()
        if stem not in files:
            continue
        if stem in selected:
            raise DatasetProtectedError(f"预测图像主名重复: {stem}")
        expected = Path(mask_dir) / f"{Path(image).stem}{suffix}.png"
        path = expected if expected.is_file() else files[stem]
        labels = mask_io.read_mask_classes(path)
        if classes is not None and classes != labels:
            raise DatasetProtectedError("预测掩码的类别表不一致，请检查输出目录。")
        classes = labels
        selected[stem] = path
    return selected, classes or []


def _prediction_mapping(ds: Dataset, classes: list[LabelClass]) -> dict[str, int]:
    if ds.meta.task_type != "semantic":
        raise DatasetProtectedError("实例数据集不能写入语义掩码。")
    if classes:
        expected = {c.id: c.name for c in ds.meta.foreground_classes}
        actual = {c.id: c.name for c in classes}
        if actual != expected or len(actual) != len(classes):
            raise DatasetProtectedError("预测与数据集的类别编号或名称不一致，请另存为新数据集。")
        return {"0": 0, **{str(i): i for i in actual}}
    if not ds.is_binary_semantic:
        raise DatasetProtectedError("二值预测无法写回多类别数据集，请另存为新数据集。")
    fg = ds.binary_foreground_class()
    return {"0": BACKGROUND_ID, "1": fg.id, "255": fg.id}


def write_back_predictions(ds: Dataset, mask_dir: str | Path, mask_suffix: str = "_mask",
                           info: str = "", progress: ProgressFn | None = None,
                           cancel: CancelFn | None = None,
                           images: Iterable[str | Path] | None = None,
                           *, protect_annotated: bool = False,
                           prob_dir: str | Path | None = None,
                           uncertainty_map: Mapping[str, float] | None = None) -> dict[str, Any]:
    """将本批次预测写回原掩码路径。protect_annotated=False 时允许覆盖人工标注（用于迭代修正粗糙标注）。"""
    if images is None:
        images = [s.image for s in ds.samples]
    files, classes = _prediction_files(mask_dir, mask_suffix, images, cancel)
    mapping = _prediction_mapping(ds, classes)
    report = pair_masks_from_dir(
        ds, mask_dir, mask_suffix, recursive=True, mapping=mapping, overwrite=True,
        protect_annotated=protect_annotated,
        progress=progress, cancel=cancel, status="predicted",
        history_kind="predict", prediction_index=files,
        prob_dir=prob_dir, uncertainty_map=uncertainty_map,
    )
    if info:
        report["info"] = info
    return report


def predictions_to_dataset(store: DatasetStore, images: Iterable[Path], mask_dir: str | Path, name: str,
                           mask_suffix: str = "_mask", provenance: dict[str, Any] | None = None,
                           progress: ProgressFn | None = None, cancel: CancelFn | None = None,
                           splits: Mapping[str, str | None] | None = None,
                           *, prob_dir: str | Path | None = None,
                           uncertainty_map: Mapping[str, float] | None = None) -> tuple[Dataset, dict[str, Any]]:
    """用原图与分割结果新建语义数据集，沿用预测类别，状态为预测。

    splits 为原图路径 → 划分，用于沿用源数据集的 train/val/test。
    """
    images = list(images)
    prov = {"kind": "predict", "time": now_iso()}
    prov.update(provenance or {})
    _check_cancel(cancel)
    files, classes = _prediction_files(mask_dir, mask_suffix, images, cancel)
    ds = store.create(name, task_type="semantic", classes=classes or None, provenance=prov)
    n = len(images)

    def step(offset: int):
        if progress is None:
            return None
        return lambda i, total, msg: progress(offset + i, 2 * n, msg)

    add_images(ds, images, progress=step(0), cancel=cancel, splits=splits)
    report = pair_masks_from_dir(
        ds, mask_dir, mask_suffix, recursive=True, mapping=_prediction_mapping(ds, classes), overwrite=True,
        prediction_index=files,
        progress=step(n), cancel=cancel, status="predicted", history_kind="predict",
        prob_dir=prob_dir, uncertainty_map=uncertainty_map,
    )
    return ds, report
