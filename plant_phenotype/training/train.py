# -*- coding: utf-8 -*-
"""训练入口：支持 CLI 与进程内 run_training(config_path, data_root, save_dir, line_callback)。"""
from __future__ import annotations

import math
import argparse
import logging
import sys
import warnings
from itertools import islice
from pathlib import Path
from typing import Tuple, Optional, Callable

warnings.filterwarnings("ignore", message=".*Error fetching version.*")
warnings.filterwarnings("ignore", message=".*version info.*")
warnings.filterwarnings("ignore", message=".*Argument.*not valid for transform.*")

import albumentations as A
import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.nn.functional as F
from albumentations.pytorch import ToTensorV2
from torch.utils.data import DataLoader, random_split, WeightedRandomSampler
from tqdm import tqdm
import yaml

from plant_phenotype.datasets.pairing import SPLIT_ALIASES
from plant_phenotype.datasets.training_source import (
    dataset_tile_size,
    semantic_training_entries,
    describe_splits,
    is_dataset_dir,
)
from plant_phenotype.image_io import DEFAULT_IMAGE_EXTENSIONS, normalize_extensions
from .dataset import MaskEncoding, RootSegDataset
from .losses import build_criterion
from .metrics import SegmentationMetrics, dice_coef, iou_score, class_counts, foreground_scores
from plant_phenotype.models.build_model import build_model_from_config
from plant_phenotype.models.outputs import segmentation_logits

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
LEGACY_MEAN = (0.5, 0.5, 0.5)
LEGACY_STD = (0.5, 0.5, 0.5)


def set_seed(seed: int = 42) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cudnn.deterministic = False
    cudnn.benchmark = True


def _training_patch_size(cfg: dict, log: Callable[[str], None]) -> tuple[int, int]:
    requested = cfg["train"].get("patch_size", (512, 512))
    height, width = (requested, requested) if isinstance(requested, int) else requested
    root = cfg.get("data", {}).get("root_dir")
    tile = dataset_tile_size(root) if root else None
    if tile is None:
        return height, width
    # Keep the original scale of small tiles. Align to the stride of the encoders
    # and keep at least two feature cells per side at a downsampling factor of 32.
    limit = max(64, (tile + 31) // 32 * 32)
    size = min(height, limit), min(width, limit)
    if size != (height, width):
        log(f"切块边长 {tile} 像素，本次训练和验证尺寸从 {height}×{width} 调整为 {size[0]}×{size[1]}。")
    return size


def _resolve_normalize(cfg: dict) -> str:
    mode = str(cfg.get("data", {}).get("normalize", "legacy") or "legacy").lower().strip()
    if mode == "auto":
        model_cfg = cfg.get("model", {}) or {}
        name = str(model_cfg.get("name", "")).lower()
        weights = model_cfg.get("encoder_weights")
        if weights == "imagenet" and name not in ("mobile_sam", "mobilesam", "dinov3_mlp"):
            return "imagenet"
        return "legacy"
    return "imagenet" if mode == "imagenet" else "legacy"


def _normalize_transform(normalize: str = "legacy") -> A.Normalize:
    if normalize == "imagenet":
        return A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    return A.Normalize(mean=LEGACY_MEAN, std=LEGACY_STD)


def build_transforms(
    patch_size: Tuple[int, int],
    enable_augmentation: bool = True,
    *,
    normalize: str = "legacy",
) -> Tuple[A.Compose, A.Compose]:
    height, width = patch_size

    def pad():
        # Mixed-size folders can contain images smaller than the target on just one side.
        return A.PadIfNeeded(min_height=height, min_width=width, border_mode=0)

    def norm():
        return _normalize_transform(normalize)

    train_ops = [pad(), A.RandomCrop(height=height, width=width)]
    if enable_augmentation:
        train_ops.extend([A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.5)])
        if height == width:
            train_ops.append(A.RandomRotate90(p=0.5))
        train_ops.extend([
            A.Affine(translate_percent={"x": (-0.0625, 0.0625), "y": (-0.0625, 0.0625)}, scale=(0.9, 1.1), rotate=(-15, 15), p=0.5),
            A.ElasticTransform(alpha=50, sigma=10, p=0.3),
            A.RandomBrightnessContrast(p=0.5), A.GaussNoise(p=0.3),
        ])
    train_tf = A.Compose([*train_ops, norm(), ToTensorV2()])
    # Pad first to avoid enlarging small images, then fit large images and center them.
    val_tf = A.Compose([
        pad(), A.LongestMaxSize(max_size_hw=(height, width)), pad(), norm(), ToTensorV2(),
    ])
    return train_tf, val_tf


def build_strong_train_transform(
    patch_size: Tuple[int, int],
    *,
    normalize: str = "legacy",
) -> A.Compose:
    """强数据增强：用于伪标签样本的一致性正则，避免模型死记硬背自身预测。"""
    height, width = patch_size
    ops = [
        A.PadIfNeeded(min_height=height, min_width=width, border_mode=0),
        A.RandomCrop(height=height, width=width),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
    ]
    if height == width:
        ops.append(A.RandomRotate90(p=0.5))
    ops.extend([
        A.Affine(translate_percent={"x": (-0.08, 0.08), "y": (-0.08, 0.08)}, scale=(0.85, 1.15), rotate=(-25, 25), p=0.6),
        A.ElasticTransform(alpha=60, sigma=12, p=0.4),
        A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.7),
        A.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.05, p=0.5),
        A.GaussianBlur(blur_limit=(3, 5), p=0.3),
        A.GaussNoise(p=0.4),
        _normalize_transform(normalize),
        ToTensorV2(),
    ])
    return A.Compose(ops)


def build_val_native_transform(
    patch_size: Tuple[int, int],
    *,
    normalize: str = "legacy",
) -> A.Compose:
    """原尺度验证变换：仅在图像小于 patch_size 时补齐，不缩小高分辨率根系原图。"""
    height, width = patch_size
    return A.Compose([
        A.PadIfNeeded(min_height=height, min_width=width, border_mode=0),
        _normalize_transform(normalize),
        ToTensorV2(),
    ])


def _split_subdir(root: Path, split: str) -> Optional[Path]:
    """自定义数据目录下的 train / val 子目录（支持 training、valid、validation 等别名）。"""
    if not root.is_dir():
        return None
    return next(
        (d for d in sorted(root.iterdir()) if d.is_dir() and SPLIT_ALIASES.get(d.name.lower()) == split),
        None,
    )


def frozen_data(root, splits):
    from plant_phenotype.datasets.schema import LabelClass
    from plant_phenotype.datasets.training_source import TrainingEntry

    encoding = MaskEncoding([LabelClass.from_dict(c) for c in splits["classes"]],
                            legacy_255=splits.get("legacy_255", False), rgb=splits.get("rgb", False))
    root = Path(root).resolve()
    groups = {key: [TrainingEntry(str(root / img), str(root / mask)) for img, mask in splits[key]]
              for key in ("train", "val", "test")}
    return encoding, groups


class _AutoSampler:
    """Draw the same padded sample order regardless of microbatch size or resume offset."""

    def __init__(self, size, effective, weights=None):
        self.size = size
        self.count = math.ceil(size / effective) * effective
        self.weights = torch.as_tensor(weights, dtype=torch.double) if weights is not None else None
        self.epoch = 1
        self.skip = 0

    def __len__(self):
        return self.count - self.skip

    def __iter__(self):
        rng = torch.Generator().manual_seed(42 + self.epoch)
        if self.weights is not None:
            indices = torch.multinomial(self.weights, self.count, replacement=True, generator=rng).tolist()
        else:
            indices = []
            while len(indices) < self.count:
                indices.extend(torch.randperm(self.size, generator=rng).tolist())
        return iter(indices[self.skip:self.count])


def build_dataloaders(cfg, train_tf, val_tf, *, strong_train_tf=None, val_batch_size=None, splits=None):
    data_cfg = cfg["data"]
    train_cfg = cfg["train"]
    loss_cfg = cfg.get("loss", {}) or {}
    root_dir = data_cfg.get("root_dir") or "./workspace/datasets/data"
    images_dir = data_cfg.get("images_dir", "")
    masks_dir = data_cfg.get("masks_dir", "")
    mask_suffix = data_cfg.get("mask_suffix", "_mask")
    mask_ext = data_cfg.get("mask_ext", ".png")
    # 支持多种图像格式：配置里可写 image_extensions: [.png, .jpg, .tif, ...] 或仅 image_ext: .tif
    image_extensions_cfg = data_cfg.get("image_extensions")
    if image_extensions_cfg is not None:
        image_extensions = normalize_extensions(image_extensions_cfg)
    else:
        image_ext = data_cfg.get("image_ext")
        image_extensions = normalize_extensions(image_ext) if image_ext else DEFAULT_IMAGE_EXTENSIONS
    common = dict(
        images_dir=images_dir, masks_dir=masks_dir,
        image_ext=image_extensions[0] if image_extensions else ".png",
        image_extensions=image_extensions,
        mask_ext=mask_ext, mask_suffix=mask_suffix,
    )
    # 已有划分时：训练集（数据集中的未划分样本也并入）用于训练，验证集用于验证，测试集不参与；
    # 没有验证集时再按 train_val_split 从训练样本中随机划出
    entries = val_entries = None
    train_root, val_root = root_dir, None
    include_predicted = bool(data_cfg.get("include_predicted", False))
    if splits is not None:
        common["encoding"], groups = frozen_data(root_dir, splits)
        entries, val_entries = groups["train"], groups["val"]
        if not entries or not val_entries:
            raise ValueError("Frozen train and validation sets must both contain samples")
    elif is_dataset_dir(root_dir):
        entry_groups, classes = semantic_training_entries(root_dir, include_predicted=include_predicted)
        common["encoding"] = MaskEncoding(classes)
        pair_groups = {k: [e.pair for e in v] for k, v in entry_groups.items()}
        logging.info(f"从数据集索引读取已标注样本: {root_dir}；{describe_splits(pair_groups)}")
        entries = entry_groups["train"] + entry_groups[""]
        val_entries = entry_groups["val"] or None
        if not entries:
            raise RuntimeError("数据集中没有训练集或未划分的已标注样本（验证集、测试集样本不用于训练）")
    else:
        train_dir = _split_subdir(Path(root_dir), "train")
        if train_dir is not None:
            val_dir = _split_subdir(Path(root_dir), "val")
            train_root, val_root = str(train_dir), (str(val_dir) if val_dir else None)
            logging.info(f"数据目录按划分组织：训练 {train_dir}，验证 {val_dir or '（无，将随机划出）'}")
    dataset = RootSegDataset(root_dir=train_root, **common, transform=None, entries=entries)
    if entries is None:
        sources = [dataset]
        if val_root is not None:
            sources.append(RootSegDataset(root_dir=val_root, **common))
        common["encoding"] = MaskEncoding.from_masks(path for source in sources for path in source.mask_paths())
    encoding = common["encoding"]
    model_cfg = cfg.setdefault("model", {})
    model_cfg["classes"] = encoding.channels
    model_cfg["label_classes"] = [c.to_dict() for c in encoding.classes]
    if val_entries is not None or val_root is not None:
        train_sel = dict(root_dir=train_root, entries=entries) if entries is not None \
            else dict(root_dir=train_root, file_list=dataset.image_files)
        val_sel = dict(root_dir=root_dir, entries=val_entries) if val_entries is not None else dict(root_dir=val_root)
    else:
        if entries is not None:
            # 优先仅从已标注样本划出验证集，避免预测样本污染验证指标
            annotated_idx = [i for i, e in enumerate(entries) if e.status == "annotated"]
            pool_idx = annotated_idx if len(annotated_idx) >= 2 else list(range(len(entries)))
            n_pool = len(pool_idx)
            n_val = max(1, n_pool - max(1, min(n_pool - 1, int(n_pool * data_cfg.get("train_val_split", 0.8)))))
            perm = torch.randperm(n_pool).tolist()
            val_indices = {pool_idx[i] for i in perm[:n_val]}
            train_sel = dict(root_dir=train_root, entries=[e for i, e in enumerate(entries) if i not in val_indices])
            val_sel = dict(root_dir=train_root, entries=[e for i, e in enumerate(entries) if i in val_indices])
        else:
            n_total = len(dataset)
            n_train = max(1, min(n_total - 1, int(n_total * data_cfg.get("train_val_split", 0.8))))
            n_val = n_total - n_train
            train_subset, val_subset = random_split(dataset, [n_train, n_val])
            train_sel = dict(root_dir=train_root, file_list=[dataset.image_files[i] for i in train_subset.indices])
            val_sel = dict(root_dir=train_root, file_list=[dataset.image_files[i] for i in val_subset.indices])
    use_weight_mask = bool(loss_cfg.get("use_weight_mask", False))
    foreground_weight = float(loss_cfg.get("foreground_weight", 3.0))
    oversample_fg = float(train_cfg.get("oversample_foreground", 1.0))
    undersample_bg = float(train_cfg.get("undersample_background", 1.0))
    patch_cfg = train_cfg.get("patch_size", (512, 512))
    crop_size = (int(patch_cfg), int(patch_cfg)) if isinstance(patch_cfg, int) else (int(patch_cfg[0]), int(patch_cfg[1]))
    fg_crop_prob = float(train_cfg.get("foreground_crop_prob", 0.5)) if train_tf is not None else 0.0
    pseudo_high = float(loss_cfg.get("pseudo_high_thresh", 0.9))
    pseudo_low = float(loss_cfg.get("pseudo_low_thresh", 0.1))
    pseudo_loss_weight = float(loss_cfg.get("pseudo_loss_weight", 0.5))
    boundary_ignore_width = int(loss_cfg.get("boundary_ignore_width", 0))
    train_dataset = RootSegDataset(
        **common, **train_sel,
        transform=train_tf,
        strong_transform=strong_train_tf,
        return_weight_mask=use_weight_mask,
        foreground_weight=foreground_weight,
        crop_size=crop_size if fg_crop_prob > 0 else None,
        foreground_crop_prob=fg_crop_prob,
        pseudo_high_thresh=pseudo_high,
        pseudo_low_thresh=pseudo_low,
        pseudo_loss_weight=pseudo_loss_weight,
        boundary_ignore_width=boundary_ignore_width,
    )
    val_dataset = RootSegDataset(
        **common, **val_sel, transform=val_tf,
        return_weight_mask=use_weight_mask and encoding.channels > 1,
        foreground_weight=foreground_weight,
    )
    logging.info(f"训练样本 {len(train_dataset)} 个，验证样本 {len(val_dataset)} 个")
    batch_size = train_cfg["batch_size"]
    num_workers = train_cfg.get("num_workers", 4)

    # 8.1: num_workers 安全回退——Windows 或配置为 0 时强制单进程
    if num_workers == 0 or sys.platform == "win32":
        num_workers = 0
        logging.info("DataLoader num_workers 已设为 0（单进程模式）")
    else:
        logging.info(f"DataLoader num_workers={num_workers}")

    # 8.2: batch_size 自动调整——数据集样本数不足时缩小 batch_size
    if len(train_dataset) < batch_size:
        logging.warning(
            f"训练集样本数 ({len(train_dataset)}) 小于 batch_size ({batch_size})，"
            f"已自动将 batch_size 调整为 {len(train_dataset)}"
        )
        batch_size = len(train_dataset)

    # 8.5: pin_memory 自动修正——非 CUDA 设备时关闭 pin_memory
    pin_memory = True
    if pin_memory and not torch.cuda.is_available():
        logging.warning("当前设备不支持 CUDA，已自动将 pin_memory 设为 False")
        pin_memory = False

    n_train_samples = len(train_dataset)
    pseudo_max_ratio = train_cfg.get("pseudo_max_ratio", 1.0)
    needs_weighted = (
        oversample_fg > 1.0
        or undersample_bg < 1.0
        or train_dataset.has_predicted_samples
    )
    # 少样本场景不轻易 drop_last 丢弃珍贵标注；若末尾余 1 个样本则补齐整批避免 BatchNorm 报错
    few_shot_small = n_train_samples < batch_size * 4
    drop_last = (n_train_samples >= batch_size * 4) and (n_train_samples > batch_size)
    sampler = None
    shuffle = True
    effective = train_cfg.get("effective_batch_size") if "auto_round" in train_cfg else None
    if effective:
        if effective % batch_size:
            raise ValueError("物理 batch 必须整除有效 batch。")
        weights = train_dataset.get_sample_weights(oversample_fg, undersample_bg) if needs_weighted else None
        sampler = _AutoSampler(n_train_samples, effective, weights)
        shuffle = drop_last = False
    elif needs_weighted or (few_shot_small and batch_size > 1 and n_train_samples % batch_size == 1):
        weights = train_dataset.get_sample_weights(
            oversample_foreground=max(1e-6, oversample_fg),
            undersample_background=max(1e-6, undersample_bg),
            pseudo_max_ratio=float(pseudo_max_ratio) if pseudo_max_ratio is not None else None,
        )
        num_samples = len(weights)
        if (few_shot_small or splits is not None) and batch_size > 1 and num_samples % batch_size == 1:
            num_samples = ((num_samples + batch_size - 1) // batch_size) * batch_size
        sampler = WeightedRandomSampler(weights=weights, num_samples=num_samples, replacement=True)
        shuffle = False
        drop_last = False
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=shuffle, sampler=sampler,
                              num_workers=num_workers, pin_memory=pin_memory, drop_last=drop_last,
                              persistent_workers=bool(effective and num_workers))
    eff_val_bs = val_batch_size if val_batch_size is not None else batch_size
    val_loader = DataLoader(val_dataset, batch_size=eff_val_bs, shuffle=False, num_workers=0 if effective else num_workers,
                            pin_memory=pin_memory, drop_last=False)
    return train_loader, val_loader


def _build_param_groups(model, lr: float, weight_decay: float, encoder_lr_scale: float):
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise RuntimeError("没有可训练参数，请检查 freeze_encoder_stages")
    encoder = getattr(model, "encoder", None)
    if encoder is None or encoder_lr_scale == 1.0:
        return [{"params": trainable, "lr": lr, "weight_decay": weight_decay}]
    enc_ids = {id(p) for p in encoder.parameters() if p.requires_grad}
    dec_params = [p for p in trainable if id(p) not in enc_ids]
    enc_params = [p for p in trainable if id(p) in enc_ids]
    groups = []
    if dec_params:
        groups.append({"params": dec_params, "lr": lr, "weight_decay": weight_decay})
    if enc_params:
        groups.append({"params": enc_params, "lr": lr * encoder_lr_scale, "weight_decay": weight_decay})
    return groups


def build_optimizer_scheduler(model, cfg, n_iterations: int, n_epochs: int, *, finetune: bool = False):
    train_cfg = cfg["train"]
    lr = float(train_cfg["lr"])
    weight_decay = float(train_cfg.get("weight_decay", 1e-4))
    default_enc_scale = 0.1 if finetune else 1.0
    encoder_lr_scale = float(train_cfg.get("encoder_lr_scale", default_enc_scale))
    param_groups = _build_param_groups(model, lr, weight_decay, encoder_lr_scale)
    optimizer = torch.optim.AdamW(param_groups, lr=lr, weight_decay=weight_decay)

    schedule_type = train_cfg.get("lr_schedule", "poly")
    default_warmup = min(5, max(1, n_epochs // 10)) if (finetune and n_epochs > 1) else 0
    warmup_epochs = max(0, int(train_cfg.get("warmup_epochs", default_warmup)))
    iters_per_epoch = train_cfg.get("updates_per_epoch", max(1, n_iterations // max(1, n_epochs)))
    warmup_iters = min(warmup_epochs * iters_per_epoch, max(0, n_iterations - 1))

    if schedule_type == "cosine" and "cycle_start" in train_cfg:
        # Global step counter persists across rounds. Each new round starts a fresh cosine cycle.
        offset = train_cfg.get("cycle_start_step", train_cfg["cycle_start"] * iters_per_epoch)
        length = max(1, n_iterations - offset)
        warm = min(warmup_iters, length - 1)

        def cycle(step):
            step = max(0, step - offset)
            if step < warm:
                return 0.1 + 0.9 * step / warm
            return 0.5 * (1 + math.cos(math.pi * min(1., (step - warm) / (length - warm))))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=cycle)
    elif schedule_type == "poly":
        power = float(train_cfg.get("poly_power", 0.9))
        if warmup_iters > 0:
            def _poly_warmup(it: int) -> float:
                if it < warmup_iters:
                    return 0.1 + 0.9 * (it / float(warmup_iters))
                decay_total = max(1, n_iterations - warmup_iters)
                progress = min(1.0, (it - warmup_iters) / float(decay_total))
                return (1.0 - progress) ** power
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_poly_warmup)
        else:
            scheduler = torch.optim.lr_scheduler.LambdaLR(
                optimizer, lr_lambda=lambda it: (1 - it / float(max(1, n_iterations))) ** power
            )
    elif schedule_type == "cosine":
        if warmup_iters > 0:
            def _cos_warmup(it: int) -> float:
                if it < warmup_iters:
                    return 0.1 + 0.9 * (it / float(warmup_iters))
                decay_total = max(1, n_iterations - warmup_iters)
                progress = min(1.0, (it - warmup_iters) / float(decay_total))
                return 0.5 * (1.0 + math.cos(math.pi * progress))
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_cos_warmup)
        else:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_iterations)
    elif schedule_type == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=train_cfg.get("step_size", 30), gamma=train_cfg.get("step_gamma", 0.1))
    elif schedule_type == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=train_cfg.get("plateau_factor", 0.5),
            patience=train_cfg.get("plateau_patience", 10),
        )
    else:
        scheduler = None
    return optimizer, scheduler


def _step_scheduler(scheduler, val_dice: float, batches_per_epoch: int) -> None:
    """Preserve the existing epoch-end stepping convention for every schedule."""
    if scheduler is None:
        return
    if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
        scheduler.step(val_dice)
    elif isinstance(scheduler, torch.optim.lr_scheduler.StepLR):
        scheduler.step()
    else:
        for _ in range(batches_per_epoch):
            scheduler.step()


def _restore_scheduler_state(scheduler, checkpoint: dict, batches_per_epoch: int,
                             log: Callable[[str], None] = logging.warning) -> None:
    """Restore after loading the optimizer, including pre-scheduler checkpoints."""
    if scheduler is None:
        return
    state = checkpoint.get("scheduler_state")
    if state is not None:
        scheduler.load_state_dict(state)
        return

    completed_epochs = int(checkpoint.get("epoch", 0))
    if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
        scheduler.last_epoch = completed_epochs
        if "best_dice" in checkpoint:
            scheduler.best = float(checkpoint["best_dice"])
        log("  旧 checkpoint 缺少 scheduler 状态：保留学习率和最佳 Dice，"
            "Plateau 的等待轮次及冷却计数从 0 开始，无法精确恢复历史调度")
    else:
        steps = completed_epochs if isinstance(scheduler, torch.optim.lr_scheduler.StepLR) \
            else completed_epochs * batches_per_epoch
        # The optimizer already holds the LR *after* this epoch's scheduler
        # steps. Move only the counters; replaying steps would decay it twice.
        scheduler.last_epoch = steps
        scheduler._step_count = steps + 1
        scheduler.base_lrs = [group.get("initial_lr", base_lr) for group, base_lr in
                              zip(scheduler.optimizer.param_groups, scheduler.base_lrs)]
        log(f"  旧 checkpoint 缺少 scheduler 状态，按已完成 {completed_epochs} 轮恢复至调度步 {steps}")
    scheduler._last_lr = [group["lr"] for group in scheduler.optimizer.param_groups]


def train_one_epoch(model, loader, criterion, optimizer, device, scaler, max_grad_norm: float, log_interval: int,
                    epoch: int, total_epochs: int, use_weight_mask: bool = False, step_scheduler=None, check_cancel=None,
                    accumulation_steps=1, batch_count=None):
    model.train()
    running_loss = 0.0
    batch_count = len(loader) if batch_count is None else batch_count
    pbar = tqdm(enumerate(loader), total=batch_count, desc=f"Train {epoch}/{total_epochs}",
                disable=check_cancel is not None)
    for step, batch in pbar:
        if check_cancel:
            check_cancel()
        if use_weight_mask and len(batch) == 3:
            images, masks, weight_masks = batch
            weight_masks = weight_masks.to(device, non_blocking=True)
        else:
            images, masks = batch[:2]
            weight_masks = None
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        if step % accumulation_steps == 0:
            optimizer.zero_grad(set_to_none=True)
            group_size = min(accumulation_steps, batch_count - step)
            invalid = False
        with torch.amp.autocast("cuda", enabled=scaler is not None and scaler.is_enabled()):
            logits = model(images)
            loss = criterion(logits, masks, weight_masks)
        if not torch.isfinite(loss).all():
            invalid = True
        if invalid:
            continue
        running_loss += loss.item()
        scaled_loss = loss / group_size if group_size > 1 else loss
        if scaler is not None:
            scaler.scale(scaled_loss).backward()
        else:
            scaled_loss.backward()
        if (step + 1) % accumulation_steps and step + 1 < batch_count:
            continue
        updated = True
        if scaler is not None:
            if max_grad_norm and max_grad_norm > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            scale = scaler.get_scale() if step_scheduler is not None else None
            scaler.step(optimizer)
            scaler.update()
            # AMP reduces the scale when it skips a step due to nonfinite gradients.
            if scale is not None:
                updated = scaler.get_scale() >= scale
        else:
            if max_grad_norm and max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
        if step_scheduler is not None and updated:
            step_scheduler.step()
        if (step + 1) % log_interval == 0:
            pbar.set_postfix(loss=running_loss / (step + 1))
    return running_loss / batch_count


def _training_chunks(loader, start_epoch, end_epoch, train_cfg, start_step, accumulation):
    """Stop at validation boundaries even when one epoch spans many checks."""
    if "auto_round" not in train_cfg or "auto_end_step" not in train_cfg:
        for epoch in range(start_epoch, end_epoch + 1):
            yield epoch, epoch, loader, len(loader), True
        return
    effective = train_cfg["effective_batch_size"]
    steps_per_epoch = loader.sampler.count // effective
    interval = train_cfg["validation_steps"]
    offset, end = train_cfg["cycle_start_step"], train_cfg["auto_end_step"]
    step = start_step
    while step < end:
        epoch = step // steps_per_epoch + 1
        loader.sampler.epoch = epoch
        loader.sampler.skip = (step % steps_per_epoch) * effective
        batches = iter(loader)
        epoch_end = min(end, epoch * steps_per_epoch)
        while step < epoch_end:
            next_check = step + interval - (step - offset) % interval
            stop = min(next_check, epoch_end)
            count = (stop - step) * accumulation
            yield epoch, stop, islice(batches, count), count, stop in (next_check, end)
            step = stop


def _sliding_window_forward_tensor(
    model,
    images: torch.Tensor,
    patch_size: Tuple[int, int],
    overlap: float = 0.25,
    check_cancel=None,
) -> torch.Tensor:
    """验证阶段原尺度重叠滑窗前向推理，避免高分辨率根系图像缩放失真。"""
    n, _, h, w = images.shape
    ph, pw = int(patch_size[0]), int(patch_size[1])
    stride_h = max(1, int(round(ph * (1.0 - overlap))))
    stride_w = max(1, int(round(pw * (1.0 - overlap))))
    ys = list(range(0, max(1, h - ph + 1), stride_h))
    if ys[-1] != max(0, h - ph):
        ys.append(max(0, h - ph))
    xs = list(range(0, max(1, w - pw + 1), stride_w))
    if xs[-1] != max(0, w - pw):
        xs.append(max(0, w - pw))
    t_h = torch.linspace(0.0, math.pi, ph, device=images.device, dtype=torch.float32)
    t_w = torch.linspace(0.0, math.pi, pw, device=images.device, dtype=torch.float32)
    win = (0.05 + 0.95 * (torch.sin(t_h) ** 2))[:, None] * (0.05 + 0.95 * (torch.sin(t_w) ** 2))[None, :]
    win = win.view(1, 1, ph, pw)
    acc = None
    weight_acc = torch.zeros((1, 1, h, w), device=images.device, dtype=torch.float32)
    for y in ys:
        for x in xs:
            if check_cancel:
                check_cancel()
            tile = images[:, :, y:y + ph, x:x + pw]
            logits_tile = segmentation_logits(model(tile)).float()
            if acc is None:
                acc = torch.zeros((n, logits_tile.shape[1], h, w), device=images.device, dtype=torch.float32)
            acc[:, :, y:y + ph, x:x + pw] += logits_tile * win
            weight_acc[:, :, y:y + ph, x:x + pw] += win
    assert acc is not None
    return acc / weight_acc.clamp_min(1e-6)


@torch.no_grad()
def validate(
    model,
    loader,
    criterion,
    device,
    use_weight_mask: bool = False,
    *,
    patch_size: Optional[Tuple[int, int]] = None,
    overlap: float = 0.25,
    metrics=None, check_cancel=None,
):
    model.eval()
    if len(loader) == 0:
        return 0.0, 0.0, 0.0
    val_loss = 0.0
    dices, ious = [], []
    counts = None
    for batch in tqdm(loader, desc="Val", total=len(loader), disable=check_cancel is not None):
        if check_cancel:
            check_cancel()
        if use_weight_mask and len(batch) == 3:
            images, masks, weight_masks = batch
            weight_masks = weight_masks.to(device, non_blocking=True)
        else:
            images, masks = batch[:2]
            weight_masks = None
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        if patch_size is not None and (images.shape[-2] > patch_size[0] or images.shape[-1] > patch_size[1]):
            outputs = _sliding_window_forward_tensor(model, images, patch_size, overlap=overlap,
                                                     check_cancel=check_cancel)
        else:
            outputs = model(images)
        val_loss += criterion(outputs, masks, weight_masks).item()
        logits = segmentation_logits(outputs)
        if metrics is not None:
            metrics.update(logits, masks)
            if metrics.postprocess_scores:
                continue
        if logits.shape[1] > 1:
            batch_counts = class_counts(logits, masks)
            counts = batch_counts if counts is None else counts + batch_counts
        else:
            dices.append(dice_coef(logits, masks))
            ious.append(iou_score(logits, masks))
    val_loss /= len(loader)
    if metrics is not None and metrics.postprocess_scores:
        scores = metrics.scores()
        return val_loss, scores["dice"], scores["iou"]
    if counts is not None:
        return val_loss, *foreground_scores(counts)
    return val_loss, float(np.mean(dices)), float(np.mean(ious))


def _check_checkpoint_classes(previous, channels, labels):
    def signature(classes):
        return [(c["id"], c["name"]) for c in classes]

    if previous and (previous.get("classes", 1) != channels or (
            channels > 1 and signature(previous.get("label_classes", [])) != signature(labels))):
        raise ValueError("继续训练的权重与当前数据集类别不匹配，请检查类别编号与名称。")


def _save_checkpoint(data, path):
    temporary = path.with_suffix(".tmp")
    torch.save(data, temporary)
    temporary.replace(path)


def _run_training_impl(
    cfg: dict,
    line_callback: Optional[Callable[[str], None]] = None,
    use_cpu: bool = False,
    resume_from: Optional[str] = None,
    finetune: bool = False,
    *,
    event_callback=None,
    max_epochs_this_call=None,
    splits=None,
    check_cancel=None,
) -> None:
    def log(msg: str) -> None:
        if line_callback:
            line_callback(msg)
        else:
            print(msg)

    set_seed(42)
    if use_cpu:
        device = torch.device("cpu")
        log("使用 CPU 训练（已勾选仅使用 CPU）")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device.type == "cpu":
            log("未检测到 CUDA，将使用 CPU 训练（速度较慢属正常）")
    patch_size = _training_patch_size(cfg, log)
    normalize = _resolve_normalize(cfg)
    # Prediction uses the size and normalization recorded in the checkpoint. Leave the input YAML untouched.
    train_cfg = {**cfg["train"], "patch_size": list(patch_size)}
    data_cfg = {**cfg.get("data", {}), "normalize": normalize}
    cfg = {**cfg, "train": train_cfg, "data": data_cfg}
    model_cfg = cfg["model"]
    loss_cfg = cfg["loss"]
    enable_aug = train_cfg.get("enable_augmentation", True)
    val_mode = str(train_cfg.get("val_mode", "sliding_window") or "sliding_window").lower().strip()
    if normalize == "legacy":
        train_tf, val_tf = build_transforms(patch_size=patch_size, enable_augmentation=enable_aug)
    else:
        train_tf, val_tf = build_transforms(patch_size=patch_size, enable_augmentation=enable_aug, normalize=normalize)
    val_batch_size = None
    val_patch_size = None
    if val_mode != "resize" and val_tf is not None:
        val_tf = build_val_native_transform(patch_size=patch_size, normalize=normalize)
        val_batch_size = 1
        val_patch_size = patch_size
    strong_train_tf = (
        build_strong_train_transform(patch_size=patch_size, normalize=normalize)
        if enable_aug and bool(data_cfg.get("include_predicted", False))
        else None
    )
    continuing = bool(resume_from and Path(resume_from).is_file())
    if continuing:
        ckpt = torch.load(resume_from, map_location="cpu", weights_only=False)
        previous = ckpt.get("config", {}).get("model", {})
        # A renamed class must be reported even if all training masks now await review.
        root = data_cfg.get("root_dir")
        if previous and root and splits is None and is_dataset_dir(root):
            from plant_phenotype.datasets.store import DatasetStore
            path = Path(root).resolve()
            labels = DatasetStore(path.parent).load_from_path(path).meta.foreground_classes
            encoding = MaskEncoding(labels)
            _check_checkpoint_classes(previous, encoding.channels, [c.to_dict() for c in encoding.classes])
    if strong_train_tf is not None or val_batch_size is not None or splits is not None:
        train_loader, val_loader = build_dataloaders(
            cfg, train_tf, val_tf, strong_train_tf=strong_train_tf, val_batch_size=val_batch_size, splits=splits
        )
    else:
        train_loader, val_loader = build_dataloaders(cfg, train_tf, val_tf)
    channels = model_cfg.get("classes", 1)
    if channels > 1:
        labels = ", ".join(f"{c['id']} {c['name']}" for c in model_cfg["label_classes"])
        log(f"多类别语义分割，背景 0，前景类别 {labels}")

    name_lower = model_cfg.get("name", "").lower()
    if name_lower == "dinov3_mlp":
        try:
            import transformers  # noqa: F401
        except ImportError:
            log("Error: DINOv3 模型需要 'transformers'。请安装: pip install transformers")
            raise SystemExit(1)
    init_checkpoint = None
    if name_lower in ("mobile_sam", "mobilesam") and not continuing:
        init_checkpoint = model_cfg.get("checkpoint")
        if not init_checkpoint or not Path(str(init_checkpoint)).is_file():
            log("Error: 请在 model.checkpoint 填写官方 mobile_sam.pt 的路径（见 resources/configs/mobile_sam.yaml）")
            if "auto_round" in train_cfg:
                raise FileNotFoundError(str(init_checkpoint))
            raise SystemExit(1)
        init_checkpoint = str(init_checkpoint)

    model = build_model_from_config(model_cfg, checkpoint=init_checkpoint, initialize_encoder=not continuing).to(device)
    frozen_stages = [str(s) for s in (model_cfg.get("freeze_encoder_stages") or [])]
    if frozen_stages:
        frozen_n = sum(p.numel() for p in model.parameters() if not p.requires_grad)
        trainable_n = sum(p.numel() for p in model.parameters() if p.requires_grad)
        log(f"已冻结编码器阶段 {frozen_stages}（含 BN 运行统计，stem 仍可训练）：冻结 {frozen_n}，可训练 {trainable_n}")
    criterion = build_criterion(loss_cfg, device, num_classes=channels)
    total_epochs = train_cfg["epochs"]
    step_mode = "auto_round" in train_cfg and "auto_end_step" in train_cfg
    accumulation = train_cfg["effective_batch_size"] // train_loader.batch_size if step_mode else 1
    updates_per_epoch = len(train_loader) // accumulation
    if step_mode:
        train_cfg["updates_per_epoch"] = updates_per_epoch
    n_iterations = train_cfg["auto_end_step"] if step_mode else total_epochs * updates_per_epoch
    is_finetune = bool(finetune or train_cfg.get("finetune", False))
    optimizer, scheduler = build_optimizer_scheduler(model, cfg, n_iterations, total_epochs, finetune=is_finetune)
    amp_flag = train_cfg.get("amp", True) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_flag)
    save_dir = Path(train_cfg.get("save_dir", "./workspace/runs/training"))
    save_dir.mkdir(parents=True, exist_ok=True)
    log_interval = train_cfg.get("log_interval", 10)
    max_grad_norm = train_cfg.get("max_grad_norm", 12.0)
    early_stop_patience = train_cfg.get("early_stop_patience", 20)
    enable_visualization = train_cfg.get("enable_visualization", True)
    monitor = train_cfg.get("monitor", "dice")
    if monitor not in ("dice", "cldice"):
        raise ValueError("train.monitor must be dice or cldice")
    auto = "auto_round" in train_cfg
    best_score = best_dice = patience_best = -1.0
    min_delta = float(train_cfg.get("min_delta", 0))
    per_batch = "cycle_start" in train_cfg
    stopped = False
    start_epoch = 1
    start_step = 0
    patience_counter = 0
    history = {"train_loss": [], "val_loss": [], "val_dice": [], "val_iou": [], "lr": []}

    if continuing:
        log(f"以微调模式加载权重: {resume_from}" if is_finetune else f"从 checkpoint 继续训练: {resume_from}")
        _check_checkpoint_classes(previous, channels, model_cfg.get("label_classes", []))
        state = ckpt.get("model_state") or ckpt.get("state_dict") or ckpt
        load_result = model.load_state_dict(state, strict=False)
        missing = getattr(load_result, "missing_keys", []) or []
        unexpected = getattr(load_result, "unexpected_keys", []) or []
        if missing:
            log(f"  加载时缺少的键（将随机初始化）: {len(missing)} 个")
        if unexpected:
            log(f"  加载时多余的键（已忽略）: {len(unexpected)} 个")
        if is_finetune:
            if auto:
                best_score = patience_best = ckpt["best_score"]
                best_dice = ckpt["best_dice"]
            log("  已重置轮次、优化器、学习率调度与最佳 Dice，从第 1 轮开始微调")
        elif "optimizer_state" in ckpt and "epoch" in ckpt:
            try:
                optimizer.load_state_dict(ckpt["optimizer_state"])
            except Exception as e:
                if auto:
                    raise
                log(f"  恢复优化器/轮次失败，仅使用模型权重: {e}")
            else:
                start_epoch = int(ckpt["epoch"]) + 1
                if step_mode:
                    start_step = int(ckpt["event"]["step"])
                best_dice = float(ckpt.get("best_dice", -1.0))
                if ckpt.get("monitor", "dice") == monitor:
                    best_score = float(ckpt.get("best_score", best_dice))
                    patience_best = ckpt.get("patience_best", best_score)
                    if auto:
                        patience_counter = ckpt.get("patience_counter", 0)
                        stopped = ckpt.get("stopped", False)
                _restore_scheduler_state(scheduler, ckpt, updates_per_epoch, log)
                if per_batch:
                    step = start_step if step_mode else (start_epoch - 1) * updates_per_epoch
                    scheduler.last_epoch = step
                    for group, base, fn in zip(optimizer.param_groups, scheduler.base_lrs, scheduler.lr_lambdas):
                        group["lr"] = base * fn(step)
                if ckpt.get("scaler_state") and scaler.is_enabled():
                    scaler.load_state_dict(ckpt["scaler_state"])
                log(f"  已恢复优化器、调度器与轮次，从 epoch {start_epoch} 继续，当前 best_dice={best_dice:.4f}")
        else:
            log("  checkpoint 无优化器/轮次，仅加载模型参数，从第 1 轮开始")
        del state, ckpt
    elif resume_from:
        log(f"警告: 继续训练路径不存在或不是文件，将从头训练: {resume_from}")

    train_needs_weights = bool(
        loss_cfg.get("use_weight_mask", False)
        or getattr(getattr(train_loader, "dataset", None), "needs_weight_mask", False)
    )
    val_overlap = float(train_cfg.get("val_overlap", 0.25))
    if auto:
        from plant_phenotype.segmentation.predict import advanced_prediction_options
        val_overlap = advanced_prediction_options(cfg)["overlap"]

    end = total_epochs if max_epochs_this_call is None else min(total_epochs, start_epoch + max_epochs_this_call - 1)
    interval_loss = interval_batches = 0
    for epoch, step, batches, count, should_validate in _training_chunks(
            train_loader, start_epoch, end, train_cfg, start_step, accumulation):
        if stopped:
            break
        if hasattr(criterion, "set_epoch"):
            criterion.set_epoch(epoch)
        current_lr = optimizer.param_groups[0]["lr"]
        chunk_loss = train_one_epoch(
            model, batches, criterion, optimizer, device, scaler,
            max_grad_norm, log_interval, epoch, total_epochs,
            use_weight_mask=train_needs_weights,
            step_scheduler=scheduler if per_batch else None, check_cancel=check_cancel,
            accumulation_steps=accumulation, batch_count=count,
        )
        interval_loss += chunk_loss * count
        interval_batches += count
        if not should_validate:
            continue
        train_loss = interval_loss / interval_batches
        interval_loss = interval_batches = 0
        if step_mode:
            optimizer.zero_grad(set_to_none=True)
        metrics = None
        if auto:
            metrics = SegmentationMetrics.from_config(cfg)
        elif monitor == "cldice" or event_callback:
            metrics = SegmentationMetrics(channels, cfg.get("predict", {}).get("remove_small_objects", 0),
                                          train_cfg.get("class_monitors"))
            metrics.postprocess_scores = auto
        val_loss, val_dice, val_iou = validate(
            model, val_loader, criterion, device, use_weight_mask=loss_cfg.get("use_weight_mask", False),
            patch_size=val_patch_size, overlap=val_overlap, metrics=metrics, check_cancel=check_cancel,
        )
        scores = metrics.scores() if metrics else {}
        cldice = scores.get("cldice")
        score = scores.get("primary", cldice if monitor == "cldice" else val_dice)
        secondary = scores.get("secondary", val_dice if monitor == "cldice" else val_iou)
        if not per_batch:
            _step_scheduler(scheduler, score, updates_per_epoch)
        event = dict(event="epoch", model=train_cfg.get("auto_model", name_lower),
                     round=train_cfg.get("auto_round"), epoch=epoch, train_loss=train_loss,
                     val_loss=val_loss, val_dice=val_dice, val_iou=val_iou, val_cldice=cldice,
                     monitor=monitor, primary=score, secondary=secondary, lr=current_lr)
        if step_mode:
            event["step"] = step
        for key in history:
            history[key].append(event[key])
        improved = score > best_score
        best_score = max(score, best_score)
        best_dice = max(val_dice, best_dice)
        if score > patience_best and score - patience_best >= min_delta:
            patience_best, patience_counter = score, 0
        else:
            patience_counter += 1
        stopped = ((patience_counter > 0 and patience_counter >= early_stop_patience) or
                   optimizer.param_groups[0]["lr"] <= float(train_cfg.get("stop_lr", -1)))
        event["stopped"] = stopped
        checkpoint = dict(model_state=model.state_dict(), epoch=epoch, config=cfg,
                          monitor=monitor, best_score=best_score, best_dice=best_dice,
                          label_classes=model_cfg.get("label_classes", []), event=event)
        last = dict(checkpoint, optimizer_state=optimizer.state_dict(),
                    scheduler_state=scheduler.state_dict() if scheduler is not None else None,
                    scaler_state=scaler.state_dict(), patience_counter=patience_counter,
                    patience_best=patience_best, stopped=stopped)
        best_path = save_dir / ("best.pth" if auto else "best_model.pth")
        if improved:
            _save_checkpoint(checkpoint if auto else last, best_path)
        _save_checkpoint(last, save_dir / ("fine_last.pth" if train_cfg.get("auto_round") == "fine" else "last.pth"))
        if event_callback:
            event_callback(event)
        log(f"Epoch [{epoch}/{total_epochs}] train_loss={train_loss:.4f} val_loss={val_loss:.4f} val_dice={val_dice:.4f} val_iou={val_iou:.4f} lr={current_lr:.6f}")
        if improved:
            log(f"Saved best model to {best_path} ({monitor}={best_score:.4f})")
        if stopped:
            log(f"Early stopping at epoch {epoch} (patience={early_stop_patience})")
            break

    if enable_visualization:
        try:
            from .visualize import plot_training_curves, plot_confusion_style_metrics, save_training_log
            save_training_log(history, cfg, save_dir)
            plot_training_curves(history, str(save_dir / "training_curves.png"), title=cfg.get("experiment_name", "Training"))
            best_iou = max(history["val_iou"]) if history["val_iou"] else 0.0
            plot_confusion_style_metrics(best_dice, best_iou, str(save_dir / "final_metrics.png"))
            log("训练可视化和日志已生成！")
        except Exception as e:
            log(f"可视化失败（非致命）：{e}")


def run_training(
    config_path: str,
    data_root: Optional[str] = None,
    save_dir: Optional[str] = None,
    line_callback: Optional[Callable[[str], None]] = None,
    use_cpu: bool = False,
    resume_from: Optional[str] = None,
    finetune: bool = False,
    *,
    event_callback=None,
    max_epochs_this_call=None,
    splits=None,
    check_cancel=None,
) -> None:
    """进程内执行训练，供 GUI 调用。"""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if data_root is not None:
        cfg.setdefault("data", {})["root_dir"] = str(data_root)
    if save_dir is not None:
        cfg.setdefault("train", {})["save_dir"] = str(save_dir)
    if cfg.get("task") == "detection":
        from plant_phenotype.detection.train import train_detector
        train_detector(cfg, line_callback or print, use_cpu=use_cpu, resume_from=resume_from,
                       finetune=finetune, check=check_cancel or (lambda: None))
        return
    _run_training_impl(cfg, line_callback, use_cpu=use_cpu, resume_from=resume_from, finetune=finetune,
                       event_callback=event_callback, max_epochs_this_call=max_epochs_this_call,
                       splits=splits, check_cancel=check_cancel)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plant segmentation and object detection training")
    parser.add_argument(
        "--config",
        type=str,
        default=str(Path(__file__).resolve().parents[1] / "resources" / "configs" / "unet.yaml"),
    )
    parser.add_argument("--data-root", type=str, default=None, help="覆盖 data.root_dir")
    parser.add_argument("--save-dir", type=str, default=None, help="覆盖 train.save_dir")
    parser.add_argument("--resume-from", type=str, default=None, help="继续训练或微调的 .pth 权重")
    parser.add_argument("--finetune", action="store_true", help="仅加载权重微调（重置轮次、优化器与最佳指标）")
    parser.add_argument("--cpu", action="store_true", help="强制使用 CPU")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    run_training(
        config_path=args.config,
        data_root=args.data_root,
        save_dir=args.save_dir,
        use_cpu=args.cpu,
        resume_from=args.resume_from,
        finetune=args.finetune,
    )


if __name__ == "__main__":
    main()
