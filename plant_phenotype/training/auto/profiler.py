"""Local label inspection and training-host capability measurements."""
import gc
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time

import cv2
import numpy as np
import torch
from skimage.morphology import skeletonize

from plant_phenotype.datasets.mask_io import read_image_size, LOSSLESS_MASK_EXTENSIONS
from plant_phenotype.datasets.pairing import discover_pairs
from plant_phenotype.datasets.store import DatasetStore
from plant_phenotype.datasets.training_source import dataset_tile_size, is_dataset_dir, semantic_training_entries
from plant_phenotype.datasets.validation import validate_dataset
from plant_phenotype.models.build_model import build_model_from_config
from ..dataset import MaskEncoding
from ..losses import build_criterion
from . import MIN_LOCAL_FREE_GIB
from .planner import choose_monitor, estimate_seconds, minimum_batch, physical_batches


def check_local_vram(emit, *, use_cpu=False):
    """Require free memory on the CUDA device that will run the local job."""
    if use_cpu or not torch.cuda.is_available():
        raise RuntimeError("本地自动训练需要可用的 CUDA 显卡，请检查显卡或改用 SSH 远程训练。")
    try:
        torch.cuda.empty_cache()
        free, total = torch.cuda.mem_get_info()
    except (RuntimeError, AssertionError) as exc:
        raise RuntimeError("无法读取本机可用显存，请检查 CUDA 环境后重试。") from exc
    emit(dict(event="vram", free=free // 2**20, total=total // 2**20, minimum=MIN_LOCAL_FREE_GIB))
    if free < MIN_LOCAL_FREE_GIB * 2**30:
        raise RuntimeError(f"本地自动训练至少需要 {MIN_LOCAL_FREE_GIB} GiB 空闲显存，当前可用 {free // 2**20} MiB。"
                           "请释放显存或改用 SSH 远程训练。")


def _split_by_source(pairs, sources):
    """Keep tiles of one source together, including explicitly assigned splits."""
    assigned = {}
    for split, entries in pairs.items():
        for image, _ in entries:
            source = sources.get(image, image)
            if assigned.setdefault(source, split) != split:
                raise ValueError("同一原图的切块分布在不同数据集中，请按原图重新划分。")
    if pairs["val"]:
        return
    groups = {}
    for pair in pairs["train"]:
        groups.setdefault(sources.get(pair[0], pair[0]), []).append(pair)
    if len(groups) < 2:
        raise ValueError("自动划分训练集和验证集至少需要两张不同的原图。")
    grouped = list(groups.values())
    random.Random(42).shuffle(grouped)
    cut = max(1, int(len(grouped) * 0.8))
    pairs["train"] = [pair for group in grouped[:cut] for pair in group]
    pairs["val"] = [pair for group in grouped[cut:] for pair in group]


def inspect_data(data_root, cancel=lambda: False):
    root = Path(data_root).resolve()
    pairs = {"train": [], "val": [], "test": []}
    warnings = []
    predicted = 0
    sources = {}
    enc = None

    def add(split, image, mask):
        pairs[split or "train"].append([Path(p).resolve().relative_to(root).as_posix() for p in (image, mask)])

    if is_dataset_dir(root):
        ds = DatasetStore(root.parent).load_from_path(root)
        issues = validate_dataset(ds, cancel=cancel)
        errors = [i.message for i in issues if i.severity == "error"]
        if errors:
            raise ValueError("\n".join(errors[:10]))
        warnings.extend(i.message for i in issues)
        predicted = sum(s.status == "predicted" for s in ds.samples)
        if (ds.meta.provenance or {}).get("kind") == "tiles":
            sources = {Path(s.image).as_posix(): s.source for s in ds.samples if s.source}
            if any(s.status == "annotated" and not s.exclude_from_training and not s.source for s in ds.samples):
                warnings.append("部分切块缺少原图来源，无法核实这些切块的划分。")
        groups, labels = semantic_training_entries(root)
        for key, entries in groups.items():
            for item in entries:
                add(key, *item.pair)
        enc = MaskEncoding(labels)
    else:
        result = discover_pairs(root)
        if result.conflicts:
            raise ValueError("\n".join(result.conflicts[:10]))
        for item in result.pairs:
            if item.mask:
                add(item.split, item.image, item.mask)
    n = len(pairs["train"]) + len(pairs["val"])
    if n < 2 or not pairs["train"]:
        raise ValueError("至少需要两份人工标注，且训练集不能为空。请检查数据划分。")
    _split_by_source(pairs, sources)
    if enc is None:
        enc = MaskEncoding.from_masks(str(root / m) for _, m in pairs["train"])
    n_train = len(pairs["train"])
    if n < 20:
        warnings.append("标注样本少于 20，排名可能不可靠。")
    if predicted:
        warnings.append(f"已排除 {predicted} 份未经复核的预测标注。")
    sizes = []
    val_sizes = []
    for index, (image, mask) in enumerate(pairs["train"] + pairs["val"]):
        if cancel():
            raise RuntimeError("cancelled")
        size = read_image_size(root / image)
        if size != read_image_size(root / mask):
            raise ValueError(f"图像与掩码尺寸不一致: {image}")
        if index < n_train:
            sizes.append(min(size))
        else:
            val_sizes.append(size)
        if Path(mask).suffix.lower() not in LOSSLESS_MASK_EXTENSIONS:
            warnings.append(f"有损掩码可能含噪声: {mask}")
    tile = dataset_tile_size(root)
    patch = max(64, int(min(np.median(sizes), tile or 512, 512)) // 32 * 32)
    stride = round(patch * 0.75)
    windows = sum(math.prod(1 + math.ceil(max(0, d - patch) / stride) for d in size) for size in val_sizes)
    max_pixels = max(max(w, patch) * max(h, patch) for w, h in val_sizes)
    empty = pixels = foreground = fragments = 0
    val_ratios = []
    measurements = [[] for _ in enc.classes]
    for index, (_, path) in enumerate(pairs["train"] + pairs["val"]):
        if cancel():
            raise RuntimeError("cancelled")
        mask = enc.read(str(root / path))
        area = int(np.count_nonzero(mask))
        if index >= n_train:
            val_ratios.append(area / mask.size)
            continue
        pixels += mask.size
        empty += area == 0
        foreground += area
        for channel in np.unique(mask).astype(int):
            if not channel:
                continue
            binary = mask == channel
            stats = cv2.connectedComponentsWithStats(binary.astype(np.uint8), connectivity=8)[2]
            fragments += int((stats[1:, cv2.CC_STAT_AREA] < 8).sum())
            skel = skeletonize(binary).astype(np.uint8)
            degree = cv2.filter2D(skel, -1, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT)
            branches = cv2.connectedComponents(((degree >= 4) & (skel > 0)).astype(np.uint8))[0] - 1
            length, a = max(1, int(skel.sum())), int(binary.sum())
            measurements[channel - 1].append(dict(
                area=a, width=a / length * min(1., patch / max(mask.shape)),
                length_ratio=length / math.sqrt(a), branches=branches,
            ))
    if fragments > n_train * 5:
        warnings.append("标注含大量微小碎片，请复核掩码。")
    if not foreground:
        warnings.append("训练集标注全部为空，请检查前景类别。")
    morphology = []
    for label, rows in zip(enc.classes, measurements):
        def median(key):
            return float(np.median([r[key] for r in rows])) if rows else 0.
        morphology.append(dict(name=label.name, id=label.id, width=median("width"),
                               length_ratio=median("length_ratio"), pixels=sum(r["area"] for r in rows),
                               branches=sum(r["branches"] for r in rows) / max(1, len(rows))))
    ranked = sorted(range(len(val_ratios)), key=val_ratios.__getitem__, reverse=True)
    preview = list(dict.fromkeys((ranked[0], ranked[len(ranked) // 2], ranked[-1])))
    analysis = dict(counts={k: len(v) for k, v in pairs.items()}, predicted=predicted, channels=enc.channels,
                    foreground=foreground / pixels, empty=empty / n_train, fragments=fragments, tile=tile,
                    validation_windows=windows, validation_pixels=max_pixels,
                    short_side=np.percentile(sizes, [0, 50, 100]).tolist(), patch_size=patch,
                    morphology=morphology, monitor=choose_monitor(morphology), warnings=warnings,
                    info=["测试集不参与筛选，预测样本不参与训练。"], preview=preview)
    splits = dict(pairs, classes=[c.to_dict() for c in enc.classes], rgb=enc.color_mapping is not None,
                  legacy_255=bool(enc.lookup[255] == 1 and enc.classes[0].id == 1))
    return analysis, splits


def is_oom(exc):
    return isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in str(exc).lower()


def _measure(model, cfg, device, batch):
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    h, w = cfg["train"]["patch_size"]
    x = torch.rand(batch, 3, h, w, device=device)
    channels = cfg["model"]["classes"]
    y = torch.zeros(batch, 1, h, w, device=device) if channels == 1 else torch.zeros(
        batch, h, w, device=device, dtype=torch.long)
    criterion = build_criterion(cfg["loss"], device, channels)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.)
    model.train()
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        start = time.perf_counter()
        with torch.amp.autocast("cuda", enabled=cuda):
            loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        if cuda:
            torch.cuda.synchronize()
        seconds = time.perf_counter() - start
    if cuda:
        train_peak = torch.cuda.max_memory_allocated()
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()
    model.eval()
    with torch.no_grad():
        model(x[:1])
        if cuda:
            torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(3):
            model(x[:1])
        if cuda:
            torch.cuda.synchronize()
        inference = (time.perf_counter() - start) / 3
    # Approximate a model and two Adam moment buffers at 200 MiB/s.
    params = sum(p.numel() * p.element_size() for p in model.parameters())
    return dict(batch_size=batch, seconds=seconds, inference=inference, save_seconds=3 * params / (200 * 2**20),
                memory_mb=train_peak / 2**20 if cuda else 0.,
                inference_mb=torch.cuda.max_memory_allocated() / 2**20 if cuda else 0.)


def probe(cfg, device, n, cancel, *, validation_pixels=0, effective=None):
    checkpoint = cfg["model"].get("checkpoint")
    if checkpoint and not Path(checkpoint).is_file():
        raise FileNotFoundError(f"MobileSAM 初始化权重缺失: {checkpoint}")
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.empty_cache()
        available = torch.cuda.mem_get_info()[0] * 0.85 / 2**20
        baseline = torch.cuda.memory_allocated() / 2**20
    model = build_model_from_config(cfg["model"], checkpoint=checkpoint).to(device)
    limit = min(n, 16 if cuda else 2)
    batches = physical_batches(cfg, limit, effective) if effective else list(range(minimum_batch(cfg), limit + 1))
    low, high = 0, len(batches) - 1
    # Full-resolution RGB, masks, blending weights, logits and loss intermediates.
    buffers_mb = validation_pixels * 4 * (7 + 6 * cfg["model"]["classes"]) / 2**20
    best = None
    while low <= high:
        if cancel():
            raise RuntimeError("cancelled")
        index = (low + high + 1) // 2
        batch = batches[index]
        try:
            result = _measure(model, cfg, device, batch)
            if cuda:
                result["validation_mb"] = result["inference_mb"] - baseline + buffers_mb
                result["memory_mb"] = max(result["memory_mb"] - baseline, result["validation_mb"])
            if not cuda or result["memory_mb"] <= available:
                best = result
                low = index + 1
                continue
        except RuntimeError as exc:
            if not is_oom(exc):
                raise
        high = index - 1
        model.zero_grad(set_to_none=True)
        gc.collect()
        if cuda:
            torch.cuda.empty_cache()
    if best is None:
        raise RuntimeError(f"可用显存或训练样本不足，最小 batch 为 {minimum_batch(cfg)}")
    return best


def _remote_workers(cfg, n):
    try:
        cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
        batch = cfg["train"]["batch_size"]
        workers = min(4, cpus // 2, math.ceil(n / batch))
        if Path("/dev/shm").is_dir():
            h, w = cfg["train"]["patch_size"]
            # Allow two prefetched batches per worker plus room for masks and transforms.
            workers = min(workers, shutil.disk_usage("/dev/shm").free // (batch * h * w * 64))
        return workers
    except OSError:
        return 0


def _resolve_remote_encoder(model):
    """Bound external downloads so one unavailable encoder cannot stall all candidates."""
    if model.get("encoder_file") or model.get("encoder_weights") != "imagenet":
        return
    from huggingface_hub import try_to_load_from_cache
    from segmentation_models_pytorch.encoders import encoders

    encoder = model["encoder_name"]
    meta = encoders[encoder]["pretrained_settings"]["imagenet"]
    repo, revision = meta["repo_id"], meta["revision"]
    cached = try_to_load_from_cache(repo, "model.safetensors", revision=revision)
    if not isinstance(cached, str):
        # The hub client can retry indefinitely inside native code. Keep the
        # timeout outside that process and leave the GPU worker responsive.
        script = ("import sys; from huggingface_hub import hf_hub_download; "
                  "print(hf_hub_download(sys.argv[1], 'model.safetensors', revision=sys.argv[2]))")
        try:
            result = subprocess.run(
                [sys.executable, "-c", script, repo, revision], timeout=90, capture_output=True, text=True,
                env=dict(os.environ, HF_HUB_DISABLE_XET="1", HF_HUB_DISABLE_PROGRESS_BARS="1"),
            )
        except subprocess.TimeoutExpired:
            raise RuntimeError(f"{encoder} 预训练权重下载超时（90 秒），可在本地缓存后重新预检。") from None
        if result.returncode or not result.stdout.strip():
            raise RuntimeError(f"{encoder} 预训练权重下载失败，请检查远端网络或在本地缓存后重新预检。")
        cached = result.stdout.strip().splitlines()[-1]
    model["encoder_file"] = cached


def profile(plan, emit, cancel=lambda: False):
    device = torch.device("cuda" if not plan["use_cpu"] and torch.cuda.is_available() else "cpu")
    cuda = device.type == "cuda"
    plan["device"] = dict(name=torch.cuda.get_device_name() if cuda else "CPU",
                          memory_mb=torch.cuda.mem_get_info()[1] / 2**20 if cuda else 0)
    plan["profiles"], plan["excluded"] = {}, {}
    remote = plan.pop("remote_preflight", False)
    for name, cfg in list(plan["configs"].items()):
        if cancel():
            raise RuntimeError("cancelled")
        emit(dict(event="probing", model=name, device=plan["device"]))
        try:
            if remote:
                _resolve_remote_encoder(cfg["model"])
            n = len(plan["splits"]["train"])
            result = probe(cfg, device, n, cancel, validation_pixels=plan["analysis"].get("validation_pixels", 0),
                           effective=plan.get("effective_batch_size"))
            cfg["train"].update(batch_size=result["batch_size"], amp=cuda)
            if remote:
                cfg["train"]["num_workers"] = _remote_workers(cfg, n)
            plan["profiles"][name] = result
        except Exception as exc:
            if cancel():
                raise RuntimeError("cancelled") from exc
            plan["excluded"][name] = str(exc)[:600]
            del plan["configs"][name]
        gc.collect()
        if cuda:
            torch.cuda.empty_cache()
    plan["estimate"] = estimate_seconds(plan)
    emit(dict(event="preflight", profiles=plan["profiles"], excluded=plan["excluded"],
              estimate=plan["estimate"], device=plan["device"], monitor=plan["analysis"]["monitor"]))
    return plan
