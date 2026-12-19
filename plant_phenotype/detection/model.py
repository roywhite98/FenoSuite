"""Faster R-CNN with an FPN backbone and a self-contained, weights-only checkpoint."""
from __future__ import annotations

from pathlib import Path

import torch
from torchvision.models.detection import fasterrcnn_resnet50_fpn

from . import ARCHITECTURE


def build_detector(config, count):
    if config["name"] != ARCHITECTURE or count < 1:
        raise ValueError("检测模型或类别表无效。")
    size = int(config["image_size"])
    if not 64 <= size <= 4096:
        raise ValueError("image_size must be in [64, 4096]")
    return fasterrcnn_resnet50_fpn(
        weights=None, weights_backbone=None, num_classes=count + 1,
        min_size=size, max_size=size, box_score_thresh=0.01, box_nms_thresh=0.45,
    )


def _cached_backbone():
    try:
        from huggingface_hub import try_to_load_from_cache
        repo = "smp-hub/resnet50.imagenet"
        weights = try_to_load_from_cache(repo, "model.safetensors")
        if isinstance(weights, str):
            return weights
        # SMP can cache a pinned revision without a main ref.
        from segmentation_models_pytorch.encoders import encoders
        revision = encoders["resnet50"]["pretrained_settings"]["imagenet"].get("revision")
        return try_to_load_from_cache(repo, "model.safetensors", revision=revision)
    except (ImportError, KeyError, OSError):
        return None


def initialize_backbone(model, weights, log):
    if weights == "auto":
        weights = _cached_backbone()
    if not isinstance(weights, str) or not weights:
        log("未使用预训练权重，从头训练检测器。")
        return
    from safetensors.torch import load_file
    state = load_file(str(Path(weights)), device="cpu")
    body = model.backbone.body
    body.load_state_dict({k: v for k, v in state.items() if not k.startswith("fc.")})
    log("已加载 ResNet-50 ImageNet 骨干权重。")


def load_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or checkpoint.get("task") != "detection" or (
            checkpoint.get("model", {}).get("name") != ARCHITECTURE or not checkpoint.get("classes")):
        raise ValueError("请选择目标检测训练生成的 best_detector.pth 或 last_detector.pth。")
    return checkpoint
