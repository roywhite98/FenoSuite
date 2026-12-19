"""Train a detector and rank checkpoints by class-averaged AP at IoU 0.5."""
from __future__ import annotations

import math
from pathlib import Path
import random

import numpy as np
import torch
from torchvision.ops import box_iou

from . import BEST, LAST
from .data import prepare_data, training_item
from .model import build_detector, initialize_backbone, load_checkpoint
from plant_phenotype.training.auto import save_json


def average_precision(matches, total):
    if not total or not matches:
        return 0.
    ordered = sorted(matches, key=lambda item: -item[0])
    hits = np.cumsum([hit for _, hit in ordered])
    precision = hits / np.arange(1, len(hits) + 1)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    return float(np.sum(envelope * np.diff(hits, prepend=0)) / total)


@torch.inference_mode()
def evaluate(model, samples, mapping, device, check):
    model.eval()
    totals = {i: 0 for i in mapping.values()}
    matches = {i: [] for i in totals}
    for sample in samples:
        check()
        image, truth = training_item(sample, mapping)
        pred = {k: v.cpu() for k, v in model([image.to(device)])[0].items()}
        for label in totals:
            boxes = truth["boxes"][truth["labels"] == label]
            totals[label] += len(boxes)
            select = pred["labels"] == label
            scores = pred["scores"][select]
            ious = box_iou(pred["boxes"][select], boxes)
            for idx in scores.argsort(descending=True):
                row = ious[idx]
                hit = bool(len(row) and row.max() >= 0.5)
                if hit:
                    ious[:, row.argmax()] = -1
                matches[label].append((scores[idx].item(), hit))
    return float(np.mean([average_precision(matches[i], n) for i, n in totals.items() if n]))


def save_weights(path, checkpoint):
    temp = path.with_suffix(".tmp")
    torch.save(checkpoint, temp)
    temp.replace(path)


def train_detector(cfg, log=print, *, use_cpu=False, resume_from=None, finetune=False, check=lambda: None):
    data, options = cfg["data"], cfg["train"]
    folder = Path(options["save_dir"])
    folder.mkdir(parents=True, exist_ok=True)
    epochs, batch_size = int(options["epochs"]), int(options["batch_size"])
    if min(epochs, batch_size) < 1 or not 0 < options["lr"] < 1:
        raise ValueError("请检查训练轮数、批量大小和学习率。")
    check()
    classes, train, val, source = prepare_data(data, check)
    mapping = {c.id: i for i, c in enumerate(classes, 1)}
    labels = [c.to_dict() for c in classes]
    device = torch.device("cuda" if torch.cuda.is_available() and not use_cpu else "cpu")
    log(f"Faster R-CNN · {device} · {source} · train {len(train)} · val {len(val)} · "
        f"{sum(len(s.boxes) for s in train)} boxes · {', '.join(c.name for c in classes)}")
    torch.manual_seed(42)
    model = build_detector(cfg["model"], len(classes))
    previous = None
    if resume_from:
        previous = load_checkpoint(resume_from)
        if [(c["id"], c["name"]) for c in previous["classes"]] != [(c.id, c.name) for c in classes]:
            raise ValueError("检测权重与数据集类别不匹配。")
        model.load_state_dict(previous["model_state"])
    else:
        initialize_backbone(model, cfg["model"].get("backbone_weights"), log)
    model.to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=options["lr"], momentum=0.9,
                                weight_decay=options.get("weight_decay", 0.0005))
    start, best, stale, history = 1, -1., 0, []
    if previous and not finetune:
        if "optimizer_state" not in previous:
            raise ValueError("断点续训请选择 last_detector.pth，或勾选仅加载权重微调。")
        optimizer.load_state_dict(previous["optimizer_state"])
        start, history = previous["epoch"] + 1, previous["history"]
        best, stale = previous["best"], previous["stale"]
        if start > epochs:
            raise ValueError("已完成设定轮数，请提高 epochs 或勾选仅加载权重微调。")
        if not (folder / BEST).is_file() or Path(resume_from).resolve().parent != folder.resolve():
            # A new run folder may only contain the resumed (last) model.
            best, stale = -1., 0
    del previous
    for epoch in range(start, epochs + 1):
        check()
        model.train()
        # BatchNorm cannot estimate statistics from one object/image at the coarsest level.
        for module in model.backbone.modules():
            if isinstance(module, torch.nn.BatchNorm2d):
                module.eval()
        rng = random.Random(42 + epoch)
        order = rng.sample(train, len(train))
        running = 0.
        for offset in range(0, len(order), batch_size):
            check()
            chunk = order[offset:offset + batch_size]
            items = [training_item(s, mapping, options.get("horizontal_flip") and rng.random() < .5) for s in chunk]
            images = [x.to(device) for x, _ in items]
            targets = [{k: v.to(device) for k, v in y.items()} for _, y in items]
            optimizer.zero_grad(set_to_none=True)
            loss = sum(model(images, targets).values())
            if not torch.isfinite(loss):
                raise RuntimeError("检测损失异常，请降低学习率并检查标注。")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.)
            optimizer.step()
            running += loss.item()
            if offset and (offset // batch_size) % 25 == 0:
                log(f"Epoch {epoch} · {offset + len(chunk)}/{len(order)}")
        score = evaluate(model, val, mapping, device, check)
        loss_mean = running / math.ceil(len(order) / batch_size)
        history.append(dict(epoch=epoch, loss=loss_mean, map50=score))
        checkpoint = dict(task="detection", model=cfg["model"], classes=labels, epoch=epoch,
                          model_state=model.state_dict(), map50=score)
        improved = score > best
        stale = 0 if improved else stale + 1
        if improved or (score == best and loss_mean <= min(r["loss"] for r in history if r["map50"] == score)):
            best = score
            save_weights(folder / BEST, checkpoint)
        save_weights(folder / LAST, dict(checkpoint, optimizer_state=optimizer.state_dict(), best=best,
                                         stale=stale, history=history))
        save_json(folder / "detection_history.json", history)
        log(f"Epoch [{epoch}/{epochs}] loss={loss_mean:.4f} mAP@0.5={score:.4f} best={best:.4f}")
        if 0 < options.get("patience", 10) <= stale:
            break
    log(f"Faster R-CNN · mAP@0.5={best:.4f} · {folder / BEST}")
    return folder / BEST
