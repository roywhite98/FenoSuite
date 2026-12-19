"""Preview and batch inference in original pixel coordinates."""
from __future__ import annotations

import csv
from datetime import datetime
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from plant_phenotype.image_io import load_image_uint8_rgb
from plant_phenotype.roi import Roi
from .data import image_tensor
from .model import build_detector, load_checkpoint


class Detector:
    def __init__(self, path, confidence=.25, iou=.45, use_cpu=False):
        if not (0 <= confidence <= 1 and 0 <= iou <= 1):
            raise ValueError("置信度或 IoU 阈值超出范围")
        checkpoint = load_checkpoint(path)
        self.device = torch.device("cuda" if torch.cuda.is_available() and not use_cpu else "cpu")
        self.classes = checkpoint["classes"]
        model = build_detector(checkpoint["model"], len(self.classes))
        model.load_state_dict(checkpoint["model_state"])
        model.roi_heads.score_thresh = confidence
        model.roi_heads.nms_thresh = iou
        self.model = model.to(self.device).eval()

    @torch.inference_mode()
    def predict(self, rgb):
        output = self.model([image_tensor(rgb).to(self.device)])[0]
        boxes = output["boxes"].cpu().numpy()
        h, w = rgb.shape[:2]
        boxes = np.clip(boxes, 0, (w, h, w, h))
        regions = []
        for box, label, score in zip(boxes, output["labels"].tolist(), output["scores"].tolist()):
            x1, y1, x2, y2 = box
            if x2 > x1 and y2 > y1 and np.isfinite(score):
                cid = self.classes[label - 1]["id"]
                regions.append(Roi(int(x1), int(y1), int(np.ceil(x2)), int(np.ceil(y2)), score, cid))
        return regions


def draw_boxes(rgb, regions, classes):
    image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(image)
    size = min(60, max(9 if image.width < 120 else 13, round(max(image.size) / 60)))
    for name in ("msyh.ttc", "DejaVuSans.ttf"):
        try:
            font = ImageFont.truetype(name, size)
            break
        except OSError:
            font = ImageFont.load_default()
    lookup = {c["id"]: c for c in classes}
    for region in reversed(regions):
        label = lookup[region.class_id]
        color = tuple(label["color"])
        x1, y1, x2, y2 = region.box
        draw.rectangle((x1, y1, x2 - 1, y2 - 1), outline=color, width=max(2, size // 7))
        text = f'{region.class_id} {label["name"]}  {region.score:.0%}'
        if image.width < 120:
            text = f"{region.class_id} {region.score:.0%}"
        try:
            bounds = draw.textbbox((0, 0), text, font=font)
        except UnicodeEncodeError:
            text = f"{region.class_id}  {region.score:.0%}"
            bounds = draw.textbbox((0, 0), text, font=font)
        tw, th = bounds[2] + 6, bounds[3] + 5
        x, y = max(0, min(x1, image.width - tw)), max(0, y1 - th)
        draw.rectangle((x, y, x + tw, y + th), fill=(20, 29, 39))
        draw.text((x + 3, y + 1), text, font=font, fill="white")
    return np.asarray(image)


def batch_detect(detector, files, output_dir, reporter, cancel):
    if not files:
        raise ValueError("没有可检测的图像。")
    folder = Path(output_dir) / datetime.now().strftime("detections_%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True)
    names = {c["id"]: c["name"] for c in detector.classes}
    success, failed, count = 0, [], 0
    fields = ("image", "width", "height", "class_id", "class_name", "confidence", "x1", "y1", "x2", "y2")
    with (folder / "boxes.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        for i, path in enumerate(map(Path, files), 1):
            cancel.raise_if_cancelled()
            try:
                rgb = load_image_uint8_rgb(str(path))
            except (ValueError, OSError) as exc:
                reporter.log(f"{path.name} · {exc}")
                failed.append(path.name)
                continue
            regions = detector.predict(rgb)
            cancel.raise_if_cancelled()
            h, w = rgb.shape[:2]
            base = f"{i:05d}_{path.stem}"
            Image.fromarray(draw_boxes(rgb, regions, detector.classes)).save(folder / f"{base}.png")
            details = []
            for r in regions:
                writer.writerow((str(path), w, h, r.class_id, names[r.class_id], r.score, *r.box))
                details.append(dict(class_id=r.class_id, name=names[r.class_id], confidence=r.score, xyxy=r.box))
            record = dict(source=str(path), width=w, height=h, coordinates="xyxy_pixels_right_bottom_exclusive",
                          detections=details)
            (folder / f"{base}.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
            count += len(regions)
            success += 1
            reporter.progress(i, len(files), path.name)
            reporter.log(f"{i}/{len(files)} · {path.name} · {len(regions)}")
    if not success:
        raise RuntimeError("没有可检测的图像。")
    return dict(success=success, failed=failed, boxes=count, output_dir=str(folder))
