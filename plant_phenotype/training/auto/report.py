"""Evaluate the saved weights with the segmentation page's prediction pipeline."""
from html import escape
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
import torch
from skimage.morphology import skeletonize

from plant_phenotype.image_io import load_image_uint8_rgb
from plant_phenotype.segmentation.predict import advanced_prediction_options, load_model_and_config, predict_logits_sliding_window
from ..metrics import SegmentationMetrics
from ..train import frozen_data


@torch.no_grad()
def evaluate(plan, checkpoint, split, cancel, render=None):
    device = torch.device("cuda" if torch.cuda.is_available() and not plan["use_cpu"] else "cpu")
    model, cfg = load_model_and_config(str(checkpoint), device)
    encoding, groups = frozen_data(plan["data_root"], plan["splits"])
    metric = SegmentationMetrics.from_config(cfg)
    options = advanced_prediction_options(cfg)
    indices = plan["analysis"]["preview"] if render else range(len(groups[split]))
    for row, index in enumerate(indices):
        if cancel():
            raise RuntimeError("cancelled")
        item = groups[split][index]
        image = load_image_uint8_rgb(item.image)
        logits, _ = predict_logits_sliding_window(model, image, device, tuple(cfg["train"]["patch_size"]),
                                                overlap=options["overlap"], normalize=options["normalize"], cancel=cancel)
        target = encoding.read(item.mask)
        for pred, truth in metric.update(torch.from_numpy(logits[None]), torch.from_numpy(target[None])):
            if render:
                render(row, image, truth, pred, cfg)
    return metric.scores()


def _overlay(image, labels, palette, truth=None, monitors=None):
    out = image.copy()
    selected = labels > 0
    out[selected] = 0.35 * out[selected] + 0.65 * palette[labels[selected].astype(int)]
    if truth is not None:
        missing = np.zeros_like(selected)
        for label, monitor in enumerate(monitors, 1):
            if monitor == "cldice":
                missing |= skeletonize(truth == label) & (labels != label)
        out[cv2.dilate(missing.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0] = (255, 55, 40)
    return out


def comparison(folder, plan, names, phase, cancel):
    w, h = 224, 196
    canvas = Image.new("RGB", ((len(names) + 2) * w, 34 + h * len(plan["analysis"]["preview"])), "#192532")
    draw = ImageDraw.Draw(canvas)
    palette = np.array([[0, 0, 0]] + [c["color"] for c in plan["splits"]["classes"]])
    for col, label in enumerate(["Image", "Ground truth", *names]):
        draw.text((col * w + 10, 10), label, fill="white")

    def put(col, row, image):
        tile = Image.fromarray(image)
        tile.thumbnail((w - 6, h - 6))
        canvas.paste(tile, (w * col + (w - tile.width) // 2, 34 + h * row + (h - tile.height) // 2))

    for col, name in enumerate(names, 2):
        def render(row, image, truth, pred, cfg):
            if col == 2:
                put(0, row, image)
                put(1, row, _overlay(image, truth, palette))
            put(col, row, _overlay(image, pred, palette, truth, cfg["train"]["class_monitors"]))
        evaluate(plan, folder / name / "best.pth", "val", cancel, render)
    path = folder / "compare" / f"round_{phase}.png"
    path.parent.mkdir(exist_ok=True)
    canvas.save(path)
    return path.relative_to(folder).as_posix()


def report(folder: Path, plan, board, winner, test):
    html = ["""<!doctype html><meta charset="utf-8"><title>AutoTrain</title>
    <style>body{font:16px system-ui;margin:4% auto;max-width:1050px;color:#173344}
    table{border-collapse:collapse;width:100%}td,th{padding:10px;border-bottom:1px solid #cdd}
    th{text-align:left;background:#e7f6f3}img{width:100%}a{color:#006553}</style>""",
            f'<h1>AutoTrain · {escape(winner)}</h1><a href="best/best_model.pth">Best checkpoint</a>',
            '<p><a href="preflight.json">Preflight</a> · <a href="plan.json">Plan</a></p>']
    counts = plan["analysis"]["counts"]
    html.append(f'<p>Train {counts["train"]} · Validation {counts["val"]} · Test {counts["test"]}</p>')
    if test:
        html.append("<h2>Held-out test</h2>" + " · ".join(f"{k} {v:.4f}" for k, v in test.items()))
    metrics = plan["configs"][winner]["train"]["class_monitors"]
    html.append("<h2>Validation · EMA (3)</h2><p>" + escape(", ".join(
        f'{c["name"]} → {metric}' for c, metric in zip(plan["splits"]["classes"], metrics))) + "</p>")
    html.append("<table><tr><th>Model</th><th>Stage</th><th>Primary</th><th>Secondary</th>"
                "<th>Best</th><th>ms/tile</th><th>Status</th></tr>")
    for item in board:
        html.append("<tr>" + "".join(f"<td>{escape(str(v))}</td>" for v in (
            item["model"], item["round"], round(item["primary"], 5), round(item["secondary"], 5),
            round(item["best"], 5), round(item["inference"] * 1000, 2), item["status"])) + "</tr>")
    html.append("</table><p>Red marks show missed ground-truth skeleton pixels for thin classes.</p>")
    for path in sorted((folder / "compare").glob("round_*.png")):
        html.append(f'<h3>{escape(path.stem)}</h3><img src="compare/{escape(path.name)}">')
    (folder / "report.html").write_text("\n".join(html), encoding="utf-8")
