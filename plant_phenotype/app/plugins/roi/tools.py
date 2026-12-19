"""Run detection and full-resolution crop export off the UI thread."""
from pathlib import Path

from plant_phenotype.app.task_models import Artifact, ToolResult, ToolSpec
from plant_phenotype.roi.detection import detect_roots
from plant_phenotype.roi.images import export_rois, preview_rgb


class DetectRootsTool:
    spec = ToolSpec(
        id="roi.detect", name="检测根系", category="roi", description="使用本地 Faster R-CNN 或 YOLO 模型检测原图中的根系",
        input_schema={"type": "object", "required": ["image", "model_path"]},
        output_schema={"type": "object"}, long_running=True,
    )

    def validate(self, inputs, context):
        if inputs.get("image") is None or not inputs.get("model_path"):
            raise ValueError("缺少原图或模型")

    def run(self, inputs, context, reporter, cancel):
        cancel.raise_if_cancelled()
        rois = detect_roots(
            preview_rgb(inputs["image"]), inputs["model_path"],
            confidence=inputs.get("confidence", 0.25), iou=inputs.get("iou", 0.45),
        )
        cancel.raise_if_cancelled()
        return ToolResult(status="success", artifacts=[Artifact("rois", "object", data=rois)])


class ExportRoisTool:
    spec = ToolSpec(
        id="roi.export", name="导出 ROI", category="roi", description="按原图坐标裁剪并导出所有选框",
        input_schema={"type": "object", "required": ["directory", "source", "image", "rois"]},
        output_schema={"type": "object"}, long_running=True, result_viewer="directory",
    )

    def validate(self, inputs, context):
        if not inputs.get("rois") or inputs.get("image") is None:
            raise ValueError("无效的 ROI")

    def run(self, inputs, context, reporter, cancel):
        folder = export_rois(
            Path(inputs["directory"]), Path(inputs["source"]), inputs["image"], inputs["rois"],
            inputs.get("mask"), progress=reporter.progress, cancel=cancel.raise_if_cancelled,
        )
        return ToolResult(status="success", artifacts=[Artifact("crops", "directory", path=folder)])
