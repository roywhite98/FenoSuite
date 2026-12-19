# -*- coding: utf-8 -*-
from pathlib import Path

from plant_phenotype.app.data_context import DataContext
from plant_phenotype.app.task_models import Artifact, CancelToken, ToolResult, ToolSpec
from plant_phenotype.segmentation.facade import get_facade
from plant_phenotype.segmentation.predict import validate_overrides


_PREDICTION_SETTINGS = {
    "threshold": {"type": "number", "minimum": 0, "maximum": 1},
    "remove_small_objects": {"type": "integer", "minimum": 0},
    "hysteresis_low": {"type": "number", "minimum": 0, "maximum": 1},
    "tta": {"type": "boolean"},
}


def _overrides(inputs: dict) -> dict:
    return {key: inputs.get(key) for key in _PREDICTION_SETTINGS}


def _validate_settings(inputs: dict) -> None:
    validate_overrides(
        inputs.get("threshold"),
        inputs.get("remove_small_objects"),
        hysteresis_low=inputs.get("hysteresis_low"),
    )


class BatchPredictTool:
    spec = ToolSpec(
        id="segmentation.batch_predict",
        name="批量分割",
        category="segmentation",
        description="对目录内图像批量预测，结果写入 output_dir/masks/",
        input_schema={
            "type": "object",
            "required": ["checkpoint_path", "image_dir", "output_dir"],
            "properties": {
                **_PREDICTION_SETTINGS,
                "checkpoint_path": {"type": "string"},
                "image_dir": {"type": "string"},
                "image_files": {"type": "array", "items": {"type": "string"},
                                "description": "可选：只预测这些文件（如数据集各划分下的原图）"},
                "output_dir": {"type": "string"},
                "save_prob": {"type": "boolean"},
                "no_cuda": {"type": "boolean", "default": False},
            },
        },
        output_schema={"type": "object"},
        long_running=True,
        result_viewer="directory",
    )

    def validate(self, inputs: dict, context: DataContext) -> None:
        _validate_settings(inputs)
        for k in ("checkpoint_path", "image_dir", "output_dir"):
            if k not in inputs or not str(inputs[k]).strip():
                raise ValueError(f"缺少或为空: {k}")
        if not Path(str(inputs["checkpoint_path"])).is_file():
            raise ValueError("checkpoint_path 不是有效文件")
        files = inputs.get("image_files")
        if files is not None:
            missing = [f for f in files if not Path(str(f)).is_file()]
            if missing:
                raise ValueError(f"图像文件不存在: {missing[:3]}")
        elif not Path(str(inputs["image_dir"])).is_dir():
            raise ValueError("image_dir 不是有效目录")

    def run(
        self,
        inputs: dict,
        context: DataContext,
        reporter,
        cancel: CancelToken,
    ) -> ToolResult:
        ckpt = str(inputs["checkpoint_path"])
        img_dir = str(inputs["image_dir"])
        out_dir = str(inputs["output_dir"])
        no_cuda = bool(inputs.get("no_cuda", False))
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        cancel.raise_if_cancelled()

        last_message = ""

        def log(message: str) -> None:
            nonlocal last_message
            last_message = message
            reporter.log(message)

        try:
            success, failed = get_facade().batch_predict(
                **_overrides(inputs),
                save_prob=inputs.get("save_prob"),
                checkpoint_path=ckpt,
                image_dir=img_dir,
                output_dir=out_dir,
                no_cuda=no_cuda,
                line_callback=log,
                cancel=cancel.is_cancelled,
                image_files=[str(f) for f in inputs["image_files"]] if inputs.get("image_files") is not None else None,
            )
            cancel.raise_if_cancelled()
        except RuntimeError:
            if cancel.is_cancelled():
                return ToolResult(status="cancelled", message="已取消")
            raise
        if success == 0 and failed:
            return ToolResult(status="failed", error=last_message or failed[0],
                              metrics={"success": 0, "failed_count": len(failed), "failed": failed})
        masks_dir = Path(out_dir) / "masks"
        context.set_last_mask_dir(masks_dir)
        return ToolResult(
            status="success",
            message=f"成功 {success} 张，失败 {len(failed)} 张",
            metrics={"success": success, "failed_count": len(failed), "failed": failed},
            artifacts=[Artifact(id="masks_dir", kind="directory", path=masks_dir.resolve() if masks_dir.is_dir() else Path(out_dir).resolve())],
        )


class PreviewTool:
    spec = ToolSpec(
        id="segmentation.preview",
        name="单张预览",
        category="segmentation",
        description="对单张图像运行分割预览",
        input_schema={
            "type": "object",
            "required": ["checkpoint_path", "image_path"],
            "properties": {
                **_PREDICTION_SETTINGS,
                "checkpoint_path": {"type": "string"},
                "image_path": {"type": "string"},
                "no_cuda": {"type": "boolean", "default": False},
            },
        },
        output_schema={"type": "object"},
        long_running=True,
    )

    def validate(self, inputs: dict, context: DataContext) -> None:
        _validate_settings(inputs)
        for k in ("checkpoint_path", "image_path"):
            if k not in inputs or not str(inputs[k]).strip():
                raise ValueError(f"缺少或为空: {k}")
        if not Path(str(inputs["checkpoint_path"])).is_file():
            raise ValueError("checkpoint_path 不是有效文件")
        if not Path(str(inputs["image_path"])).is_file():
            raise ValueError("image_path 不是有效文件")

    def run(
        self,
        inputs: dict,
        context: DataContext,
        reporter,
        cancel: CancelToken,
    ) -> ToolResult:
        cancel.raise_if_cancelled()
        reporter.progress(0, None, "运行单张预览…")
        img_rgb, mask, classes = get_facade().preview(
            str(inputs["checkpoint_path"]),
            str(inputs["image_path"]),
            bool(inputs.get("no_cuda", False)),
            cancel=cancel.is_cancelled,
            line_callback=reporter.log,
            include_classes=True,
            **_overrides(inputs),
        )
        cancel.raise_if_cancelled()
        return ToolResult(
            status="success",
            message="预览完成",
            metrics={"height": int(img_rgb.shape[0]), "width": int(img_rgb.shape[1]),
                     "label_classes": [c.to_dict() for c in classes]},
            artifacts=[
                Artifact(id="preview_rgb", kind="image", data=img_rgb),
                Artifact(id="preview_mask", kind="mask", data=mask),
            ],
        )


class DetectionPredictTool:
    spec = ToolSpec(
        id="detection.predict", name="目标检测", category="detection",
        description="检测单张图像或批量导出检测框、类别和置信度",
        input_schema={"type": "object", "required": ["checkpoint_path"], "properties": {
            "checkpoint_path": {"type": "string"}, "image_path": {"type": "string"},
            "image_dir": {"type": "string"}, "output_dir": {"type": "string"},
            "image_files": {"type": "array", "items": {"type": "string"}},
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
            "iou": {"type": "number", "minimum": 0, "maximum": 1}, "no_cuda": {"type": "boolean"},
        }}, output_schema={"type": "object"}, long_running=True,
    )

    def validate(self, inputs, context):
        if not Path(inputs["checkpoint_path"]).is_file():
            raise ValueError("请选择有效的检测权重。")
        if inputs.get("image_path"):
            if not Path(inputs["image_path"]).is_file():
                raise ValueError("请选择一张要预览的图像。")
        elif not inputs.get("output_dir") or not (inputs.get("image_files") or inputs.get("image_dir")):
            raise ValueError("请选择图像目录和输出目录。")

    def run(self, inputs, context, reporter, cancel):
        from plant_phenotype.detection.predict import Detector, batch_detect, draw_boxes
        from plant_phenotype.image_io import load_image_uint8_rgb
        from plant_phenotype.segmentation.predict import list_input_images

        cancel.raise_if_cancelled()
        detector = Detector(inputs["checkpoint_path"], inputs.get("confidence", .25),
                            inputs.get("iou", .45), inputs.get("no_cuda", False))
        cancel.raise_if_cancelled()
        if inputs.get("image_path"):
            rgb = load_image_uint8_rgb(inputs["image_path"])
            regions = detector.predict(rgb)
            cancel.raise_if_cancelled()
            annotated = draw_boxes(rgb, regions, detector.classes)
            return ToolResult(status="success", artifacts=[
                Artifact("preview_rgb", "image", data=annotated), Artifact("boxes", "object", data=regions)
            ], metrics={"label_classes": detector.classes, "boxes": len(regions)})
        files = inputs.get("image_files")
        if files is None:
            files = list_input_images(Path(inputs["image_dir"]))
        metrics = batch_detect(detector, files, inputs["output_dir"], reporter, cancel)
        return ToolResult(status="success", metrics=metrics,
                          artifacts=[Artifact("detections", "directory", path=Path(metrics["output_dir"]))])
