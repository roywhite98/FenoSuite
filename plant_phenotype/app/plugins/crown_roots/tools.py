"""Background task for single-plant crown tracing."""

from plant_phenotype.app.task_models import Artifact, ToolResult, ToolSpec
from plant_phenotype.root_phenotype.facade import get_facade

from ..root_phenotype_beta.tools import vector_request_metrics, vector_result


class DrawCrownTool:
    """Preview a path without publishing it, or commit the exact path the user saw."""

    dicot = False
    spec = ToolSpec(
        id="root.vector.draw_crown",
        name="绘制冠根",
        category="crown_roots",
        description="手绘根轴或沿提示点追踪整条根",
        input_schema={
            "type": "object",
            "required": ["mask_path", "points"],
            "properties": {
                "mask_path": {"type": "string"},
                "points": {"type": "array", "minItems": 2},
                "preview": {"type": "boolean"},
                "guided": {"type": "boolean"},
                "guide_points": {"type": "array"},
                "config": {"type": "object"},
            },
        },
        output_schema={"type": "object"},
        long_running=True,
    )

    def validate(self, inputs, context):
        if not inputs.get("mask_path"):
            raise ValueError("请选择有效的掩码文件")
        if len(inputs.get("points", ())) < 2:
            raise ValueError("请至少点选两个不同的根节点。")

    def run(self, inputs, context, reporter, cancel):
        params = dict(
            mask_path=inputs["mask_path"],
            points=inputs["points"],
            dicot=self.dicot,
            previous=inputs.get("previous"),
            original_image_path=inputs.get("original_image_path"),
            config=inputs.get("config"),
            check_cancel=cancel.raise_if_cancelled,
        )
        try:
            if inputs.get("preview"):
                from plant_phenotype.root_phenotype.vector.guided import guided_root_path

                path = guided_root_path(**params)
                cancel.raise_if_cancelled()
                return ToolResult(
                    status="success",
                    artifacts=[Artifact(id="root_preview", kind="object", data=path)],
                    metrics=vector_request_metrics(inputs),
                )
            from plant_phenotype.root_phenotype.vector.manual import build_manual_document

            doc = build_manual_document(
                **params, guided=inputs.get("guided", False), guide_points=inputs.get("guide_points", ())
            )
        except OSError:
            return ToolResult(status="failed", error="无法读取原图或掩码，请重新选择文件。")
        except ValueError as exc:
            return ToolResult(status="failed", error=str(exc))
        cancel.raise_if_cancelled()
        if inputs.get("document_id"):
            doc.document_id = inputs["document_id"]
        return vector_result(inputs, doc, "绘制完成")


class CrownTraceTool:
    spec = ToolSpec(
        id="root.vector.crown",
        name="冠根追踪",
        category="crown_roots",
        description="从茎基追踪单株冠根并生成可编辑的根轴",
        input_schema={
            "type": "object",
            "required": ["mask_path"],
            "properties": {
                "mask_path": {"type": "string"},
                "original_image_path": {"type": "string"},
                "base": {
                    "type": "array",
                    "minItems": 3,
                    "maxItems": 3,
                    "items": {"type": "number"},
                },
                "config": {"type": "object"},
            },
        },
        output_schema={"type": "object"},
        long_running=True,
    )

    def validate(self, inputs, context):
        if not inputs.get("mask_path"):
            raise ValueError("请选择有效的掩码文件")

    def run(self, inputs, context, reporter, cancel):
        try:
            result = get_facade().trace_crown_vectors(
                inputs["mask_path"],
                original_image_path=inputs.get("original_image_path"),
                base=inputs.get("base"),
                config=inputs.get("config"),
                document_id=inputs.get("document_id"),
                progress=reporter.progress,
                check_cancel=cancel.raise_if_cancelled,
            )
        except OSError:
            return ToolResult(status="failed", error="无法读取原图或掩码，请重新选择文件。")
        except ValueError as exc:
            return ToolResult(status="failed", error=str(exc))
        cancel.raise_if_cancelled()
        return vector_result(inputs, result.document, "冠根追踪完成")


class CrownLateralTool:
    spec = ToolSpec(
        id="root.vector.crown_laterals",
        name="分析主侧根",
        category="crown_roots",
        description="保留一级冠根并追踪直接附着的二级侧根",
        input_schema={
            "type": "object",
            "required": ["document"],
            "properties": {
                "document": {"type": "object"},
                "min_length": {"type": "number", "minimum": 0},
            },
        },
        output_schema={"type": "object"},
        long_running=True,
    )

    def validate(self, inputs, context):
        if not getattr(inputs.get("document"), "is_crown_trace", False):
            raise ValueError("请先追踪冠根。")

    def run(self, inputs, context, reporter, cancel):
        try:
            result = get_facade().analyze_crown_laterals(
                inputs["document"],
                min_length=inputs.get("min_length"),
                progress=reporter.progress,
                check_cancel=cancel.raise_if_cancelled,
            )
        except OSError:
            return ToolResult(status="failed", error="冠根掩码缺失或已更改，请重新追踪。")
        except ValueError as exc:
            return ToolResult(status="failed", error=str(exc))
        cancel.raise_if_cancelled()
        return vector_result(inputs, result.document, "主侧根分析完成")
