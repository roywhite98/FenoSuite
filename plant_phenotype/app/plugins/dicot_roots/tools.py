"""Run primary and lateral analysis as one cancellable transaction."""

from dataclasses import replace

from ...task_models import ToolResult, ToolSpec
from ..crown_roots.tools import DrawCrownTool
from ..root_phenotype_beta.tools import vector_result


class DrawPrimaryTool(DrawCrownTool):
    dicot = True
    spec = replace(DrawCrownTool.spec, id="root.vector.draw_primary", name="绘制主根", category="dicot_roots")


class DicotTool:
    spec = ToolSpec(
        id="root.vector.dicot",
        name="双子叶根系",
        category="dicot_roots",
        description="追踪唯一主根及一级侧根",
        long_running=True,
        input_schema={
            "type": "object",
            "required": ["mask_path"],
            "properties": {"mask_path": {"type": "string"}},
        },
        output_schema={"type": "object"},
    )

    def validate(self, inputs, context):
        if not inputs.get("mask_path"):
            raise ValueError("请选择有效的掩码文件")

    def run(self, inputs, context, reporter, cancel):
        from plant_phenotype.root_phenotype.vector.dicot import analyze_dicot

        try:
            doc = analyze_dicot(
                inputs["mask_path"],
                original_image_path=inputs.get("original_image_path"),
                config=inputs.get("config"),
                constraints=inputs.get("constraints"),
                previous=inputs.get("previous"),
                lateral_only=inputs.get("lateral_only"),
                document_id=inputs.get("document_id"),
                progress=reporter.progress,
                check_cancel=cancel.raise_if_cancelled,
            )
        except (ValueError, OSError) as exc:
            return ToolResult(status="failed", error=str(exc))
        cancel.raise_if_cancelled()
        return vector_result(inputs, doc, "主侧根分析完成")
