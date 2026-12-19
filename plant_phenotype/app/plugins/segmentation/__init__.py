"""图像分割插件。"""
from .. import BuiltinPlugin
from ...plugin_api import PluginManifest


def get_plugin() -> BuiltinPlugin:
    from .tab import SegmentationTab
    from .tools import BatchPredictTool, PreviewTool, DetectionPredictTool

    return BuiltinPlugin(
        manifest=PluginManifest("builtin.segmentation", "图像分割", "0.1.0", "单张预览与批量分割"),
        order=30,
        tab=SegmentationTab,
        tools=(BatchPredictTool, PreviewTool, DetectionPredictTool),
    )
