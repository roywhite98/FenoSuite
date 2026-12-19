"""多株根系 ROI 选取。"""
from .. import BuiltinPlugin
from ...plugin_api import PluginManifest


def get_plugin() -> BuiltinPlugin:
    from .tab import RoiTab
    from .tools import DetectRootsTool, ExportRoisTool

    return BuiltinPlugin(
        manifest=PluginManifest("builtin.roi", "ROI", "0.1.0", "框选或检测多株根系，分别裁剪原图和掩码"),
        order=35,
        tab=RoiTab,
        tools=(DetectRootsTool, ExportRoisTool),
    )
