"""数据标注插件。"""
from .. import BuiltinPlugin
from ...plugin_api import PluginManifest


def get_plugin() -> BuiltinPlugin:
    from .tab import AnnotationTab
    from .tools import TileDirectoryTool, ReassembleTilesTool

    return BuiltinPlugin(
        manifest=PluginManifest("builtin.annotation", "数据标注", "0.1.0", "画布标注、切块与 SAM2 点提示"),
        order=10,
        tab=AnnotationTab,
        tools=(TileDirectoryTool, ReassembleTilesTool),
    )
