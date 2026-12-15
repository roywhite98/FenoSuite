"""数据集插件。"""
from .. import BuiltinPlugin
from ...plugin_api import PluginManifest


def get_plugin() -> BuiltinPlugin:
    from .tab import DatasetsTab
    from .tools import ALL_TOOLS

    return BuiltinPlugin(
        manifest=PluginManifest("builtin.datasets", "数据集", "0.1.0", "多数据集存储、配对、标签映射、校验与格式转换"),
        order=5,
        tab=DatasetsTab,
        tools=ALL_TOOLS,
    )
