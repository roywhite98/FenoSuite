"""Workspace-wide statistics browser."""

from ...plugin_api import PluginManifest
from .. import BuiltinPlugin


def get_plugin() -> BuiltinPlugin:
    from .tab import StatisticsTab

    return BuiltinPlugin(
        manifest=PluginManifest(
            "builtin.statistics", "统计数据", "0.1.0", "管理各模块生成的统计表格"
        ),
        order=60,
        tab=StatisticsTab,
        tools=(),
    )
