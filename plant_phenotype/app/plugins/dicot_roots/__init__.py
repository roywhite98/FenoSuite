"""Single-primary-root workspace."""

from .. import BuiltinPlugin
from ...plugin_api import PluginManifest


def get_plugin():
    from .tab import DicotRootsTab
    from .tools import DicotTool, DrawPrimaryTool

    return BuiltinPlugin(
        manifest=PluginManifest("builtin.dicot_roots", "双子叶根系", "0.1.0", "定位主根及一级侧根"),
        order=55,
        tab=DicotRootsTab,
        tools=(DicotTool, DrawPrimaryTool),
    )
