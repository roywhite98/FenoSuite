"""单株冠根识别工作区。"""

from .. import BuiltinPlugin
from ...plugin_api import PluginManifest


def get_plugin() -> BuiltinPlugin:
    from .tab import CrownRootsTab
    from .tools import CrownLateralTool, CrownTraceTool, DrawCrownTool

    return BuiltinPlugin(
        manifest=PluginManifest(
            "builtin.crown_roots", "冠根识别", "0.1.0", "自动定位或圈选茎基，追踪冠根"
        ),
        order=50,
        tab=CrownRootsTab,
        tools=(CrownTraceTool, CrownLateralTool, DrawCrownTool),
    )
