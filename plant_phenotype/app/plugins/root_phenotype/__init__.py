"""根系表型插件。"""
from .. import BuiltinPlugin
from ...plugin_api import PluginManifest


def get_plugin() -> BuiltinPlugin:
    from .tab import RootPhenotypeTab
    from .tools import RootAnalyzeSelectedRootsTool, RootAnalyzePipelineTool

    return BuiltinPlugin(
        manifest=PluginManifest("builtin.root_phenotype", "根系表型", "0.1.0", "骨架、拓扑与统计"),
        order=40,
        tab=RootPhenotypeTab,
        tools=(RootAnalyzeSelectedRootsTool, RootAnalyzePipelineTool),
    )
