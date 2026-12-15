"""根系表型beta插件。"""
from .. import BuiltinPlugin
from ...plugin_api import PluginManifest


def get_plugin() -> BuiltinPlugin:
    from .tab import RootPhenotypeBetaTab
    from .tools import RootVectorAnalyzeTool, RootVectorResolveTool

    return BuiltinPlugin(
        manifest=PluginManifest("builtin.root_phenotype_beta", "根系表型beta", "0.1.0", "方向场辅助的矢量根系与父子关系解析"),
        order=45,
        tab=RootPhenotypeBetaTab,
        tools=(RootVectorAnalyzeTool, RootVectorResolveTool),
    )
