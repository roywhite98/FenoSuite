"""模型训练插件。"""
from .. import BuiltinPlugin
from ...plugin_api import PluginManifest


def get_plugin() -> BuiltinPlugin:
    from .tab import TrainingTab
    from .tools import LocalTrainTool, SSHTrainTool, SSHCheckTool, AutoPreflightTool, AutoTrainTool, AutoAttachTool, DetectionTrainTool

    return BuiltinPlugin(
        manifest=PluginManifest("builtin.training", "模型训练", "0.1.0", "本地或 SSH 远程模型训练"),
        order=20,
        tab=TrainingTab,
        tools=(LocalTrainTool, SSHTrainTool, SSHCheckTool, AutoPreflightTool, AutoTrainTool, AutoAttachTool, DetectionTrainTool),
    )
