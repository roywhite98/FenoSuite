"""内置插件共享的页面和工具注册逻辑。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..plugin_api import PlatformApp, PluginManifest
from ..tab_manager import TabContribution
from ..tool_api import Tool

if TYPE_CHECKING:
    from PyQt6.QtWidgets import QWidget


@dataclass(frozen=True)
class BuiltinPlugin:
    manifest: PluginManifest
    order: int
    tab: type[QWidget]
    tools: tuple[type[Tool], ...]

    def register(self, app: PlatformApp) -> None:
        app.register_tab(TabContribution(
            id=f"{self.manifest.id}.workspace",
            title=self.manifest.name,
            factory=lambda app, parent=None: self.tab(parent=parent, platform_app=app),
            order=self.order,
        ))
        for tool in self.tools:
            app.register_tool(tool())
