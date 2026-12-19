# -*- coding: utf-8 -*-
"""统一主窗口：由内置插件注册工作区 Tab，仅在跨页时提示后台任务进度。"""
from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import QSettings, Qt
from PyQt6.QtGui import QIcon
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QMainWindow,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from plant_phenotype.gui.i18n import LANGUAGES, SETTING, language, set_language, tr, translate_ui
from plant_phenotype.gui.theme import window_title
from plant_phenotype.app.plugin_api import PlatformApp
from plant_phenotype.datasets.paths import workspace_root
from plant_phenotype.app.plugin_loader import load_builtin_plugins
from plant_phenotype.app.task_models import TaskState
from plant_phenotype.app.task_runner import QtTaskRunner

ROOT = Path(__file__).resolve().parents[1]
_HIDDEN_WORKSPACES = frozenset({
    "builtin.root_phenotype.workspace",
    "builtin.root_phenotype_beta.workspace",
})


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        set_language(QSettings().value(SETTING, "en"), remember=False)
        QApplication.setWindowIcon(QIcon(str(ROOT / "resources" / "icons" / "app.ico")))
        screen = QApplication.primaryScreen()
        if screen is not None:
            ag = screen.availableGeometry()
            w = max(960, min(int(ag.width() * 0.9), ag.width()))
            h = max(600, min(int(ag.height() * 0.9), ag.height()))
            self.resize(w, h)
        else:
            self.resize(1280, 750)
        self.setMinimumSize(800, 500)

        self._platform_app = PlatformApp(statistics_path=workspace_root() / "statistics" / "tables.sqlite3")
        self.destroyed.connect(self._platform_app.statistics.close)
        self._task_runner = QtTaskRunner(self._platform_app.tools, self._platform_app.context, self)
        self._platform_app.set_task_runner(self._task_runner)
        load_builtin_plugins(self._platform_app)
        self._platform_app.viewers.register_builtin_qt_viewers()

        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)

        self._tabs = QTabWidget()
        self._tabs.setDocumentMode(True)
        self._language = QComboBox()
        self._language.setObjectName("languageSelector")
        self._language.setAccessibleName("Language / 语言")
        for code, title in LANGUAGES.items():
            self._language.addItem(title, code)
        self._language.setCurrentIndex(self._language.findData(language()))
        self._tabs.setCornerWidget(self._language, Qt.Corner.TopRightCorner)
        self._tab_by_id = self._platform_app.tabs.populate_workspace(
            self._tabs, self._platform_app, self, hidden=_HIDDEN_WORKSPACES
        )
        layout.addWidget(self._tabs)
        self._language.currentIndexChanged.connect(self._change_language)
        self._active_tasks: dict[str, tuple[QWidget, TaskState]] = {}
        self._tabs.currentChanged.connect(self._update_background_progress)
        self._task_runner.task_state_changed.connect(self._on_task_state_changed)
        self._translate()

    def _change_language(self) -> None:
        set_language(self._language.currentData())
        self._translate()

    def _translate(self) -> None:
        title = window_title()
        QApplication.setApplicationDisplayName(title)
        self.setWindowTitle(title)
        translate_ui(self)
        for widget in self.findChildren(QWidget):
            refresh = getattr(widget, "retranslate_data", None)
            if refresh is not None:
                refresh()
        self._update_background_progress()

    @property
    def platform_app(self) -> PlatformApp:
        return self._platform_app

    def _on_task_state_changed(self, state: TaskState) -> None:
        # The runner emits queued synchronously, before run_tool returns to the page.
        if state.status == "queued":
            # Saving predictions can start automatically after the user switches tabs.
            owner = self.tab_segmentation() if state.tool_id == "datasets.import_predictions" else self._tabs.currentWidget()
            self._active_tasks[state.id] = (owner, state)
        elif state.status == "running" and state.id in self._active_tasks:
            owner, _ = self._active_tasks[state.id]
            self._active_tasks[state.id] = (owner, state)
        else:
            self._active_tasks.pop(state.id, None)
        self._update_background_progress()

    def _update_background_progress(self) -> None:
        messages = []
        for owner, state in self._active_tasks.values():
            if owner is self._tabs.currentWidget():
                continue
            progress = tr("排队中" if state.status == "queued" else "运行中…")
            if state.progress is not None:
                progress = f"{state.progress:.0%}"
            messages.append(f"{tr(state.title)} · {progress}")
        bar = self.statusBar()
        if messages:
            bar.showMessage("    ".join(messages))
            bar.show()
        else:
            bar.clearMessage()
            bar.hide()

    def tab_annotation(self) -> QWidget | None:
        return self._tab_by_id.get("builtin.annotation.workspace")

    def tab_training(self) -> QWidget | None:
        return self._tab_by_id.get("builtin.training.workspace")

    def tab_segmentation(self) -> QWidget | None:
        return self._tab_by_id.get("builtin.segmentation.workspace")

    def tab_roi(self) -> QWidget:
        return self._tab_by_id["builtin.roi.workspace"]

    def tab_root_phenotype(self) -> QWidget | None:
        return self._tab_by_id.get("builtin.root_phenotype.workspace")

    def tab_root_phenotype_beta(self) -> QWidget | None:
        return self._tab_by_id.get("builtin.root_phenotype_beta.workspace")

    def tab_dicot_roots(self):
        return self._tab_by_id.get("builtin.dicot_roots.workspace")

    def tab_crown_roots(self) -> QWidget | None:
        return self._tab_by_id.get("builtin.crown_roots.workspace")

    def tab_statistics(self) -> QWidget:
        return self._tab_by_id["builtin.statistics.workspace"]

    def closeEvent(self, event) -> None:
        training = self.tab_training()
        if training is not None:
            training.detach_remote()
        if self._task_runner is not None:
            self._task_runner.wait_all()
        for i in range(self._tabs.count()):
            w = self._tabs.widget(i)
            if w is not None and hasattr(w, "wait_workers"):
                w.wait_workers()
        super().closeEvent(event)
