"""Manage named measurement tables from all workspaces."""

from __future__ import annotations

import logging
import sqlite3
from functools import partial
from pathlib import Path

from PyQt6.QtCore import QSignalBlocker, Qt, QTimer
from PyQt6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMenu,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QStackedWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)
from plant_phenotype.gui.i18n import set_text, tr
from .grid import StatisticsGrid, spreadsheet_value
from .sources import publish_task

_GROUP_ROLE = Qt.ItemDataRole.UserRole + 1


class _StatisticsTree(QTreeWidget):
    def mousePressEvent(self, event):
        # The context menu selects table rows itself. A group must not clear the preview.
        if event.button() == Qt.MouseButton.RightButton:
            event.accept()
            return
        super().mousePressEvent(event)


class StatisticsTab(QWidget):
    def __init__(self, parent=None, platform_app=None):
        super().__init__(parent)
        self.store = platform_app.statistics
        self.current = None
        self.entries = {}
        outer = QVBoxLayout(self)
        outer.setContentsMargins(12, 10, 12, 10)
        split = QSplitter()
        split.setChildrenCollapsible(False)
        outer.addWidget(split)
        left = QWidget()
        nav = QVBoxLayout(left)
        nav.setContentsMargins(0, 0, 8, 0)
        self.source = QComboBox()
        self.source.setProperty("dataItems", True)
        self.search = QLineEdit()
        self.search.setPlaceholderText("搜索表名或样本")
        self.search.setClearButtonEnabled(True)
        self.tree = _StatisticsTree()
        self.tree.setHeaderHidden(True)
        self.tree.setIndentation(15)
        self.tree.setMinimumWidth(215)
        self.tree.setAlternatingRowColors(False)
        nav.addWidget(self.source)
        nav.addWidget(self.search)
        nav.addWidget(self.tree, 1)
        self.rename_btn = QPushButton("重命名")
        self.clear_btn = QPushButton("清空工作区")
        nav.addWidget(self.rename_btn)
        nav.addWidget(self.clear_btn)
        split.addWidget(left)

        right = QWidget()
        content = QVBoxLayout(right)
        content.setContentsMargins(8, 0, 0, 0)
        self.title = QLabel()
        self.title.setTextFormat(Qt.TextFormat.PlainText)
        font = self.title.font()
        font.setBold(True)
        font.setPointSizeF(max(12, font.pointSizeF() + 2))
        self.title.setFont(font)
        self.title.setMinimumWidth(0)
        self.title.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        toolbar = QHBoxLayout()
        toolbar.addWidget(self.title, 1)
        self.copy_btn = QPushButton("复制选区")
        self.copy_btn.setToolTip("复制选中的单元格 (Ctrl+C)")
        self.all_btn = QPushButton("复制整表")
        self.all_btn.setToolTip("复制所有数据和列标题，可直接粘贴到 Excel")
        self.all_btn.setProperty("mdRole", "filled")
        self.export_btn = QPushButton("导出 Excel")
        for button in (self.copy_btn, self.all_btn, self.export_btn):
            toolbar.addWidget(button)
        content.addLayout(toolbar)
        self.pages = QStackedWidget()
        self.grid = StatisticsGrid()
        self.empty = QLabel()
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty.setWordWrap(True)
        self.pages.addWidget(self.empty)
        self.pages.addWidget(self.grid)
        content.addWidget(self.pages, 1)
        self.status = QLabel()
        self.status.setProperty("mdRole", "caption")
        content.addWidget(self.status)
        split.addWidget(right)
        split.setStretchFactor(1, 1)
        split.setSizes([278, 1000])

        self.tree.currentItemChanged.connect(self._open)
        for view in (self.tree, self.grid):
            view.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            view.customContextMenuRequested.connect(partial(self._table_context_menu, view))
        self.source.currentIndexChanged.connect(self._list)
        self.search.textChanged.connect(self._list)
        self.grid.selectionModel().selectionChanged.connect(self._selection)
        self.copy_btn.clicked.connect(self.grid.copy_cells)
        self.all_btn.clicked.connect(lambda: self.grid.copy_cells(True))
        self.export_btn.clicked.connect(self._export)
        self.rename_btn.clicked.connect(self._rename)
        self.clear_btn.clicked.connect(self._clear_workspace)
        self.grid.copied.connect(self._copied)
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self._reset_status)
        self.store.changed.connect(self.refresh)
        self.store.error.connect(self._error)
        if platform_app.tasks is not None:
            platform_app.tasks.task_state_changed.connect(self._task)
        self.refresh()

    def _task(self, state):
        if state.status in ("success", "cancelled"):
            try:
                publish_task(self.store, state)
            except Exception as exc:
                logging.exception("Unable to read result table")
                self._error(str(exc))

    def _error(self, message):
        self._show_status("统计表格处理失败：{}", message)
        self.status.setToolTip(message)

    def _show_status(self, text, *args):
        self.timer.stop()
        set_text(self.status, text, *args)
        self.status.show()

    def _reset_status(self):
        if self.store.warning:
            self._show_status("无法打开工作区统计库，表格仅保留在本次会话。")
            self.status.setToolTip(self.store.warning)
        else:
            self.status.clear()
            self.status.setToolTip("")
            self.status.hide()

    def _copied(self, rows, cols):
        self._show_status("已复制 {} 行 × {} 列", rows, cols)
        self.timer.start(3000)

    def _selection(self):
        self.copy_btn.setEnabled(self.grid.selectionModel().hasSelection())

    def retranslate_data(self):
        self.refresh()

    def refresh(self):
        self.entries = {r["id"]: r for r in self.store.entries()}
        self.clear_btn.setEnabled(bool(self.entries))
        if not self.isVisible() and not self.search.text() and self.source.currentData() is None:
            self.current = None
        active = self.source.currentData()
        with QSignalBlocker(self.source):
            self.source.clear()
            self.source.addItem(tr("全部来源"), None)
            for name in sorted({r["source"] for r in self.entries.values()}, key=tr):
                self.source.addItem(tr(name), name)
            self.source.setCurrentIndex(max(0, self.source.findData(active)))
        self._list()

    @staticmethod
    def _name(entry):
        return entry["alias"] or tr(entry["kind"])

    def _list(self):
        needle = self.search.text().strip().casefold()
        module = self.source.currentData()
        groups = {}
        first = target = None
        with QSignalBlocker(self.tree):
            self.tree.clear()
            for key, r in self.entries.items():
                if module and module != r["source"]:
                    continue
                name = self._name(r)
                group = tr(r["source"]) + " · " + (Path(r["sample"]).name or r["sample"])
                if needle and needle not in (group + " " + name + " " + r["sample"]).casefold():
                    continue
                pair = (r["source"], r["sample"])
                if pair not in groups:
                    header = QTreeWidgetItem(self.tree, [group])
                    header.setData(0, _GROUP_ROLE, pair)
                    header.setToolTip(0, r["sample"])
                    header.setFlags(header.flags() & ~Qt.ItemFlag.ItemIsSelectable)
                    font = header.font(0)
                    font.setBold(True)
                    header.setFont(0, font)
                    header.setExpanded(True)
                    groups[pair] = header
                item = QTreeWidgetItem(groups[pair], [name])
                item.setData(0, Qt.ItemDataRole.UserRole, key)
                item.setToolTip(0, name + " · " + r["updated"][:19])
                if first is None:
                    first = item
                if key == self.current:
                    target = item
            self.tree.setCurrentItem(target or first)
        self._open(target or first)

    def _open(self, item):
        self.current = item.data(0, Qt.ItemDataRole.UserRole) if item else None
        r = self.entries.get(self.current)
        for button in (self.rename_btn, self.all_btn, self.export_btn):
            button.setEnabled(r is not None)
        self.pages.setCurrentWidget(self.grid if r else self.empty)
        if r:
            self.title.setText(self._name(r))
            self.title.setToolTip(self.title.text())
            self.grid.load(
                self.store.read(self.current),
                root_table=r["source"] in ("根系表型", "根系表型beta", "冠根识别", "双子叶根系"),
            )
        else:
            self.title.clear()
            self.title.setToolTip("")
            self.grid.load(None)
            set_text(
                self.empty,
                "没有匹配的表格"
                if self.entries
                else "暂无统计表格",
            )
        self._selection()
        self._reset_status()

    def _table_context_menu(self, view, pos):
        group = None
        if view is self.tree:
            item = self.tree.itemAt(pos)
            if item is None:
                return
            group = item.data(0, _GROUP_ROLE)
            if group is None:
                self.tree.setCurrentItem(item)
        entry = self.entries.get(self.current)
        if group is None and entry is None:
            return
        menu = QMenu(view)
        if view is self.grid:
            self.grid.add_context_actions(menu)
            menu.addSeparator()
        rename = menu.addAction(tr("重命名")) if group is None else None
        remove = menu.addAction(tr("删除"))
        chosen = menu.exec(view.viewport().mapToGlobal(pos))
        menu.deleteLater()
        if chosen is None:
            return
        if group is not None:
            if chosen is remove:
                self._remove_group(group)
            return
        # Background results can rebuild the tree while the menu is open.
        if self.entries.get(self.current) != entry:
            return
        if chosen is rename:
            self._rename()
        elif chosen is remove:
            self._remove()

    def _rename(self):
        key = self.current
        entry = self.entries.get(key)
        if entry is None:
            return
        title, ok = QInputDialog.getText(self, tr("重命名"), tr("表格名称"), text=self.title.text())
        if ok and title.strip() and self.entries.get(key) == entry:
            try:
                self.store.rename(key, title)
            except sqlite3.Error as exc:
                self._error(str(exc))

    def _remove(self):
        key = self.current
        if key not in self.entries:
            return
        self._confirm_delete(
            tr("删除"),
            tr("从统计数据中移除「{}」？原始文件将保留。", self.title.text()),
            partial(self.store.remove, key),
        )

    def _remove_group(self, group):
        source, sample = group
        count = sum((r["source"], r["sample"]) == group for r in self.entries.values())
        if not count:
            return
        self._confirm_delete(
            tr("删除"),
            tr("删除「{} · {}」下的全部统计表（共 {} 张）？原始文件将保留。", tr(source), sample, count),
            partial(self.store.remove_group, source, sample),
        )

    def _clear_workspace(self):
        if not self.entries:
            return
        self._confirm_delete(
            tr("清空工作区"),
            tr("删除当前工作区的全部统计表（共 {} 张，含筛选隐藏项）？数据集和原始文件将保留。", len(self.entries)),
            self.store.clear,
        )
        if not self.entries:
            with QSignalBlocker(self.search):
                self.search.clear()

    def _confirm_delete(self, title, message, delete):
        entries = self.entries
        answer = QMessageBox.question(
            self, title, message, QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        if self.entries != entries:
            self._show_status("统计数据已更新，未执行删除。")
            return
        try:
            delete()
        except sqlite3.Error as exc:
            self._error(str(exc))

    def _export(self):
        if self.current is None:
            return
        from openpyxl import Workbook
        from openpyxl.styles import Font, PatternFill
        from openpyxl.utils import get_column_letter

        name = self.title.text().replace("/", "_").replace(chr(92), "_")
        model = self.grid.model()
        rows = [model.headers, *model.rows]
        path, _ = QFileDialog.getSaveFileName(
            self, tr("导出 Excel"), name + ".xlsx", "Excel (*.xlsx)"
        )
        if not path:
            return
        try:
            wb = Workbook()
            sheet = wb.active
            sheet.freeze_panes = "A2"
            for row in rows:
                sheet.append([spreadsheet_value(v) for v in row])
            for i, cell in enumerate(sheet[1], 1):
                cell.font = Font(bold=True, color="FFFFFF")
                cell.fill = PatternFill("solid", fgColor="264766")
                width = max(len(str(row[i - 1] or "").encode("utf-8")) for row in rows[:120])
                sheet.column_dimensions[get_column_letter(i)].width = min(55, max(14, width + 4))
            sheet.auto_filter.ref = sheet.dimensions
            wb.save(path)
            self._show_status("已保存: {}", path)
        except Exception as exc:
            self._error(str(exc))
