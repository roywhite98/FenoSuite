"""Read-only measurement grid with spreadsheet-compatible clipboard data."""

from __future__ import annotations

from html import escape
import re

from PyQt6.QtCore import QAbstractTableModel, QMimeData, QModelIndex, Qt, pyqtSignal
from PyQt6.QtGui import QKeySequence
from PyQt6.QtWidgets import QApplication, QMenu, QTableView

from plant_phenotype.gui.i18n import language, tr


_STATES = {
    "complete": "完整",
    "pending": "待确认",
    "auto": "自动",
    "confirmed": "已确认",
    "boundary": "边界截断",
}
_LABELS = {
    "level": "级次",
    "name": "名称",
    "level_name": "名称",
    "count": "根数",
    "total_length": "总根长",
    "avg_length": "平均根长",
    "avg_diameter": "平均直径",
    "length": "长度",
    "diameter": "直径",
    "curvature": "曲率",
    "avg_branch_angle_deg": "平均分支角 (°)",
    "value": "数值",
    "unit": "单位",
    "diameter_class": "径级区间",
    "length_ratio_pct": "占比 (%)",
    "surface_area": "表面积",
    "projected_area": "投影面积",
    "volume": "体积",
}


def _header(name, root_table):
    name = str(name)
    if root_table:
        name = _LABELS.get(name, name)
    base, sep, unit = name.partition(" (")
    if not root_table:
        return tr(base) + sep + unit
    match = re.fullmatch(r"(length|surface_area|projected_area|volume)_(px|mm)([23]?)", base)
    if match:
        base, unit, power = match.groups()
        sep = " ("
        unit += {"2": "²", "3": "³", "": ""}[power] + ")"
    return tr(_LABELS.get(base, base)) + sep + unit


class TableModel(QAbstractTableModel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.headers = []
        self.rows = []

    def load(self, payload, *, root_table=False):
        self.beginResetModel()
        columns = payload["columns"] if payload else []
        data = payload["data"] if payload else []
        if root_table and {"zh_name", "en_name", "value", "unit"}.issubset(columns):
            fields = [columns.index(k) for k in (language() + "_name", "value", "unit")]
            self.headers = [tr(k) for k in ("指标", "数值", "单位")]
            self.rows = [[row[i] for i in fields] for row in data]
        else:
            self.headers = [_header(c, root_table) for c in columns]
            self.rows = data
            for i, key in enumerate(columns):
                if root_table and key in ("状态", "完整性", "level_name", "name"):
                    for row in data:
                        val = row[i]
                        if isinstance(val, str):
                            row[i] = tr(_STATES.get(val, val))
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.rows)

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.headers)

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if role == Qt.ItemDataRole.DisplayRole:
            return (
                self.headers[section]
                if orientation == Qt.Orientation.Horizontal
                else str(section + 1)
            )

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        val = self.rows[index.row()][index.column()]
        if role == Qt.ItemDataRole.DisplayRole:
            return (
                format(val, ".8g") if isinstance(val, float) else ("" if val is None else str(val))
            )
        if role == Qt.ItemDataRole.TextAlignmentRole and isinstance(val, (int, float)):
            return Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        if role == Qt.ItemDataRole.ToolTipRole and val is not None:
            return str(val)


def spreadsheet_value(value):
    if isinstance(value, (int, float)):
        return value
    if value is None:
        return ""
    text = re.sub(r"[\r\n\t]+", " ", str(value))
    if text.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + text
    return text


class StatisticsGrid(QTableView):
    copied = pyqtSignal(int, int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setModel(TableModel(self))
        self.setSelectionMode(self.SelectionMode.ExtendedSelection)
        self.setSelectionBehavior(self.SelectionBehavior.SelectItems)
        self.setEditTriggers(self.EditTrigger.NoEditTriggers)
        self.setAlternatingRowColors(True)
        self.setWordWrap(False)
        self.horizontalHeader().setMinimumSectionSize(82)
        self.horizontalHeader().setResizeContentsPrecision(120)
        self.verticalHeader().setDefaultSectionSize(32)

    def load(self, payload, *, root_table=False):
        self.model().load(payload, root_table=root_table)
        self.resizeColumnsToContents()
        self.scrollToTop()

    def copy_cells(self, whole=False):
        model = self.model()
        if not model.rows:
            return
        if whole:
            rows = [model.headers, *model.rows]
        else:
            selection = self.selectionModel().selection()
            if not selection:
                return
            top = min(s.top() for s in selection)
            bottom = max(s.bottom() for s in selection)
            left = min(s.left() for s in selection)
            right = max(s.right() for s in selection)
            rows = [[""] * (right - left + 1) for _ in range(bottom - top + 1)]
            for rect in selection:
                for r in range(rect.top(), rect.bottom() + 1):
                    rows[r - top][rect.left() - left : rect.right() - left + 1] = model.rows[r][
                        rect.left() : rect.right() + 1
                    ]
        lines = []
        html = ["<table>"]
        for i, row in enumerate(rows):
            tag = "th" if whole and not i else "td"
            cells = [str(spreadsheet_value(v)) for v in row]
            lines.append("\t".join(cells))
            html.append("<tr>" + "".join(f"<{tag}>{escape(c)}</{tag}>" for c in cells) + "</tr>")
        mime = QMimeData()
        mime.setText("\r\n".join(lines))
        mime.setHtml("".join(html) + "</table>")
        QApplication.clipboard().setMimeData(mime)
        self.copied.emit(len(rows), len(rows[0]))

    def keyPressEvent(self, event):
        if event.matches(QKeySequence.StandardKey.Copy):
            self.copy_cells()
            event.accept()
            return
        super().keyPressEvent(event)

    def add_context_actions(self, menu: QMenu):
        menu.addAction(tr("复制选区"), self.copy_cells).setEnabled(
            self.selectionModel().hasSelection()
        )
        menu.addAction(tr("复制整表"), lambda: self.copy_cells(True))
        menu.addSeparator()
        menu.addAction(tr("全选"), self.selectAll)
