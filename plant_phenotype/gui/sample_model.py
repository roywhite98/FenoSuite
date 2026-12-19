"""Virtual sample rows shared by the dataset table and the tool sidebars."""
from __future__ import annotations

from collections.abc import Callable

from PyQt6.QtCore import QAbstractTableModel, QModelIndex, Qt
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import QAbstractItemView, QHeaderView, QTableView

from plant_phenotype.datasets.schema import SPLITS, STATUS_LABELS, Sample, split_label
from plant_phenotype.datasets.store import Dataset
from .i18n import tr

_HEADERS = ("原图", "掩码", "划分", "状态", "尺寸")
STATUS_COLORS = {
    "unlabeled": QColor(140, 140, 140),
    "annotated": QColor(30, 140, 60),
    "predicted": QColor(200, 120, 0),
}
_SPLIT_COLORS = {"train": QColor(30, 110, 200), "val": QColor(190, 120, 0), "test": QColor(150, 60, 180)}


class SampleModel(QAbstractTableModel):
    """Store row references and an ID index, formatting cells only when Qt asks."""

    def __init__(self, parent, *, compact: bool = False, show_tooltips: bool = True):
        super().__init__(parent)
        self._compact = compact
        self._show_tooltips = show_tooltips
        self._dataset_id = None
        self._samples: list[Sample] = []
        self._rows: dict[str, int] = {}
        self._issues: set[str] = set()
        self._dimensions = (0, 0)
        self._hint = ""

    def refresh(self, ds: Dataset | None, key: str, *, split: str = "all", search: str = "",
                issues: set[str] | None = None, predicate: Callable[[Sample], bool] | None = None,
                uncertainty_first: bool = False, empty_hint: str = "") -> None:
        issues = issues or set()
        rows = []
        for s in ds.samples if ds is not None else ():
            if predicate and not predicate(s):
                continue
            if search and search not in s.image_name.lower():
                continue
            if split != "all" and (s.split or "") != split:
                continue
            if key == "annotated" and not (s.has_annotation and s.status == "annotated"):
                continue
            if key == "unlabeled" and s.has_annotation:
                continue
            if key == "predicted" and s.status != "predicted":
                continue
            if key == "issues" and s.id not in issues:
                continue
            rows.append(s)
        if uncertainty_first:
            rows.sort(key=lambda s: (s.uncertainty is None, -(s.uncertainty or 0.0)))
        did = ds.id if ds is not None else None
        hint = empty_hint if ds is not None and not rows else ""
        # Status/label updates normally leave the row mapping unchanged. Keep
        # the current index, multi-selection and scroll position in that case.
        unchanged = (self._dataset_id == did and hint == self._hint and len(rows) == len(self._samples)
                     and all(self._rows.get(s.id) == i for i, s in enumerate(rows)))
        if not unchanged:
            self.beginResetModel()
            self._dataset_id = did
            self._rows = {s.id: i for i, s in enumerate(rows)}
            self._hint = hint
        self._samples = rows
        self._issues = issues
        if not self._compact:
            # Measure once per dataset refresh, independent of scroll position.
            samples = ds.samples if ds else ()
            self._dimensions = (max((s.width or 0 for s in samples), default=0),
                                max((s.height or 0 for s in samples), default=0))
        if unchanged:
            self._notify_data()
        else:
            self.endResetModel()

    def _notify_data(self) -> None:
        if self.rowCount():
            self.dataChanged.emit(self.index(0, 0), self.index(self.rowCount() - 1, self.columnCount() - 1))

    def column_examples(self, column):
        if column == 2:
            return SPLITS
        if column == 3:
            suffix = " ⚠" if self._issues else ""
            return [tr(label) + suffix for label in STATUS_LABELS.values()]
        if column == 4 and self._dimensions[0]:
            return ["×".join("8" * len(str(n)) for n in self._dimensions)]
        return ()

    def retranslate(self) -> None:
        self.headerDataChanged.emit(Qt.Orientation.Horizontal, 0, self.columnCount() - 1)
        self._notify_data()

    def row_for(self, sample_id: str) -> int | None:
        return self._rows.get(sample_id)

    def sample_at(self, row: int) -> Sample | None:
        return self._samples[row] if 0 <= row < len(self._samples) else None

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self._samples) + bool(self._hint)

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else (1 if self._compact else len(_HEADERS))

    def flags(self, index):
        if self._hint or not index.isValid():
            return Qt.ItemFlag.NoItemFlags
        return Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if (orientation == Qt.Orientation.Horizontal and role == Qt.ItemDataRole.DisplayRole
                and 0 <= section < len(_HEADERS)):
            return tr(_HEADERS[section])

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        s = self.sample_at(index.row())
        if s is None:
            return tr(self._hint) if self._hint and role == Qt.ItemDataRole.DisplayRole else None
        col = index.column()
        if role == Qt.ItemDataRole.UserRole and col == 0:
            return s.id
        if role == Qt.ItemDataRole.ForegroundRole:
            if self._compact or col == 3:
                return STATUS_COLORS.get(s.status)
            if col == 2:
                return _SPLIT_COLORS.get(s.split)
        if role == Qt.ItemDataRole.ToolTipRole and self._show_tooltips:
            if self._compact:
                tip = f"{s.image_name}\n{s.id} · {tr(STATUS_LABELS.get(s.status, s.status))} · {tr(split_label(s.split))}"
                if s.uncertainty is not None:
                    tip += f" · {tr('不确定性 {}', f'{s.uncertainty:.3f}')}"
                return tip
            if col == 0:
                return s.image_name + "\n" + tr("{}\n来源: {}", s.id, s.source or "")
            if col == 1 and s.mask:
                return s.mask
            if col == 2:
                return tr(split_label(s.split))
        if role != Qt.ItemDataRole.DisplayRole:
            return None
        if self._compact:
            suffix = f" [{s.uncertainty:.2f}]" if s.uncertainty is not None else ""
            return f"● {s.image_name}{suffix}"
        if col == 0:
            return s.image_name
        if col == 1:
            if s.mask:
                return s.mask.rsplit("/", 1)[-1]
            return tr("{} 个实例", len(s.instances)) if s.instances else "—"
        if col == 2:
            return s.split or "—"
        if col == 3:
            return tr(STATUS_LABELS.get(s.status, s.status)) + (" ⚠" if s.id in self._issues else "")
        if col == 4:
            return f"{s.width}×{s.height}" if s.width else ""


class _SampleIndex(QModelIndex):
    """Expose read-only item access for existing widget clients, on demand."""

    def __init__(self, view, row: int, column: int):
        super().__init__(view.model().index(row, column))
        self._selection = view.selectionModel()

    def text(self) -> str:
        return self.data(Qt.ItemDataRole.DisplayRole)

    def isSelected(self) -> bool:
        return self._selection.isSelected(self)


class SampleTableView(QTableView):
    def __init__(self, *, compact: bool = False, show_tooltips: bool = True):
        super().__init__()
        self._compact = compact
        self.setModel(SampleModel(self, compact=compact, show_tooltips=show_tooltips))
        # Zero means visible rows, but Qt scans every row on a hidden tab.
        # Bound the work even when another tool is active during a refresh.
        self.horizontalHeader().setResizeContentsPrecision(32)
        self.verticalHeader().hide()
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setWordWrap(False)
        self.setTextElideMode(Qt.TextElideMode.ElideRight)
        if compact:
            self.setProperty("mdRole", "sampleList")
            self.horizontalHeader().hide()
            self.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
            self.verticalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
            self.verticalHeader().setDefaultSectionSize(max(24, self.fontMetrics().height() + 4))
            self.setShowGrid(False)
            self.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)

    def sizeHintForColumn(self, column):
        if self._compact or column < 2:
            return super().sizeHintForColumn(column)
        metrics = self.fontMetrics()
        samples = self.model().column_examples(column)
        return max((metrics.horizontalAdvance(text) for text in samples), default=0) + 12

    def item(self, row, column=0):
        index = _SampleIndex(self, row, column)
        return index if index.isValid() else None

    def rowCount(self):
        return self.model().rowCount()

    count = rowCount

    def columnCount(self):
        return self.model().columnCount()

    def currentRow(self):
        return self.currentIndex().row()

    def setCurrentRow(self, row):
        self.setCurrentIndex(self.model().index(row, 0))
