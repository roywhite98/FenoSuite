# -*- coding: utf-8 -*-
"""数据集管理页：数据集列表 → 样本列表 → 原图/掩码叠加预览，附 train/val/test 划分、标签管理、数据校验与格式转换。"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from plant_phenotype.gui.i18n import set_text, tr

from PyQt6.QtCore import QEvent, QItemSelectionModel, QSignalBlocker, Qt, QTimer
from PyQt6.QtGui import QColor, QFont, QIcon, QPalette, QPixmap
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from plant_phenotype.app.plugins.datasets.dialogs import (
    ImportDialog,
    MappingEditDialog,
    NewDatasetDialog,
    PairMasksDialog,
    SplitDialog,
    _progress_dialog,
)
from plant_phenotype.datasets import mask_io
from plant_phenotype.datasets.convert import CONVERSIONS, EXPORT_ENCODINGS, EXPORT_LAYOUTS
from plant_phenotype.datasets.schema import (
    BACKGROUND_ID,
    Sample,
    SPLITS,
    STATUS_LABELS,
    TASK_TYPE_LABELS,
    UNSPLIT_LABEL,
    split_label,
)
from plant_phenotype.datasets.store import Dataset, DatasetError, DatasetSummary
from plant_phenotype.datasets.validation import ISSUE_LABELS
from plant_phenotype.gui.image_loading import ImageQueue
from plant_phenotype.gui.names import NameLabel
from plant_phenotype.gui.sample_model import SampleTableView
from plant_phenotype.image_io import DEFAULT_IMAGE_EXTENSIONS
from .preview import Preview, PreviewCanvas, PreviewReader

_SAMPLE_FILTERS = (("all", "全部"), ("annotated", "已标注"), ("unlabeled", "未标注"),
                   ("predicted", "预测/候选"), ("issues", "有问题"))
_SPLIT_FILTERS = (("all", "全部划分"), *((s, split_label(s)) for s in SPLITS), ("", UNSPLIT_LABEL))


def _open_in_explorer(path: Path) -> None:
    if sys.platform == "win32":
        os.startfile(path)
    elif sys.platform == "darwin":
        subprocess.run(["open", str(path)], check=False)
    else:
        subprocess.run(["xdg-open", str(path)], check=False)


def _ro_item(text: str) -> QTableWidgetItem:
    item = QTableWidgetItem(text)
    item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
    return item


def _menu_icon(path: str, color: QColor) -> QIcon:
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="48" height="48" viewBox="0 0 24 24">'
           f'<path d="{path}" fill="none" stroke="{color.name()}" stroke-width="2" '
           'stroke-linecap="round" stroke-linejoin="round"/></svg>')
    pixmap = QPixmap()
    pixmap.loadFromData(svg.encode(), "SVG")
    return QIcon(pixmap)


class _DatasetMenu(QMenu):
    def __init__(self, view):
        super().__init__(view)
        self.setObjectName("datasetMenu")
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setToolTipsVisible(True)
        self._callbacks = {}

    def command(self, label, callback, icon, tip="", *, enabled=True, danger=False):
        role = QPalette.ColorRole.BrightText if danger else QPalette.ColorRole.WindowText
        action = self.addAction(_menu_icon(icon, self.palette().color(role)), tr(label))
        action.setEnabled(enabled)
        if tip:
            action.setToolTip(tr(tip))
        self._callbacks[action] = callback

    def delete_command(self, label, callback):
        self.addSeparator()
        self.command(label, callback, "M4 6H20 M9 6V3H15V6 M6 6 7 21H17L18 6 M10 10V17 M14 10V17",
                     danger=True)

    def choose(self, pos):
        action = self.exec(self.parentWidget().viewport().mapToGlobal(pos))
        self.deleteLater()
        return self._callbacks.get(action) if action and action.isEnabled() else None


class _DatasetInfo(QGroupBox):
    """Keep the directory height stable when the selection or counts change."""

    def __init__(self):
        super().__init__("数据集信息")
        grid = QGridLayout(self)
        grid.setVerticalSpacing(2)
        grid.setHorizontalSpacing(8)
        grid.setColumnStretch(1, 1)
        self.task = NameLabel()
        self.task.setProperty("mdRole", "caption")
        grid.addWidget(self.task, 0, 0, 1, 2)
        self.values = {}
        for fields in (
            ("图像数", "已标注", "已预测", "未标注", "前景类别"),
            tuple(split_label(k) for k in (*SPLITS, "")),
        ):
            grid.setRowMinimumHeight(grid.rowCount(), 4)
            for field in fields:
                row = grid.rowCount()
                caption = QLabel(field)
                caption.setProperty("mdRole", "caption")
                value = NameLabel()
                value.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                grid.addWidget(caption, row, 0)
                grid.addWidget(value, row, 1)
                self.values[field] = value

    def set_summary(self, summary: DatasetSummary | None) -> None:
        counts = {}
        if summary is None:
            self.setToolTip("")
            self.task.setText("—")
        else:
            self.setToolTip(f"ID: {summary.id}\n{summary.path}")
            self.task.setText(tr(TASK_TYPE_LABELS.get(summary.task_type, summary.task_type)))
            counts = {
                "图像数": summary.n_samples,
                "已标注": summary.n_annotated,
                "已预测": summary.n_predicted,
                "未标注": summary.n_samples - summary.n_annotated - summary.n_predicted,
                "前景类别": summary.n_classes,
                **{split_label(k): summary.n_splits.get(k, 0) for k in (*SPLITS, "")},
            }
        for field, value in self.values.items():
            value.setText(str(counts.get(field, "—")))


class DatasetsTab(QWidget):
    def __init__(self, parent=None, platform_app=None) -> None:
        super().__init__(parent)
        self._app = platform_app
        self._service = platform_app.datasets
        self._ds: Dataset | None = None
        self._issues: list[dict] = []
        self._usage: dict[int, dict[str, int]] | None = None
        self._task_id: str | None = None
        self._task_kind: str | None = None
        self._busy_widgets: list[QWidget] = []
        self._reload_pending = False
        self._refresh_summaries = False
        self._dataset_items: dict[str, QListWidgetItem] = {}
        self._summary: DatasetSummary | None = None
        self._marked_id: str | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(6)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        splitter.addWidget(self._build_dataset_column())
        splitter.addWidget(self._build_sample_column())
        splitter.addWidget(self._build_right_tabs())
        splitter.setSizes([250, 470, 560])
        for i, factor in enumerate((0, 1, 2)):
            splitter.setStretchFactor(i, factor)
        root.addWidget(splitter, 1)

        bottom = QHBoxLayout()
        self._status = QLabel("")
        self._status.setProperty("mdRole", "status")
        self._status.hide()
        self._status_timer = QTimer(self)
        self._status_timer.setSingleShot(True)
        self._status_timer.setInterval(4000)
        self._status_timer.timeout.connect(self._status.hide)
        bottom.addWidget(self._status, 1)
        self._progress = QProgressBar()
        self._progress.setMaximumWidth(260)
        self._progress.hide()
        bottom.addWidget(self._progress)
        self._cancel_btn = QPushButton("取消任务")
        self._cancel_btn.hide()
        self._cancel_btn.clicked.connect(self._cancel_task)
        bottom.addWidget(self._cancel_btn)
        root.addLayout(bottom)

        self._service.on_current_changed(self._on_service_current)
        self._service.on_dataset_changed(self._on_service_changed)
        if platform_app.tasks is not None:
            platform_app.tasks.task_state_changed.connect(self._on_task_state)
        self._reload_dataset_list()

    # ======================= 构建界面 =======================
    def _btn(self, text: str, slot, tip: str = "", busy: bool = True) -> QPushButton:
        b = QPushButton(text)
        b.clicked.connect(slot)
        if tip:
            b.setToolTip(tip)
        if busy:
            self._busy_widgets.append(b)
        return b

    def _build_dataset_column(self) -> QWidget:
        w = QWidget()
        ly = QVBoxLayout(w)
        ly.setContentsMargins(0, 0, 0, 0)
        title = QLabel("数据集")
        title.setToolTip(str(self._service.root))
        ly.addWidget(title)
        self._ds_list = QListWidget()
        self._ds_list.setUniformItemSizes(True)
        self._ds_list.setWordWrap(False)
        self._ds_list.setTextElideMode(Qt.TextElideMode.ElideRight)
        self._ds_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._ds_list.itemSelectionChanged.connect(self._on_ds_selected)
        self._ds_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self._ds_list.customContextMenuRequested.connect(self._dataset_context_menu)
        ly.addWidget(self._ds_list, 1)
        grid = QGridLayout()
        grid.addWidget(self._btn("新建", self._new_dataset), 0, 0)
        grid.addWidget(self._btn("导入", self._import_dataset, "复制原图与掩码至数据目录"), 0, 1)
        ly.addLayout(grid)
        self._legacy_label = QLabel("")
        self._legacy_label.setWordWrap(True)
        self._legacy_label.setProperty("mdRole", "caption")
        ly.addWidget(self._legacy_label)
        self._legacy_btn = self._btn("导入旧数据目录", self._import_legacy)
        ly.addWidget(self._legacy_btn)
        self._dataset_info = _DatasetInfo()
        ly.addWidget(self._dataset_info)
        return w

    def _build_sample_column(self) -> QWidget:
        w = QWidget()
        ly = QVBoxLayout(w)
        ly.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        row.addWidget(QLabel("筛选:"))
        self._sample_filter = QComboBox()
        for key, label in _SAMPLE_FILTERS:
            self._sample_filter.addItem(label, key)
        self._sample_filter.currentIndexChanged.connect(self._fill_samples)
        row.addWidget(self._sample_filter)
        self._split_filter = QComboBox()
        for key, label in _SPLIT_FILTERS:
            self._split_filter.addItem(label, key)
        self._split_filter.currentIndexChanged.connect(self._fill_samples)
        row.addWidget(self._split_filter)
        self._search = QLineEdit()
        self._search.setPlaceholderText("搜索文件名")
        self._search.textChanged.connect(self._fill_samples)
        row.addWidget(self._search, 1)
        ly.addLayout(row)
        self._table = SampleTableView()
        self._table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self._table.customContextMenuRequested.connect(self._sample_context_menu)
        header = self._table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Interactive)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        header.sectionResized.connect(self._on_sample_section_resized)
        self._name_col_manual = False
        self._fitting_name_col = False
        self._fit_pending = False
        self._table.viewport().installEventFilter(self)
        self._preview_row: int | None = None
        self._table.selectionModel().selectionChanged.connect(self._sync_preview_row)
        self._table.selectionModel().currentChanged.connect(self._sync_drag_preview)
        ly.addWidget(self._table, 1)
        buttons = QHBoxLayout()
        buttons.addWidget(self._btn("添加图像", self._add_images), 1)
        buttons.addWidget(self._btn("批量配对", self._pair_masks, "按命名规则把外部掩码目录配对到样本"), 1)
        buttons.addWidget(self._btn("随机划分", self._random_split, "按比例划分样本"), 1)
        ly.addLayout(buttons)
        return w

    def eventFilter(self, obj, event) -> bool:
        if obj is self._table.viewport() and event.type() == QEvent.Type.Resize:
            self._schedule_fit_name_columns()
        return super().eventFilter(obj, event)

    def _schedule_fit_name_columns(self) -> None:
        # 表头批量调整自适应列期间读到的列宽是中间值，推迟到本轮调整结束后再算
        if not self._name_col_manual and not self._fit_pending:
            self._fit_pending = True
            QTimer.singleShot(0, self._fit_name_columns)

    def _fit_name_columns(self) -> None:
        """未手动拖动过原图列时，原图与掩码两列平分其余列之外的宽度。"""
        self._fit_pending = False
        if self._name_col_manual:
            return
        header = self._table.horizontalHeader()
        fixed = sum(header.sectionSize(c) for c in range(2, self._table.columnCount()))
        free = self._table.viewport().width() - fixed
        self._fitting_name_col = True
        header.resizeSection(0, max(header.minimumSectionSize(), free // 2))
        self._fitting_name_col = False

    def _on_sample_section_resized(self, index: int, _old: int, _new: int) -> None:
        if index == 0 and not self._fitting_name_col:
            self._name_col_manual = True
        elif index >= 2:
            self._schedule_fit_name_columns()

    def _build_right_tabs(self) -> QWidget:
        tabs = QTabWidget()
        tabs.addTab(self._build_preview_page(), "预览")
        tabs.addTab(self._build_labels_page(), "标签")
        # 数据集刷新和任务回调仍会访问这两个页面的控件。
        validation = tabs.addTab(self._build_validation_page(), "校验")
        conversion = tabs.addTab(self._build_convert_page(), "转换/导出")
        tabs.setTabVisible(validation, False)
        tabs.setTabVisible(conversion, False)
        self._right_tabs = tabs
        return tabs

    def _build_preview_page(self) -> QWidget:
        w = QWidget()
        ly = QVBoxLayout(w)
        row = QHBoxLayout()
        self._show_mask = QCheckBox("显示掩码")
        self._show_mask.setChecked(True)
        self._show_mask.toggled.connect(self._preview_opacity)
        row.addWidget(self._show_mask)
        row.addWidget(QLabel("透明度:"))
        self._alpha = QSlider(Qt.Orientation.Horizontal)
        self._alpha.setRange(0, 100)
        self._alpha.setValue(50)
        self._alpha.valueChanged.connect(self._preview_opacity)
        row.addWidget(self._alpha, 1)
        ly.addLayout(row)
        self._legend = QLabel("")
        self._legend.setTextFormat(Qt.TextFormat.RichText)
        self._legend.setWordWrap(True)
        self._legend.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        ly.addWidget(self._legend)
        self._canvas = PreviewCanvas()
        self._canvas.detailRequested.connect(self._load_detail)
        self._preview_reader = PreviewReader()
        self._images = ImageQueue(self)
        self._images.ready.connect(self._show_preview)
        self._images.failed.connect(self._preview_failed)
        self._canvas.setMinimumSize(300, 240)
        ly.addWidget(self._canvas, 1)
        self._preview_info = NameLabel()
        self._preview_info.setProperty("mdRole", "caption")
        ly.addWidget(self._preview_info)
        self._preview_cache: Preview | None = None
        return w

    def _build_labels_page(self) -> QWidget:
        w = QWidget()
        ly = QVBoxLayout(w)
        self._class_table = QTableWidget(0, 5)
        self._class_table.setHorizontalHeaderLabels(("编号", "名称", "颜色", "样本数", "像素数"))
        self._class_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self._class_table.verticalHeader().setVisible(False)
        self._class_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._class_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        ly.addWidget(self._class_table, 1)
        grid = QGridLayout()
        grid.addWidget(self._btn("新增类别", self._add_class), 0, 0)
        grid.addWidget(self._btn("重命名", self._rename_class), 0, 1)
        grid.addWidget(self._btn("改颜色", self._recolor_class), 0, 2)
        grid.addWidget(self._btn("合并类别", self._merge_classes, "把选中类别合并到另一类别，先预览影响范围"), 1, 0)
        grid.addWidget(self._btn("删除类别", self._delete_class, "仅能删除未被使用的类别"), 1, 1)
        grid.addWidget(self._btn("统计用量", self._compute_usage), 1, 2)
        ly.addLayout(grid)
        self._mapping_label = QLabel("")
        self._mapping_label.setWordWrap(True)
        self._mapping_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._mapping_label.setProperty("mdRole", "caption")
        ly.addWidget(self._mapping_label)
        ly.addWidget(self._btn("编辑类别映射", self._edit_mapping,
                               "指定掩码、批量配对时，外部像素值/颜色按此映射到类别"))
        return w

    def _build_validation_page(self) -> QWidget:
        w = QWidget()
        ly = QVBoxLayout(w)
        row = QHBoxLayout()
        row.addWidget(self._btn("运行校验", self._run_validation))
        self._check_pixels = QCheckBox("检查掩码标签")
        self._check_pixels.setChecked(True)
        row.addWidget(self._check_pixels)
        row.addStretch(1)
        ly.addLayout(row)
        self._issue_summary = QLabel()
        self._issue_summary.setWordWrap(True)
        self._issue_summary.setProperty("mdRole", "caption")
        ly.addWidget(self._issue_summary)
        self._issue_table = QTableWidget(0, 4)
        self._issue_table.setHorizontalHeaderLabels(("级别", "类型", "样本", "说明"))
        self._issue_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self._issue_table.verticalHeader().setVisible(False)
        self._issue_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._issue_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._issue_table.cellDoubleClicked.connect(self._locate_issue)
        ly.addWidget(self._issue_table, 1)
        return w

    def _build_convert_page(self) -> QWidget:
        w = QWidget()
        ly = QVBoxLayout(w)
        conv = QGroupBox("转换为新数据集")
        form = QFormLayout(conv)
        self._conv_kind = QComboBox()
        self._conv_kind.setProperty("dataItems", True)
        self._conv_kind.currentIndexChanged.connect(self._on_conv_kind_changed)
        form.addRow("转换类型:", self._conv_kind)
        self._conv_name = QLineEdit()
        form.addRow("新数据集名称:", self._conv_name)
        self._min_area = QSpinBox()
        self._min_area.setRange(1, 1_000_000)
        self._min_area.setValue(20)
        form.addRow("最小连通域面积:", self._min_area)
        self._connectivity = QComboBox()
        self._connectivity.addItem("8 邻域", 8)
        self._connectivity.addItem("4 邻域", 4)
        form.addRow("连通性:", self._connectivity)
        self._conv_note = QLabel("")
        self._conv_note.setWordWrap(True)
        self._conv_note.setProperty("mdRole", "caption")
        form.addRow(self._conv_note)
        form.addRow(self._btn("开始转换", self._run_convert))
        ly.addWidget(conv)

        exp = QGroupBox("导出到外部目录")
        form2 = QFormLayout(exp)
        self._exp_layout = QComboBox()
        for k, v in EXPORT_LAYOUTS.items():
            self._exp_layout.addItem(v, k)
        form2.addRow("目录布局:", self._exp_layout)
        self._exp_encoding = QComboBox()
        for k, v in EXPORT_ENCODINGS.items():
            self._exp_encoding.addItem(v, k)
        form2.addRow("掩码编码:", self._exp_encoding)
        self._exp_suffix = QLineEdit("_mask")
        form2.addRow("掩码后缀:", self._exp_suffix)
        self._exp_only = QCheckBox("仅导出有掩码的样本")
        form2.addRow(self._exp_only)
        self._exp_keep_splits = QCheckBox("保留划分")
        self._exp_keep_splits.setChecked(True)
        form2.addRow(self._exp_keep_splits)
        form2.addRow(self._btn("导出", self._run_export))
        ly.addWidget(exp)

        ly.addWidget(QLabel("最近任务报告:"))
        self._report = QPlainTextEdit()
        self._report.setReadOnly(True)
        ly.addWidget(self._report, 1)
        return w

    # ======================= 数据集列表 =======================
    def retranslate_data(self) -> None:
        self._table.model().retranslate()
        self._dataset_info.set_summary(self._summary)
        if self._ds is None:
            return
        for row, issue in enumerate(self._issues):
            self._issue_table.item(row, 0).setText(tr("错误" if issue["severity"] == "error" else "警告"))
            self._issue_table.item(row, 1).setText(tr(ISSUE_LABELS.get(issue["kind"], issue["kind"])))
        for row in range(len(self._ds.meta.classes), self._class_table.rowCount()):
            self._class_table.item(row, 1).setText(tr("⚠ 未定义"))
        for i in range(self._conv_kind.count()):
            self._conv_kind.setItemText(i, tr(CONVERSIONS[self._conv_kind.itemData(i)]))
        self._update_mapping_label()
        if self._preview_cache is not None:
            self._preview_caption(self._preview_cache)

    def _update_dataset_items(self) -> None:
        summaries = self._service.store.list_summaries()
        listing = self._ds_list
        if list(self._dataset_items) != [s.id for s in summaries]:
            # Only additions, removals or a change in sort order require new rows.
            listing.clear()
            self._dataset_items.clear()
            for s in summaries:
                item = QListWidgetItem(listing)
                item.setData(Qt.ItemDataRole.UserRole, s.id)
                self._dataset_items[s.id] = item
        for s in summaries:
            item = self._dataset_items[s.id]
            if item.data(Qt.ItemDataRole.UserRole + 1) != s:
                item.setData(Qt.ItemDataRole.UserRole + 1, s)
                item.setText(" ".join(s.name.splitlines()))
        legacy = self._service.store.find_legacy_dirs()
        set_text(self._legacy_label, "待导入目录 {} 个" if legacy else "", len(legacy))
        self._legacy_label.setVisible(bool(legacy))
        self._legacy_btn.setVisible(bool(legacy))

    def _reload_dataset_list(self, *, refresh_summaries: bool = True) -> None:
        current = self._service.current_id
        previous, self._marked_id = self._marked_id, current
        listing = self._ds_list
        with QSignalBlocker(listing):
            refresh = refresh_summaries or (current is not None and current not in self._dataset_items)
            keep_position = refresh and previous == current and bool(self._dataset_items)
            if keep_position:
                top = listing.itemAt(1, 1)
                anchor = top.data(Qt.ItemDataRole.UserRole) if top else None
                offset = listing.verticalScrollBar().value()
            if refresh:
                self._update_dataset_items()
            # A click already positioned the selection. Rebuilding or selecting
            # it again here can move a different row under the pressed mouse.
            for did in {previous, current}:
                item = self._dataset_items.get(did)
                if item is not None:
                    font = QFont(listing.font())
                    font.setBold(did == current)
                    item.setFont(font)
            target = self._dataset_items.get(current)
            if listing.currentItem() is not target or (target and not target.isSelected()):
                listing.setCurrentItem(target)
            if keep_position:
                # Restore after setCurrentItem, which scrolls to the selection.
                listing.doItemsLayout()
                if anchor in self._dataset_items:
                    listing.scrollToItem(self._dataset_items[anchor], QAbstractItemView.ScrollHint.PositionAtTop)
                else:
                    listing.verticalScrollBar().setValue(offset)
        self._load_current()

    def _load_current(self) -> None:
        try:
            self._ds = self._service.current()
        except Exception as e:
            self._ds = None
            self._status_timer.stop()
            set_text(self._status, "加载数据集失败: {}", e)
            self._status.show()
        else:
            if self._task_id is None and not self._status_timer.isActive():
                self._status.hide()
        self._usage = None
        self._issues = []
        self._issue_table.setRowCount(0)
        self._preview_cache = None
        self._fill_samples()
        self._fill_classes()
        self._fill_conv_kinds()
        self._refresh_preview()
        item = self._dataset_items.get(self._ds.id) if self._ds is not None else None
        self._summary = item.data(Qt.ItemDataRole.UserRole + 1) if item is not None else None
        if self._ds is not None and self._summary is None:
            self._summary = self._ds.summary()
        self._dataset_info.set_summary(self._summary)
        if self._summary is not None:
            summary = self._summary
            self._app.statistics.publish("数据集", summary.name, {"数据集概况": [{
                "样本数": summary.n_samples, "已标注": summary.n_annotated,
                "已预测": summary.n_predicted, "类别数": summary.n_classes,
                **{k or "未划分": v for k, v in summary.n_splits.items()},
            }]})

    def _on_ds_selected(self) -> None:
        selected = self._ds_list.selectedItems()
        if not selected:
            return
        did = selected[0].data(Qt.ItemDataRole.UserRole)
        if did != self._service.current_id:
            self._service.set_current(did)

    def _schedule_reload(self, *, refresh_summaries: bool = False) -> None:
        self._refresh_summaries |= refresh_summaries
        if not self._reload_pending:
            self._reload_pending = True
            QTimer.singleShot(0, self._run_reload)

    def _run_reload(self) -> None:
        self._reload_pending = False
        refresh, self._refresh_summaries = self._refresh_summaries, False
        if self._task_id is None:
            self._reload_dataset_list(refresh_summaries=refresh)

    def _on_service_current(self, _did) -> None:
        self._schedule_reload()

    def _on_service_changed(self, _did) -> None:
        self._schedule_reload(refresh_summaries=True)

    def _notify(self, did: str | None = None) -> None:
        self._service.notify_changed(did if did is not None else (self._ds.id if self._ds else None))

    def _require_ds(self) -> Dataset | None:
        if self._ds is None:
            QMessageBox.information(self, tr("数据集"), tr("请先选择或新建一个数据集。"))
        return self._ds

    def _new_dataset(self) -> None:
        dlg = NewDatasetDialog(self)
        if dlg.exec() != NewDatasetDialog.DialogCode.Accepted:
            return
        name, task_type, classes = dlg.values()
        try:
            ds = self._service.store.create(name, task_type=task_type, classes=classes)
        except DatasetError as e:
            QMessageBox.warning(self, tr("新建数据集"), str(e))
            return
        self._service.set_current(ds.id)
        self._notify(ds.id)

    def _import_dataset(self, source: str | None = None) -> None:
        dlg = ImportDialog(self, source=source if isinstance(source, str) else None)
        if dlg.exec() != ImportDialog.DialogCode.Accepted:
            return
        self._start_task("datasets.import", dlg.tool_inputs(), "import")

    def _import_legacy(self) -> None:
        legacy = self._service.store.find_legacy_dirs()
        if not legacy:
            return
        names = [p.name for p in legacy]
        name, ok = QInputDialog.getItem(self, tr("导入旧数据目录"), tr("选择目录:"), names, 0, False)
        if ok and name:
            self._import_dataset(str(legacy[names.index(name)]))

    def _dataset_context_menu(self, pos) -> None:
        item = self._ds_list.itemAt(pos)
        if item is None or self._task_id is not None:
            return
        # Resolve the clicked ID again after the menu's nested event loop.
        did = item.data(Qt.ItemDataRole.UserRole)
        self._ds_list.setCurrentItem(item)
        menu = _DatasetMenu(self._ds_list)
        menu.command("重命名", self._rename_dataset, "M4 16 16 4 20 8 8 20H4Z M13 7 17 11")
        menu.command("复制", self._copy_dataset, "M8 8H20V21H8Z M15 4H4V17")
        menu.command("打开目录", self._open_dataset_dir, "M3 19V5H10L12 8H21V19Z M3 11H21")
        menu.delete_command("删除", self._delete_dataset)
        callback = menu.choose(pos)
        if callback is None or self._task_id is not None or self._service.current_id != did:
            return
        try:
            ds = self._service.store.load(did)
        except (DatasetError, OSError) as exc:
            QMessageBox.warning(self, tr("数据集"), tr("加载数据集失败: {}", exc))
            return
        callback(ds)

    def _rename_dataset(self, ds: Dataset) -> None:
        name, ok = QInputDialog.getText(self, tr("重命名数据集"), tr("新名称:"), text=ds.name)
        if not ok or not name.strip() or name.strip() == ds.name:
            return
        try:
            self._service.store.rename(ds.id, name)
        except DatasetError as e:
            QMessageBox.warning(self, tr("重命名"), str(e))
            return
        self._notify(ds.id)

    def _copy_dataset(self, ds: Dataset) -> None:
        name, ok = QInputDialog.getText(self, tr("复制数据集"), tr("副本名称:"), text=tr("{} 副本", ds.name))
        if not ok or not name.strip():
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            cp = self._service.store.copy(ds.id, name)
        except Exception as e:
            QMessageBox.warning(self, tr("复制"), str(e))
            return
        finally:
            QApplication.restoreOverrideCursor()
        self._service.set_current(cp.id)
        self._notify(cp.id)

    def _delete_dataset(self, ds: Dataset) -> None:
        reply = QMessageBox.question(
            self, tr("删除数据集"),
            tr("确定删除数据集「{}」吗？\n将从磁盘删除 {} 个样本的原图、掩码与报告，无法恢复。\n{}", ds.name, len(ds.samples), ds.path),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        try:
            self._service.store.delete(ds.id)
        except Exception as e:
            QMessageBox.warning(self, tr("删除"), str(e))
            return
        self._service.set_current(None)
        self._notify(None)

    def _open_dataset_dir(self, ds: Dataset) -> None:
        _open_in_explorer(ds.path)

    # ======================= 样本 =======================
    def _issue_samples(self) -> set[str]:
        return {i["sample_id"] for i in self._issues if i.get("sample_id")}

    def _fill_samples(self) -> None:
        self._table.model().refresh(
            self._ds, self._sample_filter.currentData(), split=self._split_filter.currentData(),
            search=self._search.text().strip().lower(), issues=self._issue_samples(),
        )
        # Qt does not send selectionChanged on model reset.
        if self._preview_row is not None and not self._table.selectionModel().hasSelection():
            self._sync_preview_row()

    def _samples_in_ranges(self, ranges):
        # Work from row ranges, without building a QModelIndex for every cell.
        model = self._table.model()
        for group in ranges:
            for row in range(group.top(), group.bottom() + 1):
                yield model.sample_at(row)

    def _selected_samples(self) -> list[Sample]:
        ranges = sorted(self._table.selectionModel().selection(), key=lambda r: r.top())
        return list(self._samples_in_ranges(ranges))

    def _sample_context_menu(self, pos) -> None:
        ds = self._ds
        index = self._table.indexAt(pos)
        if ds is None or self._task_id is not None or not index.isValid():
            return
        selection = self._table.selectionModel()
        if not selection.isSelected(index):
            flags = QItemSelectionModel.SelectionFlag
            selection.setCurrentIndex(index, flags.ClearAndSelect | flags.Rows)
        ranges = selection.selection()
        single = len(ranges) == 1 and ranges[0].height() == 1
        has_mask = any(s.has_annotation for s in self._samples_in_ranges(ranges))
        can_mark = has_mask and any(s.has_annotation and s.status != "annotated"
                                    for s in self._samples_in_ranges(ranges))

        menu = _DatasetMenu(self._table)
        menu.command("指定掩码", self._assign_mask,
                     "M3 4H15V16H3Z M4 13L8 9L11 12L14 9 M18 13V21 M14 17H22",
                     "按当前映射导入掩码", enabled=single and ds.meta.task_type == "semantic")
        menu.command("解除配对", self._unpair,
                     "M9 7H7A5 5 0 0 0 7 17H9 M15 7H17A5 5 0 0 1 17 17H15 M7 12H10 M14 12H17 M4 3L20 21",
                     "删除选中样本的掩码，原图保留", enabled=has_mask)
        menu.addSeparator()
        menu.command("标为已标注", lambda: self._set_status("annotated"), "M4 12L10 18L20 6",
                     "预测/候选结果复核后标为已标注，才会参与训练", enabled=can_mark)
        menu.command("设置划分", self._assign_split,
                     "M3 12H9L15 6H21 M17 2L21 6L17 10 M9 12L15 18H21 M17 14L21 18L17 22",
                     "把选中样本移到训练集 / 验证集 / 测试集，或移回未划分")
        menu.delete_command("删除样本", self._delete_samples)
        callback = menu.choose(pos)
        # A queued refresh or a filter change can replace the rows while the menu is open.
        if (callback is not None and self._task_id is None and not self._reload_pending
                and self._ds is ds and self._service.current_id == ds.id and selection.selection() == ranges):
            callback()

    def _sync_drag_preview(self, current, _previous) -> None:
        # Dragging a range can move the current index after selectionChanged.
        if (QApplication.mouseButtons() & Qt.MouseButton.LeftButton
                and self._table.selectionModel().isSelected(current)):
            self._sync_preview_row()

    def _sync_preview_row(self) -> None:
        # Ctrl+arrows can move the cursor without changing the selection.
        # Keep the requested row stable until the next selection change.
        selection = self._table.selectionModel()
        current = selection.currentIndex()
        if selection.isSelected(current):
            row = current.row()
        else:
            row = min((r.top() for r in selection.selection()), default=None)
        if self._preview_row != row:
            self._preview_row = row
            self._on_sample_selected()

    def _preview_sample(self, delta: int = 0) -> Sample | None:
        if self._preview_row is None:
            return None
        return self._table.model().sample_at(self._preview_row + delta)

    def _select_sample(self, sample_id: str) -> None:
        model = self._table.model()
        row = model.row_for(sample_id)
        if row is None:
            with QSignalBlocker(self._sample_filter), QSignalBlocker(self._split_filter), QSignalBlocker(self._search):
                self._sample_filter.setCurrentIndex(0)
                self._split_filter.setCurrentIndex(0)
                self._search.clear()
            self._fill_samples()
            row = model.row_for(sample_id)
        if row is not None:
            self._table.selectRow(row)
            self._table.scrollTo(model.index(row, 0))

    def _on_sample_selected(self) -> None:
        self._refresh_preview()

    def _add_images(self) -> None:
        ds = self._require_ds()
        if ds is None:
            return
        exts = " ".join(f"*{e}" for e in DEFAULT_IMAGE_EXTENSIONS)
        files, _ = QFileDialog.getOpenFileNames(self, tr("选择要添加的图像"), str(Path.home()), tr("图像 ({})", exts))
        if files:
            self._start_task("datasets.add_images", {"dataset_id": ds.id, "files": files}, "add_images")

    def _assign_mask(self) -> None:
        ds = self._require_ds()
        samples = self._selected_samples()
        if ds is None or len(samples) != 1:
            QMessageBox.information(self, tr("指定掩码"), tr("请选中一个样本。"))
            return
        if ds.meta.task_type != "semantic":
            QMessageBox.information(self, tr("指定掩码"), tr("实例数据集不支持指定单张语义掩码。"))
            return
        sample = samples[0]
        path, _ = QFileDialog.getOpenFileName(self, tr("为 {} 指定掩码", sample.image_name), str(Path.home()),
                                              tr("掩码 (*.png *.tif *.tiff *.bmp);;All (*)"))
        if not path:
            return
        if sample.has_annotation and QMessageBox.question(
            self, tr("指定掩码"), tr("该样本已有掩码，确定替换吗？")
        ) != QMessageBox.StandardButton.Yes:
            return
        try:
            unknown = ds.assign_mask_file(sample, path)
        except Exception as e:
            QMessageBox.warning(self, tr("指定掩码"), tr("读取掩码失败: {}", e))
            return
        if unknown:
            QMessageBox.warning(
                self, tr("指定掩码"),
                tr("掩码含数据集映射未覆盖的值 {}，未写入。\n请在「标签」页编辑像素值/颜色映射后重试。", sorted(unknown)),
            )
            return
        try:
            w, h = mask_io.read_image_size(path)
            if sample.width and (w, h) != (sample.width, sample.height):
                QMessageBox.warning(
                    self, tr("指定掩码"),
                    tr("注意：掩码尺寸 {}×{} 与原图 {}×{} 不一致。", w, h, sample.width, sample.height),
                )
        except Exception:
            pass
        ds.add_history("assign_mask", f"{sample.id} <- {path}")
        ds.save()
        self._notify()

    def _pair_masks(self) -> None:
        ds = self._require_ds()
        if ds is None:
            return
        if ds.meta.task_type != "semantic":
            QMessageBox.information(self, tr("批量配对"), tr("实例数据集不支持批量配对语义掩码。"))
            return
        dlg = PairMasksDialog(ds, self)
        if dlg.exec() == PairMasksDialog.DialogCode.Accepted:
            self._start_task("datasets.pair_masks", {"dataset_id": ds.id, **dlg.tool_inputs()}, "pair_masks")

    def _unpair(self) -> None:
        ds = self._require_ds()
        samples = [s for s in self._selected_samples() if s.has_annotation]
        if ds is None or not samples:
            QMessageBox.information(self, tr("解除配对"), tr("请选中有掩码的样本。"))
            return
        if QMessageBox.question(self, tr("解除配对"), tr("删除 {} 个样本的掩码文件？原图保留。", len(samples))) \
                != QMessageBox.StandardButton.Yes:
            return
        for s in samples:
            ds.clear_annotation(s)
        ds.add_history("unpair", f"{len(samples)} 个样本")
        ds.save()
        self._notify()

    def _set_status(self, status: str) -> None:
        ds = self._require_ds()
        samples = self._selected_samples()
        if ds is None or not samples:
            return
        skipped = 0
        for s in samples:
            try:
                ds.set_status(s, status)
            except DatasetError:
                skipped += 1
        ds.save()
        self._notify()
        if skipped:
            QMessageBox.information(self, tr("状态"), tr("{} 个样本没有掩码，已跳过。", skipped))

    def _delete_samples(self) -> None:
        ds = self._require_ds()
        samples = self._selected_samples()
        if ds is None or not samples:
            return
        if QMessageBox.question(
            self, tr("删除样本"), tr("永久删除 {} 个样本的原图与掩码？", len(samples))
        ) != QMessageBox.StandardButton.Yes:
            return
        for s in samples:
            ds.remove_sample(s)
        ds.add_history("remove_samples", f"{len(samples)} 个")
        ds.save()
        self._notify()

    def _assign_split(self) -> None:
        ds = self._require_ds()
        samples = self._selected_samples()
        if ds is None or not samples:
            QMessageBox.information(self, tr("设置划分"), tr("请选择样本。"))
            return
        options = [(s, split_label(s)) for s in SPLITS] + [(None, UNSPLIT_LABEL)]
        labels = [tr(label) for _, label in options]
        current = {s.split for s in samples}
        idx = next((i for i, (k, _) in enumerate(options) if current == {k}), 0)
        choice, ok = QInputDialog.getItem(
            self, tr("设置划分"), tr("将 {} 组原图与掩码移至:", len(samples)),
            labels, idx, False,
        )
        if not ok:
            return
        split = options[labels.index(choice)][0]
        self._start_task("datasets.split", {
            "dataset_id": ds.id, "mode": "assign", "split": split, "sample_ids": [s.id for s in samples],
        }, "split")

    def _random_split(self) -> None:
        ds = self._require_ds()
        if ds is None:
            return
        if not ds.samples:
            QMessageBox.information(self, tr("随机划分"), tr("数据集中还没有样本。"))
            return
        dlg = SplitDialog(ds, [s.id for s in self._selected_samples()], self)
        if dlg.exec() != SplitDialog.DialogCode.Accepted:
            return
        inputs = dlg.tool_inputs()
        if "sample_ids" not in inputs and ds.has_splits and QMessageBox.question(
            self, tr("随机划分"), tr("将对全部样本重新划分，现有的 train / val / test 划分会被打乱。继续吗？")
        ) != QMessageBox.StandardButton.Yes:
            return
        self._start_task("datasets.split", {"dataset_id": ds.id, **inputs}, "split")

    # ======================= 预览 =======================
    def _refresh_preview(self) -> None:
        self._images.cancel()
        self._preview_cache = None
        self._canvas.clear()
        self._legend.setText(self._legend_html())
        sample = self._preview_sample()
        if self._ds is None or sample is None:
            self._preview_info.clear()
            return
        set_text(self._preview_info, "正在加载图像…")
        self._images.request(self._preview_reader.read, self._ds, sample)

    def _load_detail(self, region):
        sample = self._preview_sample()
        if self._preview_cache and sample and self._preview_cache.sample_id == sample.id:
            self._images.request(self._preview_reader.read, self._ds, sample, region)

    def _preview_failed(self, error):
        set_text(self._preview_info, "无法加载: {}", error)

    def _preview_opacity(self):
        self._canvas.set_mask_opacity(self._alpha.value() / 100 if self._show_mask.isChecked() else 0)

    def _show_preview(self, frame):
        sample = self._preview_sample()
        if sample is None or sample.id != frame.sample_id:
            return
        self._canvas.show_frame(frame)
        self._preview_opacity()
        if frame.region is None:
            self._preview_cache = frame
            self._preview_caption(frame)
            neighbours = (self._preview_sample(1), self._preview_sample(-1))
            paths = [self._ds.abs(s.image) for s in neighbours if s is not None]
            self._images.prefetch(self._preview_reader.pixels, paths)

    def _preview_caption(self, frame):
        sample = self._preview_sample()
        if sample is None:
            return
        self._legend.setText(self._legend_html())
        info = f"{sample.image_name}　{tr(STATUS_LABELS.get(sample.status, sample.status))}"
        if frame.mask_size is None:
            info += tr("　无掩码")
        else:
            if frame.mask_size != frame.size:
                info += tr("　⚠ 尺寸不符 · 原图 {}×{} · 掩码 {}×{}", *frame.size, *frame.mask_size)
            unknown = [v for v in frame.labels if v not in self._ds.meta.class_ids]
            info += tr("　标签值 {}", frame.labels[:12]) + (tr("　⚠ 未定义 {}", unknown[:8]) if unknown else "")
        self._preview_info.setText(info)

    def _legend_html(self) -> str:
        if self._ds is None:
            return ""
        parts = []
        for c in sorted(self._ds.meta.classes, key=lambda c: c.id):
            r, g, b = c.color
            parts.append(f"<span style='background:rgb({r},{g},{b});'>&nbsp;&nbsp;&nbsp;</span> {c.id} {c.name}")
        return "　".join(parts)

    # ======================= 标签 =======================
    def _fill_classes(self) -> None:
        self._class_table.setRowCount(0)
        ds = self._ds
        if ds is None:
            self._mapping_label.setText("")
            return
        rows = sorted(ds.meta.classes, key=lambda c: c.id)
        unknown = sorted(set(self._usage or {}) - ds.meta.class_ids)
        self._class_table.setRowCount(len(rows) + len(unknown))
        for r, c in enumerate(rows):
            self._class_table.setItem(r, 0, _ro_item(str(c.id)))
            self._class_table.setItem(r, 1, _ro_item(c.name))
            sw = _ro_item(mask_io.color_key(c.color))
            sw.setBackground(QColor(*c.color))
            sw.setForeground(QColor(255, 255, 255) if sum(c.color) < 380 else QColor(0, 0, 0))
            self._class_table.setItem(r, 2, sw)
            u = (self._usage or {}).get(c.id)
            self._class_table.setItem(r, 3, _ro_item(str(u["samples"]) if u else ("—" if self._usage is None else "0")))
            self._class_table.setItem(r, 4, _ro_item(str(u["pixels"]) if u else ("—" if self._usage is None else "0")))
        for k, v in enumerate(unknown):
            r = len(rows) + k
            self._class_table.setItem(r, 0, _ro_item(str(v)))
            warn = _ro_item(tr("⚠ 未定义"))
            warn.setForeground(QColor(200, 0, 120))
            self._class_table.setItem(r, 1, warn)
            self._class_table.setItem(r, 2, _ro_item(""))
            self._class_table.setItem(r, 3, _ro_item(str(self._usage[v]["samples"])))
            self._class_table.setItem(r, 4, _ro_item(str(self._usage[v]["pixels"])))
        self._update_mapping_label()

    def _update_mapping_label(self) -> None:
        mapping = ", ".join(f"{k}→{v}" for k, v in sorted(self._ds.meta.value_mapping.items()))
        self._mapping_label.setText(tr("外部掩码映射: {}", mapping or tr("无")))

    def _selected_class_ids(self) -> list[int]:
        ids = []
        for r in sorted({i.row() for i in self._class_table.selectedIndexes()}):
            item = self._class_table.item(r, 0)
            if item is not None and self._ds is not None and int(item.text()) in self._ds.meta.class_ids:
                ids.append(int(item.text()))
        return ids

    def _save_labels(self) -> None:
        self._ds.save()
        self._notify()

    def _add_class(self) -> None:
        ds = self._require_ds()
        if ds is None:
            return
        name, ok = QInputDialog.getText(self, tr("新增类别"), tr("类别 {} 名称:", ds.meta.next_class_id()))
        if not ok:
            return
        try:
            ds.add_class(name)
        except DatasetError as e:
            QMessageBox.warning(self, tr("新增类别"), str(e))
            return
        self._save_labels()

    def _rename_class(self) -> None:
        ids = self._selected_class_ids()
        if self._ds is None or len(ids) != 1:
            QMessageBox.information(self, tr("重命名类别"), tr("请选中一个类别。"))
            return
        cls = self._ds.meta.class_by_id(ids[0])
        name, ok = QInputDialog.getText(self, tr("重命名类别"), tr("新名称:"), text=cls.name)
        if not ok:
            return
        try:
            self._ds.rename_class(cls.id, name)
        except DatasetError as e:
            QMessageBox.warning(self, tr("重命名类别"), str(e))
            return
        self._save_labels()

    def _recolor_class(self) -> None:
        ids = self._selected_class_ids()
        if self._ds is None or len(ids) != 1:
            QMessageBox.information(self, tr("改颜色"), tr("请选中一个类别。"))
            return
        cls = self._ds.meta.class_by_id(ids[0])
        color = QColorDialog.getColor(QColor(*cls.color), self, tr("类别 {} 的显示颜色", cls.name))
        if not color.isValid():
            return
        self._ds.set_class_color(cls.id, (color.red(), color.green(), color.blue()))
        self._save_labels()

    def _compute_usage(self) -> bool:
        if self._require_ds() is None:
            return False
        dlg, progress = _progress_dialog(self, tr("统计类别用量…"))
        try:
            self._usage = self._ds.class_usage(progress=progress, cancel=dlg.wasCanceled)
        except RuntimeError:
            return False
        except Exception as e:
            QMessageBox.warning(self, tr("统计用量"), str(e))
            return False
        finally:
            dlg.close()
        self._fill_classes()
        classes = {c.id: c.name for c in self._ds.meta.classes}
        self._app.statistics.publish("数据集", self._ds.name, {"类别用量": [
            {"ID": key, "类别": classes.get(key, ""), "样本数": self._usage.get(key, {}).get("samples", 0),
             "像素数": self._usage.get(key, {}).get("pixels", 0)}
            for key in sorted(classes.keys() | self._usage.keys())
        ]})
        return True

    def _merge_classes(self) -> None:
        ds = self._require_ds()
        src = [i for i in self._selected_class_ids() if i != BACKGROUND_ID]
        if ds is None or not src:
            QMessageBox.information(self, tr("合并类别"), tr("请选择要合并的前景类别。"))
            return
        targets = [c for c in sorted(ds.meta.classes, key=lambda c: c.id) if c.id not in src]
        labels = [f"{c.id}  {c.name}" for c in targets]
        choice, ok = QInputDialog.getItem(self, tr("合并类别"), tr("合并到:"), labels, 0, False)
        if not ok:
            return
        target = targets[labels.index(choice)].id
        if self._usage is None and not self._compute_usage():
            return
        p = ds.merge_preview(src, target, self._usage)
        lines = [tr("类别 {} · {}：{} 个样本，{} 像素", cid, ds.meta.class_by_id(cid).name, v['samples'], v['pixels'])
                 + (tr("，{} 个实例", v.get('instances', 0)) if v.get("instances") else "")
                 for cid, v in p["per_class"].items()]
        msg = (tr("将把以下类别合并到「{}」并重写掩码：\n\n", ds.meta.class_by_id(target).name) + "\n".join(lines)
               + tr(
                    "\n\n共影响约 {} 个样本、{} 像素。源类别定义将被移除，此操作直接修改当前数据集。\n建议先「复制」数据集作为备份。继续吗？",
                    p['samples_upper_bound'],
                    p['pixels'],
                ))
        if QMessageBox.question(self, tr("合并类别 - 影响范围"), msg) != QMessageBox.StandardButton.Yes:
            return
        self._start_task("datasets.merge_classes", {"dataset_id": ds.id, "sources": src, "target": target}, "merge")

    def _delete_class(self) -> None:
        ids = self._selected_class_ids()
        if self._ds is None or len(ids) != 1:
            QMessageBox.information(self, tr("删除类别"), tr("请选中一个类别。"))
            return
        if self._usage is None and not self._compute_usage():
            return
        try:
            self._ds.delete_class(ids[0], self._usage)
        except DatasetError as e:
            QMessageBox.warning(self, tr("删除类别"), str(e))
            return
        self._save_labels()

    def _edit_mapping(self) -> None:
        ds = self._require_ds()
        if ds is None:
            return
        dlg = MappingEditDialog(ds, self)
        if dlg.exec() != MappingEditDialog.DialogCode.Accepted:
            return
        ds.meta.value_mapping = dlg.mapping()
        ds.add_history("edit_mapping", str(ds.meta.value_mapping))
        self._save_labels()

    # ======================= 校验 =======================
    def _run_validation(self) -> None:
        ds = self._require_ds()
        if ds is not None:
            self._start_task("datasets.validate",
                             {"dataset_id": ds.id, "check_pixels": self._check_pixels.isChecked()}, "validate")

    def _show_issues(self, issues: list[dict], report_path: str) -> None:
        self._issues = issues
        self._issue_table.setRowCount(len(issues))
        names = {s.id: s.image_name for s in self._ds.samples} if self._ds else {}
        for r, i in enumerate(issues):
            lvl = _ro_item(tr("错误" if i["severity"] == "error" else "警告"))
            lvl.setForeground(QColor(200, 30, 30) if i["severity"] == "error" else QColor(190, 120, 0))
            self._issue_table.setItem(r, 0, lvl)
            self._issue_table.setItem(r, 1, _ro_item(tr(ISSUE_LABELS.get(i["kind"], i["kind"]))))
            sid = i.get("sample_id") or ""
            it = _ro_item(names.get(sid, sid))
            it.setData(Qt.ItemDataRole.UserRole, sid)
            self._issue_table.setItem(r, 2, it)
            self._issue_table.setItem(r, 3, _ro_item(i["message"]))
        n_err = sum(1 for i in issues if i["severity"] == "error")
        if issues:
            set_text(self._issue_summary, "错误 {} 项，警告 {} 项。\n报告: {}", n_err, len(issues) - n_err, report_path)
        else:
            set_text(self._issue_summary, "未发现问题。报告: {}", report_path)
        self._fill_samples()

    def _locate_issue(self, row: int, _col: int) -> None:
        item = self._issue_table.item(row, 2)
        sid = item.data(Qt.ItemDataRole.UserRole) if item else None
        if sid:
            self._select_sample(sid)
            self._right_tabs.setCurrentIndex(0)

    # ======================= 转换 =======================
    def _fill_conv_kinds(self) -> None:
        self._conv_kind.blockSignals(True)
        self._conv_kind.clear()
        if self._ds is not None:
            allowed = "instance_to_semantic" if self._ds.meta.task_type == "instance" else "semantic_to_instance"
            self._conv_kind.addItem(tr(CONVERSIONS[allowed]), allowed)
            suffix = tr("语义") if allowed == "instance_to_semantic" else tr("实例候选")
            self._conv_name.setText(f"{self._ds.name}-{suffix}")
        self._conv_kind.blockSignals(False)
        self._on_conv_kind_changed()

    def _on_conv_kind_changed(self) -> None:
        kind = self._conv_kind.currentData()
        is_s2i = kind == "semantic_to_instance"
        self._min_area.setEnabled(is_s2i)
        self._connectivity.setEnabled(is_s2i)
        set_text(self._conv_note, {
            "semantic_to_instance": "相连的对象会合并为同一实例，结果需复核。",
            "instance_to_semantic": "转换后不保留实例编号，重叠处取较大编号的类别。",
        }.get(kind, ""))

    def _run_convert(self) -> None:
        ds = self._require_ds()
        kind = self._conv_kind.currentData()
        if ds is None or not kind:
            return
        name = self._conv_name.text().strip()
        if not name:
            QMessageBox.warning(self, tr("转换"), tr("请填写新数据集名称。"))
            return
        self._start_task("datasets.convert", {
            "dataset_id": ds.id, "kind": kind, "name": name,
            "params": {"min_area": self._min_area.value(), "connectivity": self._connectivity.currentData()},
        }, "convert")

    def _run_export(self) -> None:
        ds = self._require_ds()
        if ds is None:
            return
        out = QFileDialog.getExistingDirectory(self, tr("选择导出目录"), str(Path.home()))
        if not out:
            return
        self._start_task("datasets.export", {
            "dataset_id": ds.id, "out_dir": out, "layout": self._exp_layout.currentData(),
            "encoding": self._exp_encoding.currentData(), "mask_suffix": self._exp_suffix.text().strip(),
            "only_annotated": self._exp_only.isChecked(), "keep_splits": self._exp_keep_splits.isChecked(),
        }, "export")

    # ======================= 任务 =======================
    def _start_task(self, tool_id: str, inputs: dict, kind: str) -> None:
        if self._task_id is not None or self._app.tasks is None:
            return
        self._task_kind = kind
        for w in self._busy_widgets:
            w.setEnabled(False)
        self._ds_list.setEnabled(False)
        self._progress.setRange(0, 0)
        self._progress.show()
        self._cancel_btn.show()
        self._status_timer.stop()
        set_text(self._status, "任务运行中…")
        self._status.show()
        self._task_id = self._app.tasks.run_tool(tool_id, {"datasets_root": str(self._service.root), **inputs})

    def _cancel_task(self) -> None:
        if self._task_id is not None:
            self._app.tasks.cancel(self._task_id)

    def _on_task_state(self, state) -> None:
        if state.id != self._task_id:
            return
        if state.status == "running":
            if state.progress is not None:
                self._progress.setRange(0, 1000)
                self._progress.setValue(int(state.progress * 1000))
            set_text(self._status, state.message)
            return
        if state.status not in ("success", "failed", "cancelled"):
            return
        kind = self._task_kind
        self._task_id = None
        self._task_kind = None
        for w in self._busy_widgets:
            w.setEnabled(True)
        self._ds_list.setEnabled(True)
        self._progress.hide()
        self._cancel_btn.hide()
        if state.status != "success":
            if state.status == "failed":
                self._status.hide()
                QMessageBox.critical(self, tr("任务失败"), (state.error or state.message)[:2000])
            else:
                set_text(self._status, "已取消")
                self._status_timer.start()
            self._notify()
            return
        result = state.result
        metrics = result.metrics or {}
        report = metrics.get("report") or {}
        if report:
            self._report.setPlainText(self._format_report(report))
        new_id = metrics.get("dataset_id")
        if kind == "validate":
            self._status.hide()
            self._show_issues(metrics.get("issues", []), metrics.get("report_path", ""))
            return
        if kind in ("import", "convert") and new_id:
            self._service.set_current(new_id)
        self._notify(new_id)
        self._show_result(kind, metrics, report)
        if report and report.get("failed"):
            self._status.hide()
            QMessageBox.warning(self, tr("部分失败"), self._status.text() + "\n\n" + "\n".join(
                f"{f.get('file') or f.get('sample')}: {f['error']}" for f in report["failed"][:15]
            ))
        else:
            self._status_timer.start()

    def _show_result(self, kind, metrics, report):
        """Render structured results in the UI language without changing the stored report."""
        if kind == "import":
            set_text(self._status, "已导入 {} 张图像、{} 个掩码", report["images"], report["masks"])
        elif kind == "convert":
            set_text(self._status, "已转换 {} 个样本", report["samples"])
        elif kind == "export":
            set_text(self._status, "已导出 {} 张图像、{} 个掩码至 {}", report["images"], report["masks"], report["out_dir"])
        elif kind == "merge":
            set_text(self._status, "已合并 {} 个样本、{} 个像素", metrics["samples"], metrics["pixels"])
        elif kind == "pair_masks":
            set_text(self._status, "已配对 {} 个掩码", report["written"])
        elif kind == "add_images":
            set_text(self._status, "已添加 {} 张图像", metrics["added"])
        elif kind == "split":
            set_text(self._status, "划分完成")
        else:
            set_text(self._status, "完成")

    @staticmethod
    def _format_report(report: dict) -> str:
        lines = []
        for k, v in report.items():
            if isinstance(v, list):
                lines.append(tr("{}: {} 项", k, len(v)))
                lines += [f"  - {x}" for x in v[:20]]
                if len(v) > 20:
                    lines.append("  …")
            else:
                lines.append(f"{k}: {v}")
        return "\n".join(lines)

    def wait_workers(self) -> None:
        self._images.wait()
        if self._task_id is not None and self._app.tasks is not None:
            self._app.tasks.wait_task(self._task_id)
