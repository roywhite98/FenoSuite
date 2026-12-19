"""Independent vector phenotype UI. All domain mutations use the facade."""
from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import numpy as np

from plant_phenotype.app.data_context import KEY_VECTOR_DOCUMENT
from plant_phenotype.gui.i18n import language, set_text, tr

from PyQt6.QtCore import QSignalBlocker, Qt
from PyQt6.QtGui import QColor, QIcon, QKeySequence, QPixmap, QShortcut, QImageReader, QWheelEvent
from PyQt6.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QFrame,
    QGridLayout, QGroupBox, QHBoxLayout, QHeaderView, QInputDialog, QLabel, QLineEdit, QMessageBox,
    QProgressBar, QPushButton, QScrollArea, QSizePolicy, QSplitter, QTableWidget,
    QTableWidgetItem, QTabWidget, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget,
)

from plant_phenotype.datasets import mask_io
from plant_phenotype.gui.dataset_panel import DatasetSamplePanel
from plant_phenotype.gui.root_vector_canvas import RootVectorCanvas
from plant_phenotype.gui.utils import equalize_widths
from plant_phenotype.root_phenotype.facade import get_facade
from plant_phenotype.root_phenotype.traits import (
    SCALE_MODES,
    mm_per_pixel_from_scale,
    scale_value_from_mm_per_pixel,
)
from .controller import RootVectorController
from ..statistics.sources import publish_vectors


_CROWN_FLAGS = {"grain": "籽粒遮挡", "gap": "基部断口", "short": "近端较短", "bundle": "根束粘连",
                "unattached": "基部不可见", "shared": "共享骨架", "overlap_end": "末端重合"}


class _NoWheelDoubleSpinBox(QDoubleSpinBox):
    """滚轮不改变数值，避免滚动侧栏时误改参数。"""
    def wheelEvent(self, event: QWheelEvent) -> None:
        event.ignore()


def _vline():
    line = QFrame()
    line.setFrameShape(QFrame.Shape.VLine)
    line.setFrameShadow(QFrame.Shadow.Sunken)
    line.setFixedWidth(1)
    line.setMinimumHeight(18)
    line.setMaximumHeight(48)
    return line


def _scrolled(widget):
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    scroll.setFrameShape(QFrame.Shape.NoFrame)
    scroll.setWidget(widget)
    return scroll


_STATE = {"auto": "自动", "confirmed": "已确认", "pending": "待确认", "stale": "需复核",
          "accepted": "已接受", "complete": "完整", "junction_pending": "交汇待续",
          "pending_junction": "交汇待续", "boundary_truncated": "边界截断",
          "boundary": "边界截断", "loop": "闭环待确认", "unknown": "未定向", "base_to_tip": "基部→根尖"}


def _display(value, digits=2):
    if value is None:
        return "—"
    try:
        number = float(value)
        if number != number:
            return "—"
        return f"{number:.{digits}f}"
    except (ValueError, TypeError):
        return str(value)


class RootVectorTab(QWidget):
    """Shared document editor. Each workspace owns its inputs, actions and history."""

    crown_workspace = False
    dicot_workspace = False
    document_key = KEY_VECTOR_DOCUMENT
    default_filename = "root_vectors"
    image_tooltip = "原图尺寸须与掩码一致"

    def __init__(self, parent=None, platform_app=None):
        super().__init__(parent)
        if platform_app is None:
            raise ValueError(tr("任务运行器尚未就绪"))
        self._platform_app = platform_app
        self.facade = get_facade()
        self.controller = RootVectorController(platform_app, self, document_key=self.document_key)
        self._mask_path = None
        self._original_path = None
        self._current_sample = None
        self._dataset_panel = None
        self._base_marks = []
        self._mask_cache = None
        self._selected_root_id = None
        self._tables = {}
        self._global_traits = None
        self._tree_items = {}
        self._updating = False
        self._source_valid = True
        self._build_ui()
        self.canvas.set_mode(self.mode.currentData())
        self.controller.documentChanged.connect(self._document_changed)
        self.controller.busyChanged.connect(self._busy_changed)
        if not self.crown_workspace:
            self.controller.statusChanged.connect(lambda message: set_text(self.status, message))
        self.controller.errorOccurred.connect(self._show_error)
        self.controller.historyChanged.connect(self._history_changed)
        QShortcut(QKeySequence.StandardKey.Undo, self, activated=self.undo_btn.click)
        QShortcut(QKeySequence.StandardKey.Redo, self, activated=self.redo_btn.click)
        self._busy_changed(False)
        self._document_changed(None)

    def _button(self, title, callback, layout, tooltip=None):
        button = QPushButton(title)
        button.clicked.connect(callback)
        if tooltip:
            button.setToolTip(tooltip)
        if layout is not None:
            layout.addWidget(button)
        return button

    def _build_ui(self):
        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        tools_scroll = self._build_sidebar()

        self.canvas = RootVectorCanvas()
        self.canvas.rootSelected.connect(self._select_root)
        self.canvas.nodeSelected.connect(self._select_node)
        self.canvas.nodeMoved.connect(self._move_node)
        self.canvas.junctionSelected.connect(self._select_junction)
        self.canvas.measureLineFinished.connect(self._on_measure_line_finished)

        right_splitter = self._right_splitter = QSplitter(Qt.Orientation.Vertical)
        right_splitter.setProperty("mdDensity", "compact")
        right_splitter.setChildrenCollapsible(False)
        self._class_combo = QComboBox()
        datasets = getattr(self._platform_app, "datasets", None)
        if datasets is not None:
            ds_wrap = QWidget()
            ds_layout = QVBoxLayout(ds_wrap)
            ds_layout.setContentsMargins(0, 0, 0, 0)
            ds_layout.setSpacing(0)
            self._dataset_panel = DatasetSamplePanel(
                datasets, self,
                sample_filter=lambda s: s.has_annotation,
                empty_hint="暂无带掩码的样本",
                default_display="mask",
                show_dataset_info=False,
            )
            self._dataset_panel.sampleSelected.connect(self._on_dataset_sample_selected)
            self._dataset_panel.displayModeChanged.connect(self._apply_dataset_view)
            ds_layout.addWidget(self._dataset_panel, 1)
            class_field = QWidget()
            class_row = QHBoxLayout(class_field)
            class_row.setContentsMargins(8, 0, 8, 8)
            class_row.addWidget(QLabel("分析类别:"))
            self._class_combo.setToolTip("多类别或实例数据集只取该类别的像素做根系分析")
            self._class_combo.currentIndexChanged.connect(self._on_class_combo_changed)
            class_row.addWidget(self._class_combo, 1)
            ds_layout.addWidget(class_field)
            class_field.hide()  # 类别选择暂未开放，保留加载样本时的默认类别逻辑。
            ds_wrap.setMinimumHeight(160)
            right_splitter.addWidget(ds_wrap)
        self.status = QLabel(self)
        self.status.setWordWrap(True)
        self.overview = QLabel("未分析", self)
        self.overview.setWordWrap(True)
        self._build_results()
        if self.crown_workspace:
            self.status.hide()
            self.overview.hide()
            center = self._build_canvas_column()
        else:
            center = self.canvas
            results = QWidget()
            layout = QVBoxLayout(results)
            layout.setContentsMargins(8, 8, 8, 8)
            layout.setSpacing(6)
            layout.addWidget(self.overview)
            layout.addWidget(self.result_tabs, 1)
            right_splitter.addWidget(results)
            if datasets is not None:
                right_splitter.setSizes([420, 240])

        inner_splitter = self._content_splitter = QSplitter(Qt.Orientation.Horizontal)
        inner_splitter.setChildrenCollapsible(False)
        inner_splitter.setHandleWidth(6)
        inner_splitter.addWidget(center)
        inner_splitter.setStretchFactor(0, 1)
        if right_splitter.count():
            right_splitter.setMinimumWidth(280)
            inner_splitter.addWidget(right_splitter)
            inner_splitter.setStretchFactor(1, 0)
            inner_splitter.setSizes([760, 320])

        content = QWidget()
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.setSpacing(0)
        content_layout.addWidget(self._build_top_bar())
        if self.crown_workspace:
            content_layout.addWidget(self.status)
        content_layout.addWidget(inner_splitter, 1)
        if not self.crown_workspace:
            content_layout.addWidget(self.status)

        outer_splitter = QSplitter(Qt.Orientation.Horizontal)
        outer_splitter.setChildrenCollapsible(False)
        outer_splitter.setHandleWidth(6)
        outer_splitter.addWidget(tools_scroll)
        outer_splitter.addWidget(content)
        outer_splitter.setStretchFactor(0, 0)
        outer_splitter.setStretchFactor(1, 1)
        outer_splitter.setSizes([280, 1200])
        main_layout.addWidget(outer_splitter, 1)

    def _build_canvas_column(self):
        self.result_tabs.setProperty("mdDensity", "compact")
        splitter = self._results_splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.setChildrenCollapsible(False)
        splitter.setHandleWidth(6)
        splitter.addWidget(self.canvas)
        splitter.addWidget(self.result_tabs)
        splitter.setSizes([500, 250])
        return splitter

    def _build_sidebar(self):
        params = QWidget()
        params.setObjectName("rootPhenotypeParams")
        side = QVBoxLayout(params)
        side.setContentsMargins(10, 10, 10, 10)
        side.setSpacing(10)

        inputs = QGroupBox("输入")
        inp = QVBoxLayout(inputs)
        inp.setContentsMargins(8, 10, 8, 8)
        inp.setSpacing(6)
        self.mask_name = QLineEdit()
        self.mask_name.setReadOnly(True)
        self.mask_name.textChanged.connect(self.mask_name.setToolTip)
        inp.addWidget(self.mask_name)
        file_grid = QGridLayout()
        file_grid.setSpacing(6)
        file_buttons = [
            self._button("选择掩码", self._choose_mask, None),
            self._button("选择原图", self._choose_original, None, self.image_tooltip),
            self._button("打开文档", self._open_document, None),
            self._button("保存 JSON", self._save_document, None),
        ]
        self.save_btn = file_buttons[3]
        for i, button in enumerate(file_buttons):
            file_grid.addWidget(button, i // 2, i % 2)
        inp.addLayout(file_grid)
        side.addWidget(inputs)

        self._build_analysis_controls(side)

        exports = QGroupBox("标定与导出")
        exp = QVBoxLayout(exports)
        exp.setContentsMargins(8, 10, 8, 8)
        exp.setSpacing(6)
        self.scale_mode = QComboBox()
        for label, key in SCALE_MODES:
            self.scale_mode.addItem(label, key)
        self.scale_mode.currentIndexChanged.connect(self._scale_mode_changed)
        exp.addWidget(self.scale_mode)
        self.scale = _NoWheelDoubleSpinBox()
        self.scale.setDecimals(6)
        self.scale.setRange(0, 100000)
        self.scale.setSpecialValueText("未标定 · px")
        self.scale.setSuffix(" mm/px")
        self.scale.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.scale.valueChanged.connect(self._scale_input_changed)
        exp.addWidget(self.scale)
        self.scale_btn = self._button("应用标定", self._set_scale, exp)
        self.calibrate_line_btn = self._button(
            "按测距标定",
            self._calibrate_from_measure_line,
            exp,
            "根据画布上测距直线的实际长度自动换算比例尺",
        )
        self.calibrate_line_btn.setEnabled(False)
        export_grid = QGridLayout()
        export_grid.setSpacing(6)
        self.export_buttons = []
        for i, ext in enumerate(("CSV", "XLSX", "SVG", "PNG")):
            button = self._button(f"导出 {ext}", lambda checked=False, e=ext.lower(): self._export(e), None)
            export_grid.addWidget(button, i // 2, i % 2)
            self.export_buttons.append(button)
        exp.addLayout(export_grid)
        side.addWidget(exports)
        side.addStretch()

        # The viewport gets narrower when the vertical scroll bar appears.
        # Keep both columns inside it even with translated labels.
        for button in params.findChildren(QPushButton):
            button.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.scale_mode.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)

        scroll = QScrollArea()
        scroll.setObjectName("rootPhenotypeSideBar")
        scroll.setProperty("mdDensity", "compact")
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidget(params)
        scroll.setMinimumWidth(240)
        scroll.setMaximumWidth(340)
        return scroll

    def _build_top_bar(self):
        bar = QWidget()
        bar.setObjectName("rootPhenotypeTopBar")
        bar.setProperty("mdDensity", "compact")
        top = QHBoxLayout(bar)
        top.setContentsMargins(6, 2, 6, 2)
        top.setSpacing(4)
        top.setAlignment(Qt.AlignmentFlag.AlignVCenter)
        top.addWidget(QLabel("模式:"))
        self.mode = QComboBox()
        self.mode.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        for text, key in self.modes:
            self.mode.addItem(text, key)
        self.mode.currentIndexChanged.connect(self._mode_changed)
        top.addWidget(self.mode)
        self._connect_analysis(top)
        self.cancel_btn = self._button("取消", self.controller.cancel, top)
        top.addWidget(_vline())
        self.undo_btn = self._button("撤销", self._undo, top, "Ctrl+Z")
        self.redo_btn = self._button("重做", self.controller.redo, top, "Ctrl+Y")
        self.undo_btn.setEnabled(False)
        self.redo_btn.setEnabled(False)
        fit_btn = self._button("适应画面", lambda: self.canvas.fit_image(), top)
        equalize_widths([self.cancel_btn, self.undo_btn, self.redo_btn])
        top.addWidget(_vline())
        self.width_check = QCheckBox("显示直径")
        self.width_check.toggled.connect(self._width_toggled)
        top.addWidget(self.width_check)
        top.addStretch(1)
        self._progress = QProgressBar()
        self._progress.setRange(0, 0)
        self._progress.setMaximumWidth(160)
        self._progress.setMaximumHeight(18)
        self._progress.setTextVisible(False)
        self._progress.hide()
        top.addWidget(self._progress)
        fit_btn.setToolTip("缩放到整张图像")
        bar.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
        return bar

    def _build_results(self):
        self.result_tabs = QTabWidget()
        self.result_tabs.tabBar().setObjectName("rootVectorResults")
        self.result_tabs.setUsesScrollButtons(True)
        self.tree = QTreeWidget()
        headers = ["根", "级次", "长度", "直径", "状态"]
        if self.crown_workspace:
            headers = ["ID", "级次", "长度", "径", "状态", "侧根"]
            self.tree.setIndentation(10)
            self.tree.header().setMinimumSectionSize(22)
            self.tree.setStyleSheet(
                "QTreeWidget, QHeaderView {font-size: 12px;}"
                "QHeaderView::section {padding: 4px 2px;}"
                "QTreeView::item {padding: 1px 0;}"
            )
        self.tree.setHeaderLabels(headers)
        if self.crown_workspace:
            self.tree.setColumnHidden(5, True)
            self.tree.headerItem().setToolTip(5, tr("侧根数"))
            self.tree.itemExpanded.connect(lambda _: self._fit_root_list())
        self.tree.setMinimumHeight(140)
        self.tree.itemSelectionChanged.connect(self._tree_selected)
        self.result_tabs.addTab(self.tree, "根系")
        self.result_tabs.setTabToolTip(0, "根与父子关系")
        self.summary = QTableWidget()
        self.summary.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.result_tabs.addTab(self.summary, "统计")
        self.result_tabs.setTabToolTip(1, "级次统计")

        review = QWidget()
        form = QFormLayout(review)
        self.junction_combo = QComboBox()
        self.junction_combo.currentIndexChanged.connect(self._junction_changed)
        self.junction_combo.activated.connect(lambda _: self.mode.setCurrentIndex(self.mode.findData('junction')))
        form.addRow("交汇", self.junction_combo)
        self.alternative_combo = QComboBox()
        self.alternative_combo.currentIndexChanged.connect(self._alternative_changed)
        self.alternative_combo.activated.connect(lambda _: self.mode.setCurrentIndex(self.mode.findData('junction')))
        form.addRow("解释", self.alternative_combo)
        choices = QHBoxLayout()
        self.resolve_btn = self._button("确认选择", self._resolve, choices)
        self.defer_btn = self._button("暂不确定", self._defer, choices)
        form.addRow(choices)
        self.result_tabs.addTab(_scrolled(review), "交汇")
        self.result_tabs.setTabToolTip(2, "交汇校正")

        editing = QWidget()
        edits = QFormLayout(editing)
        self.root_info = QLabel("未选根")
        self.root_info.setWordWrap(True)
        edits.addRow(self.root_info)
        self.node_combo = QComboBox()
        self.node_combo.currentIndexChanged.connect(self._node_changed)
        edits.addRow("节点", self.node_combo)
        self.diameter = _NoWheelDoubleSpinBox()
        self.diameter.setRange(0.01, 100000)
        self.diameter.setDecimals(3)
        self.diameter.setSuffix(" px")
        diameter_row = QHBoxLayout()
        diameter_row.addWidget(self.diameter)
        self.diameter_btn = self._button("设置直径", self._set_diameter, diameter_row)
        diameter_row.setAlignment(self.diameter_btn, Qt.AlignmentFlag.AlignVCenter)
        edits.addRow(diameter_row)
        self.parent_combo = QComboBox()
        self.parent_combo.currentIndexChanged.connect(self._parent_changed)
        edits.addRow("父根", self.parent_combo)
        self.parent_node_combo = QComboBox()
        edits.addRow("附着节点", self.parent_node_combo)
        parent_row = QHBoxLayout()
        self.reparent_btn = self._button("更新附着", self._reparent, parent_row)
        self.detach_btn = self._button("解除附着", lambda: self._root_edit("detach"), parent_row)
        edits.addRow(parent_row)
        root_row = QHBoxLayout()
        self.confirm_btn = self._button("确认根", lambda: self._root_edit("confirm_root"), root_row)
        self.reverse_btn = self._button("反向", lambda: self._root_edit("reverse"), root_row)
        self.delete_btn = self._button("删除根", self._delete_root, root_row,
            "删除所选根，保留其子根为待归属对象；可以撤销")
        edits.addRow(root_row)
        self.result_tabs.addTab(_scrolled(editing), "编辑")
        self.result_tabs.setTabToolTip(3, "所选根与节点")
        # The scroll area has no horizontal bar. Long IDs and translated
        # button labels must not push controls beyond the viewport.
        for field in (self.node_combo, self.parent_combo, self.parent_node_combo, self.diameter,
                      self.diameter_btn, self.reparent_btn, self.detach_btn, self.confirm_btn,
                      self.reverse_btn, self.delete_btn):
            field.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        edits.setContentsMargins(6, 6, 6, 6)
        edits.setSpacing(6)
        for row in (root_row, diameter_row, parent_row):
            row.setSpacing(4)

        self.global_traits_table = QTableWidget()
        self.global_traits_table.setStyleSheet("QHeaderView::section {padding: 4px 2px;}")
        self.global_traits_table.horizontalHeader().sectionResized.connect(
            lambda column, *_: self.global_traits_table.resizeRowsToContents() if column == 0 else None
        )
        self.global_traits_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.global_traits_table.verticalHeader().setVisible(False)
        self.result_tabs.addTab(self.global_traits_table, "表型")
        self.result_tabs.setTabToolTip(4, "总根长、面积、表面积、体积、周长、直径与比根长")

        self.diameter_hist_table = QTableWidget()
        self.diameter_hist_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.diameter_hist_table.verticalHeader().setVisible(False)
        self.result_tabs.addTab(self.diameter_hist_table, "分布")
        self.result_tabs.setTabToolTip(5, "按直径区间统计根长、投影面积、表面积与体积")

    def _show_error(self, message):
        set_text(self.status, message)
        QMessageBox.warning(self, tr(self.workspace_title), tr(message))

    def _history_changed(self, can_undo, can_redo):
        self.undo_btn.setEnabled(can_undo)
        self.redo_btn.setEnabled(can_redo)

    def _undo(self):
        if not self.canvas.pop_root_point():
            self.controller.undo()

    def _mode_changed(self, _index=None):
        mode = self.mode.currentData()
        self.canvas.set_mode(mode)
        if mode == "junction":
            self.result_tabs.setCurrentIndex(2)
        elif mode == "nodes":
            self.result_tabs.setCurrentIndex(3)

    def _busy_changed(self, busy):
        self._progress.setVisible(busy)
        self._update_analysis_controls(busy)
        self.cancel_btn.setEnabled(busy)
        self.resolve_btn.setEnabled(not busy and self._source_valid and self.junction_combo.count() > 0)
        self.defer_btn.setEnabled(not busy and self._source_valid and self.junction_combo.count() > 0)

    def _choose_mask(self):
        path, _ = QFileDialog.getOpenFileName(self, tr("选择根系掩码"), "", tr("图像 (*.png *.tif *.tiff *.bmp *.jpg *.jpeg)"))
        if path:
            try:
                self._leave_dataset_mode()
                self.load_mask(path)
            except Exception as exc:
                self._show_error(str(exc))

    def _leave_dataset_mode(self):
        self._current_sample = None
        if self._dataset_panel is not None:
            self._dataset_panel.clear_selection()

    def _fill_class_combo(self, ds):
        prev = self._class_combo.currentData()
        self._class_combo.blockSignals(True)
        self._class_combo.clear()
        for c in ds.meta.foreground_classes:
            self._class_combo.addItem(f"{c.id} · {c.name}", c.id)
        idx = self._class_combo.findData(prev)
        if idx < 0:
            idx = next((i for i, c in enumerate(ds.meta.foreground_classes) if c.name == "根"), 0)
        self._class_combo.setCurrentIndex(idx)
        self._class_combo.blockSignals(False)

    def _on_class_combo_changed(self, _index):
        if self._current_sample is not None:
            self._on_dataset_sample_selected(*self._current_sample)

    def _on_dataset_sample_selected(self, dataset_id, sample_id):
        try:
            ds = self._platform_app.datasets.store.snapshot(dataset_id)
            sample = ds.sample(sample_id)
            if sample is None:
                return
            self._fill_class_combo(ds)
            mask_path = self._dataset_mask_file(ds, sample, self._class_combo.currentData())
            image_path = ds.abs(sample.image)
        except Exception as exc:
            self._show_error(tr("无法读取样本掩码: {}", exc))
            return
        self._current_sample = (dataset_id, sample_id)
        try:
            self.load_mask(mask_path)
        except Exception as exc:
            self._show_error(str(exc))
            return
        self._current_sample = (dataset_id, sample_id)
        self.mask_name.setText(f"{ds.name} / {sample.image_name}")
        if image_path.is_file():
            image_size = QImageReader(str(image_path)).size()
            mask_size = QImageReader(str(mask_path)).size()
            if (image_size.width(), image_size.height()) == (mask_size.width(), mask_size.height()):
                self._original_path = str(image_path)
            else:
                set_text(self.status, "{} · 尺寸不符，仅显示掩码。", sample.image_name)
        if self.dicot_workspace:
            self._sync_display_mode("image" if self._original_path else "mask")
        self._apply_dataset_view()

    def _sync_display_mode(self, mode):
        """Reflect a newly loaded background without reloading it through the signal."""
        if self._dataset_panel is not None:
            with QSignalBlocker(self._dataset_panel):
                self._dataset_panel.set_display_mode(mode)
        self._view_path = self._original_path if mode == "image" else self._mask_path

    def _apply_dataset_view(self, _mode=None):
        if self._mask_path is None:
            return
        mode = self._dataset_panel.display_mode() if self._dataset_panel is not None else "mask"
        path = self._original_path if mode == "image" and self._original_path else self._mask_path
        if mode == "image" and not self._original_path:
            self._sync_display_mode("mask")
            set_text(self.status, "该样本没有可用原图，仍显示掩码。")
        self._view_path = str(path)
        if mode == "image" and self._original_path:
            self.canvas.set_background(path)
        else:
            self._show_mask_preview(path)

    def _show_mask_preview(self, path):
        from plant_phenotype.datasets.mask_io import preview_mask_rgb, read_raw_mask
        try:
            self.canvas.set_background_array(preview_mask_rgb(read_raw_mask(path)))
        except Exception:
            self.canvas.set_background(path)

    def _dataset_mask_file(self, ds, sample, class_id):
        """单前景语义掩码直接使用；多类别或实例按所选类别导出二值掩码。"""
        if class_id is None:
            raise ValueError(tr("数据集未定义前景类别"))
        fg_ids = [c.id for c in ds.meta.foreground_classes]
        if ds.meta.task_type == "semantic" and sample.mask and fg_ids == [class_id]:
            path = ds.abs(sample.mask)
            if not path.is_file():
                raise FileNotFoundError(path)
            return path
        if sample.instances:
            masks = [m for rec, m in ds.instance_masks(sample) if rec.class_id == class_id]
            if not masks:
                raise ValueError(tr("该样本没有类别 {} 的实例", class_id))
            fg = np.logical_or.reduce(masks)
        else:
            index = ds.load_index_mask(sample)
            if index is None:
                raise FileNotFoundError(sample.mask)
            fg = index == class_id
        out = self._platform_app.datasets.root / ".cache" / "root_masks" / ds.id / f"c{class_id}" / f"{sample.stem}.png"
        mask_io.write_binary_mask(out, fg)
        return out

    def load_mask(self, path, *, original_path=None):
        if not Path(path).is_file():
            raise ValueError(tr("掩码不存在"))
        if not QImageReader(str(path)).canRead():
            raise ValueError(tr("无法读取掩码图像"))
        self.controller.reset()
        self._mask_path = str(path)
        self._original_path = original_path
        self._source_valid = True
        self._base_marks = []
        self.mask_name.setText(str(path))
        if original_path:
            self.canvas.set_background(original_path)
            self._sync_display_mode("image")
        else:
            self._show_mask_preview(path)
        if self._current_sample is None and not original_path:
            self._sync_display_mode("mask")
        self._mask_cache = None
        self.canvas.set_base_marks([])
        self.canvas.clear_measure_line()
        self.calibrate_line_btn.setEnabled(False)
        self.mode.setCurrentIndex(0)
        self._busy_changed(False)
        if not self.crown_workspace:
            set_text(self.status, self.mask_status)

    def _choose_original(self):
        path, _ = QFileDialog.getOpenFileName(self, tr("选择对应原图"), "", tr("图像 (*.png *.tif *.tiff *.bmp *.jpg *.jpeg)"))
        if path:
            self._load_original(path)

    def _load_original(self, path):
        if path:
            self.controller.cancel()
            reference = self.controller.document.source if self.controller.document is not None else None
            size = QImageReader(path).size()
            mask_size = QImageReader(self._mask_path).size() if self._mask_path else None
            expected = (reference.width, reference.height) if reference else ((mask_size.width(), mask_size.height()) if mask_size is not None else None)
            if expected and (size.width(), size.height()) != expected:
                self._show_error(tr("原图尺寸必须与掩码一致"))
                return
            self._original_path = path
            self.canvas.set_background(path)
            self._sync_display_mode("image")
            set_text(self.status, "已切换至原图")

    def _current_mm_per_pixel(self):
        return mm_per_pixel_from_scale(self.scale.value(), self.scale_mode.currentData())

    def _scale_mode_changed(self):
        mode = self.scale_mode.currentData()
        suffix_map = {
            "mm_per_px": " mm/px",
            "px_per_mm": " px/mm",
            "px_per_cm": " px/cm",
            "dpi": " DPI",
        }
        with QSignalBlocker(self.scale):
            self.scale.setSuffix(suffix_map.get(mode, ""))
            doc = self.controller.document
            if doc is not None and doc.source.mm_per_pixel:
                self.scale.setValue(scale_value_from_mm_per_pixel(doc.source.mm_per_pixel, mode))

    def _order_label(self, order):
        if order is None:
            return tr("待归属")
        if self.controller.document.is_crown_trace:
            if order == 1:
                return tr("1级冠根")
            if order == 2:
                return tr("2级侧根")
        return tr("主根") if order == 0 else tr("{}级侧根", order)

    def _update_root_info(self, root):
        direction = tr(_STATE.get(root.direction, root.direction))
        completeness = tr(_STATE.get(root.completeness, root.completeness))
        text = f"{root.id}\n{direction} · {completeness}"
        if self.controller.document.is_crown_trace:
            flags = [tr(_CROWN_FLAGS[f]) for f in root.quality_flags if f in _CROWN_FLAGS]
            if flags:
                text += "\n" + " · ".join(flags)
        self.root_info.setText(text)

    def _fit_root_list(self):
        # Resize the columns, never the user's canvas/sidebar split.
        for column in range(self.tree.columnCount()):
            self.tree.resizeColumnToContents(column)

    def retranslate_data(self):
        if self.crown_workspace:
            self.tree.headerItem().setToolTip(5, tr("侧根数"))
        doc = self.controller.document
        if doc is None:
            return
        unit = "mm" if doc.source.mm_per_pixel else "px"
        self.tree.headerItem().setToolTip(2, tr("长度 {}", unit))
        self.tree.headerItem().setToolTip(3, tr("平均直径 {}", unit))
        for root in doc.visible_roots():
            item = self._tree_items[root.id]
            item.setText(1, self._order_label(doc.root_order(root.id)))
            item.setText(4, tr(_STATE.get(root.review_state, root.review_state)))
            if root.id == self._selected_root_id:
                self._update_root_info(root)
        self._fit_root_list()
        with QSignalBlocker(self.junction_combo):
            for i, d in enumerate(doc.junction_decisions):
                self.junction_combo.setItemText(i, tr("交汇 {} · {}", i + 1, tr(_STATE.get(d.state, d.state))))
                if d.id == self.junction_combo.currentData():
                    for j, alt in enumerate(d.alternatives):
                        self.alternative_combo.setItemText(j, self._alternative_label(d, alt))
        self._populate_summary(self._tables["summary"])
        if self._global_traits is not None:
            self._populate_global_traits(self._global_traits)
            self._populate_diameter_histogram(self._global_traits)

    def _document_changed(self, document):
        self._updating = True
        was_crown = self.canvas.document is not None and self.crown_workspace
        self.tree.clear()
        self._tree_items = {}
        self.junction_combo.clear()
        self.alternative_combo.clear()
        self.node_combo.clear()
        self.parent_combo.clear()
        self.parent_node_combo.clear()
        self.canvas.set_document(document)
        enabled = document is not None
        crown = enabled and (document.is_crown_trace or document.is_dicot_trace)
        visible_roots = document.visible_roots() if enabled else []
        self.overview.setVisible(not self.crown_workspace)
        self.result_tabs.setTabVisible(2, not self.crown_workspace)
        self.tree.setRootIsDecorated(not crown or any(r.parent_attachment for r in visible_roots))
        self.tree.header().setStretchLastSection(not crown)
        if self.crown_workspace:
            self.tree.setColumnHidden(5, not crown or document.source.algorithm_version not in ("crown-laterals-1", "dicot-laterals-1"))
        self.save_btn.setEnabled(enabled)
        self.scale_btn.setEnabled(enabled)
        for button in self.export_buttons:
            button.setEnabled(enabled)
        self.summary.clear()
        self.summary.setRowCount(0)
        self.global_traits_table.clear()
        self.global_traits_table.setRowCount(0)
        self.diameter_hist_table.clear()
        self.diameter_hist_table.setRowCount(0)
        self._tables = {}
        self._global_traits = None
        if document is None:
            self._selected_root_id = None
            set_text(self.overview, "未分析")
            set_text(self.root_info, "未选根")
            self._updating = False
            self._selection_enabled(False)
            self._busy_changed(self.controller.busy)
            return
        self._source_valid = self.facade.vector_source_matches(document)
        self._tables = self.facade.measure_vectors(document)
        self._global_traits = self.facade.measure_vector_global_traits(document)
        publish_vectors(self._platform_app.statistics, document, self._tables, self._global_traits)
        if crown:
            # Per-path anchors are not user selection points. Several may coincide.
            self._base_marks = []
            if self.mode.currentData() == "crown" or (not was_crown and self.mode.currentData() != "draw"):
                self.mode.setCurrentIndex(self.mode.findData("select"))
                self.result_tabs.setCurrentIndex(0)
        else:
            self._base_marks = list(document.selection_points) or [{"id": b.id, "x": b.x, "y": b.y} for b in document.base_marks]
        self.canvas.set_base_marks(self._base_marks)
        with QSignalBlocker(self.scale):
            self.scale.setValue(scale_value_from_mm_per_pixel(document.source.mm_per_pixel, self.scale_mode.currentData()))
        self.canvas.set_measure_scale(document.source.mm_per_pixel)
        if not crown:
            self.gap_limit.setValue(document.config.connect_gap_px)
            self.spur_limit.setValue(document.config.spur_length_px)
        rows = {row["root_id"]: row for row in self._tables["roots"].to_dict("records")}
        unit = "mm" if document.source.mm_per_pixel else "px"
        self.tree.headerItem().setToolTip(2, tr("长度 {}", unit))
        self.tree.headerItem().setToolTip(3, tr("平均直径 {}", unit))
        for index, root in enumerate(visible_roots):
            row = rows.get(root.id, {})
            order = document.root_order(root.id)
            label = self._order_label(order)
            item = QTreeWidgetItem([f"R{index+1}", label, _display(row.get("length_"+unit)),
                _display(row.get("mean_diameter_"+unit)), tr(_STATE.get(root.review_state, root.review_state))])
            item.setData(0, Qt.ItemDataRole.UserRole, root.id)
            color = QColor(self.facade.vector_root_color(root.id, document))
            if crown:
                if order == (0 if document.is_dicot_trace else 1) and not self.tree.isColumnHidden(5):
                    item.setText(5, str(row["direct_child_count"]))
                swatch = QPixmap(10, 10)
                swatch.fill(color)
                item.setIcon(0, QIcon(swatch))
            else:
                item.setToolTip(0, root.id)
                item.setForeground(0, color)
            self._tree_items[root.id] = item
        for root in visible_roots:
            item = self._tree_items[root.id]
            parent = self._tree_items.get(root.parent_attachment.parent_root_id) if root.parent_attachment else None
            if parent is not None:
                parent.addChild(item)
            else:
                self.tree.addTopLevelItem(item)
        if not crown:
            self.tree.expandAll()
        self._fit_root_list()
        for index, d in enumerate(document.junction_decisions, 1):
            self.junction_combo.addItem(tr("交汇 {} · {}", index, tr(_STATE.get(d.state, d.state))), d.id)
        if not crown:
            pending = sum(d.state != "accepted" for d in document.junction_decisions)
            unresolved = sum(document.root_order(r.id) is None for r in document.roots)
            primary = sum(document.root_order(r.id) == 0 for r in document.roots)
            lateral = len(document.roots) - unresolved - primary
            set_text(
                self.overview,
                "主根 {} 条 · 侧根 {} 条 · 待归属 {} 段\n{} 处交汇待确认 · 单位 {}",
                primary,
                lateral,
                unresolved,
                pending,
                unit,
            )
        self._populate_summary(self._tables["summary"])
        self._populate_global_traits(self._global_traits)
        self._populate_diameter_histogram(self._global_traits)
        self._updating = False
        selected = self._selected_root_id if self._selected_root_id in self._tree_items else next(iter(self._tree_items), None)
        self._select_root(selected)
        self._junction_changed()
        self._busy_changed(self.controller.busy)
        if self.crown_workspace:
            return
        if document.diagnostics:
            set_text(self.status, "分析提示 {} 条", len(document.diagnostics))
        elif self.mode.currentData() == "base" and self._base_marks:
            set_text(self.status, "解析完成 · {} 个选点", len(self._base_marks))
        else:
            self.status.clear()
        self.status.setToolTip("\n".join(document.diagnostics))

    def _populate_summary(self, table):
        doc = self.controller.document
        scale = doc.source.mm_per_pixel if doc else None
        unit = "mm" if scale else "px"
        columns = ["scope", "order", "review_state", "completeness", "root_count", "unassigned_count",
                   "known_root_length_px", "mean_root_length_px", "mean_diameter_px", "diameter_coverage"]
        columns = [c for c in columns if c in table.columns]
        self.summary.setColumnCount(len(columns))
        self.summary.setRowCount(len(table))
        labels = {"scope": "范围", "order": "级次", "review_state": "状态", "completeness": "完整性",
                  "root_count": "已归属根数", "unassigned_count": "待归属段数",
                  "known_root_length_px": tr("已归属长度 {}", unit), "mean_root_length_px": tr("平均根长 {}", unit),
                  "mean_diameter_px": tr("几何均径 {}", unit), "diameter_coverage": tr("直径覆盖率")}
        self.summary.setHorizontalHeaderLabels([tr(labels[c]) for c in columns])
        for r, row in enumerate(table.to_dict("records")):
            for c, key in enumerate(columns):
                value = row[key]
                if key == "scope":
                    text = tr("全部") if value == "all" else tr("分组")
                elif key == "order":
                    if row.get("scope") == "all":
                        text = "—"
                    elif value is None or value != value:
                        text = tr("待归属")
                    else:
                        text = self._order_label(int(value)) if doc.is_crown_trace else (
                            tr("主轴") if value == 0 else tr("{}级侧根", int(value)))
                elif key.endswith("_px"):
                    text = _display(value * scale if scale and value is not None else value)
                elif key.endswith("_count"):
                    text = _display(value, 0)
                elif key == "diameter_coverage":
                    text = _display(value * 100, 1)+"%"
                else:
                    text = tr(_STATE.get(str(value), "—" if value is None else str(value)))
                item = QTableWidgetItem(text)
                if key == "mean_diameter_px":
                    item.setToolTip(tr("当前分组全部可见矢量几何的有效直径，包含待归属片段；按有效测量长度加权"))
                self.summary.setItem(r, c, item)
        self.summary.resizeColumnsToContents()

    def _populate_global_traits(self, traits_res):
        self.global_traits_table.clear()
        if traits_res is None or traits_res.metrics_df is None or traits_res.metrics_df.empty:
            self.global_traits_table.setRowCount(0)
            self.global_traits_table.setColumnCount(0)
            return
        df = traits_res.metrics_df
        self.global_traits_table.setColumnCount(3)
        self.global_traits_table.setHorizontalHeaderLabels([tr("指标"), tr("数值"), tr("单位")])
        self.global_traits_table.setRowCount(len(df))
        use_en = language() == "en"
        for i, row in enumerate(df.to_dict("records")):
            name = str(row.get("en_name") if use_en else row.get("zh_name"))
            if use_en:
                name = {"network_area": "Projected area", "srl": "Specific root length"}.get(row.get("key"), name)
            item = QTableWidgetItem(name)
            item.setToolTip(f"{row.get('zh_name')} / {row.get('en_name')}")
            self.global_traits_table.setItem(i, 0, item)
            self.global_traits_table.setItem(i, 1, QTableWidgetItem(_display(row.get("value"), 4)))
            self.global_traits_table.setItem(i, 2, QTableWidgetItem(str(row.get("unit") or "")))
        for column in (1, 2):
            self.global_traits_table.resizeColumnToContents(column)
        self.global_traits_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.global_traits_table.resizeRowsToContents()

    def _populate_diameter_histogram(self, traits_res):
        self.diameter_hist_table.clear()
        if traits_res is None or traits_res.diameter_histogram_df is None or traits_res.diameter_histogram_df.empty:
            self.diameter_hist_table.setRowCount(0)
            self.diameter_hist_table.setColumnCount(0)
            return
        df = traits_res.diameter_histogram_df
        cal = traits_res.mm_per_pixel is not None and traits_res.mm_per_pixel > 0
        u_len = "mm" if cal else "px"
        u_area = "mm²" if cal else "px²"
        u_vol = "mm³" if cal else "px³"
        l_col = "length_mm" if cal else "length_px"
        p_col = "projected_area_mm2" if cal else "projected_area_px2"
        s_col = "surface_area_mm2" if cal else "surface_area_px2"
        v_col = "volume_mm3" if cal else "volume_px3"
        headers = [
            tr("径级区间"),
            tr("根长 ({})", u_len),
            tr("占比 (%)"),
            tr("投影面积 ({})", u_area),
            tr("表面积 ({})", u_area),
            tr("体积 ({})", u_vol),
        ]
        self.diameter_hist_table.setColumnCount(len(headers))
        self.diameter_hist_table.setHorizontalHeaderLabels(headers)
        self.diameter_hist_table.setRowCount(len(df))
        for i, row in enumerate(df.to_dict("records")):
            self.diameter_hist_table.setItem(i, 0, QTableWidgetItem(str(row.get("diameter_class", ""))))
            self.diameter_hist_table.setItem(i, 1, QTableWidgetItem(_display(row.get(l_col), 3)))
            self.diameter_hist_table.setItem(i, 2, QTableWidgetItem(_display(row.get("length_ratio_pct"), 1)))
            self.diameter_hist_table.setItem(i, 3, QTableWidgetItem(_display(row.get(p_col), 3)))
            self.diameter_hist_table.setItem(i, 4, QTableWidgetItem(_display(row.get(s_col), 3)))
            self.diameter_hist_table.setItem(i, 5, QTableWidgetItem(_display(row.get(v_col), 3)))
        self.diameter_hist_table.resizeColumnsToContents()

    def _tree_selected(self):
        if not self._updating:
            items = self.tree.selectedItems()
            if items:
                self._select_root(items[0].data(0, Qt.ItemDataRole.UserRole))

    def _selection_enabled(self, enabled):
        for w in (self.node_combo, self.diameter, self.diameter_btn, self.parent_combo,
                  self.parent_node_combo, self.reparent_btn, self.detach_btn, self.confirm_btn,
                  self.reverse_btn, self.delete_btn):
            w.setEnabled(enabled)

    def _select_root(self, root_id):
        doc = self.controller.document
        self._selected_root_id = root_id
        self._selection_enabled(root_id is not None and doc is not None)
        if root_id is None or doc is None:
            self.canvas.select_root(None)
            set_text(self.root_info, "未选根")
            return
        root = doc.root_by_id(root_id)
        self._updating = True
        item = self._tree_items.get(root_id)
        if item is not None and item.parent() is not None:
            item.parent().setExpanded(True)
        self.tree.setCurrentItem(item)
        self.canvas.select_root(root_id)
        self.node_combo.clear()
        for i, node in enumerate(root.nodes):
            self.node_combo.addItem(f"{i+1} · {node.x:.1f}, {node.y:.1f}", node.id)
            if node.id == self.canvas.selected_node_id:
                self.node_combo.setCurrentIndex(i)
        self.parent_combo.clear()
        for i, parent in enumerate(doc.visible_roots()):
            if parent.id != root_id and (not doc.is_dicot_trace or parent.base_mark_id):
                self.parent_combo.addItem(f"R{i+1} · {parent.id[:12]}", parent.id)
        if root.parent_attachment:
            self.parent_combo.setCurrentIndex(self.parent_combo.findData(root.parent_attachment.parent_root_id))
        self._update_root_info(root)
        self._updating = False
        self._parent_changed()
        if root.parent_attachment:
            self.parent_node_combo.setCurrentIndex(self.parent_node_combo.findData(root.parent_attachment.parent_node_id))
        self._node_changed()

    def _node_changed(self):
        if self._updating or self.controller.document is None or not self._selected_root_id:
            return
        root = self.controller.document.root_by_id(self._selected_root_id)
        node_id = self.node_combo.currentData()
        node = next((n for n in root.nodes if n.id == node_id), None)
        if node:
            self.diameter.setValue(node.diameter_px or .01)
            self.diameter.setToolTip(tr("直径缺失；设置后记为人工测量") if node.diameter_px is None else node.diameter_source)
            self.canvas.select_node(node.id)

    def _select_node(self, root_id, node_id):
        if self._selected_root_id != root_id:
            self._select_root(root_id)
        self.node_combo.setCurrentIndex(self.node_combo.findData(node_id))

    def _move_node(self, root_id, node_id, x, y):
        self._apply_node_move(dict(type="move_node", root_id=root_id, node_id=node_id, x=x, y=y,
                                   control_scale=self.canvas.transform().m11()))

    def _apply_node_move(self, command):
        self.controller.apply_edit(command)

    def _set_diameter(self):
        if self._selected_root_id and self.node_combo.currentData():
            self.controller.apply_edit({"type": "set_diameter", "root_id": self._selected_root_id,
                "node_id": self.node_combo.currentData(), "diameter_px": self.diameter.value()})

    def _parent_changed(self):
        if self._updating:
            return
        self.parent_node_combo.clear()
        doc = self.controller.document
        if doc is not None and self.parent_combo.currentData():
            parent = doc.root_by_id(self.parent_combo.currentData())
            for i, node in enumerate(parent.nodes):
                self.parent_node_combo.addItem(f"{i+1} · {node.x:.1f}, {node.y:.1f}", node.id)

    def _reparent(self):
        if self._selected_root_id and self.parent_node_combo.currentData():
            self.controller.apply_edit({"type": "reparent", "root_id": self._selected_root_id,
                "parent_root_id": self.parent_combo.currentData(), "parent_node_id": self.parent_node_combo.currentData()})

    def _root_edit(self, kind):
        if self._selected_root_id:
            self.controller.apply_edit({"type": kind, "root_id": self._selected_root_id})

    def _delete_root(self):
        if self._selected_root_id:
            self.controller.apply_edit({"type": "delete_root", "root_id": self._selected_root_id, "subtree": False})

    def _set_scale(self):
        mm_per_px = self._current_mm_per_pixel()
        self.canvas.set_measure_scale(mm_per_px)
        self.controller.apply_edit({
            "type": "set_scale",
            "mm_per_pixel": mm_per_px,
        })

    def _on_measure_line_finished(self, _x0, _y0, _x1, _y1, dist_px):
        self.calibrate_line_btn.setEnabled(dist_px > 0)
        mm_per_px = self._current_mm_per_pixel()
        if mm_per_px is None and self.controller.document is not None:
            mm_per_px = self.controller.document.source.mm_per_pixel
        if mm_per_px is not None:
            set_text(self.status, "测距: {:.2f} px · {:.2f} mm", dist_px, dist_px * mm_per_px)
        else:
            set_text(self.status, "测距: {:.2f} px", dist_px)

    def _calibrate_from_measure_line(self):
        dist_px = self.canvas.measure_line_px()
        if not dist_px or dist_px <= 0:
            return
        actual_mm, ok = QInputDialog.getDouble(
            self,
            tr("按测距标定"),
            tr("该直线的实际长度 (mm):"),
            10.0,
            0.0001,
            100000.0,
            4,
        )
        if not ok or actual_mm <= 0:
            return
        mm_per_px = actual_mm / dist_px
        self.scale_mode.setCurrentIndex(self.scale_mode.findData("mm_per_px"))
        self.scale.setValue(mm_per_px)
        self.canvas.set_measure_scale(mm_per_px)
        if self.controller.document is not None:
            self._set_scale()

    def _scale_input_changed(self):
        if not self._updating and self.controller.busy:
            self.controller.cancel()
            set_text(self.status, "参数已更改，原任务已取消。")

    def _select_junction(self, junction_id):
        self.result_tabs.setCurrentIndex(2)
        self.junction_combo.setCurrentIndex(self.junction_combo.findData(junction_id))
        self._junction_changed()

    @staticmethod
    def _alternative_label(decision, alt):
        ports = {p: str(i + 1) for i, p in enumerate(decision.port_ids)}
        pairs = ", ".join("↔".join(ports.get(p, p) for p in pair) for pair in alt.pairs)
        kinds = {"branch": "分叉", "crossing": "穿越", "continuation": "同根接续", "stop": "停止接续"}
        return tr("{} {} · 代价 {:.3f}", tr(kinds.get(alt.kind, alt.kind)), pairs, alt.cost)

    def _junction_changed(self, *_):
        if self._updating:
            return
        self.alternative_combo.blockSignals(True)
        self.alternative_combo.clear()
        doc = self.controller.document
        junction_id = self.junction_combo.currentData()
        decision = next((d for d in doc.junction_decisions if d.id == junction_id), None) if doc else None
        if decision:
            for alt in decision.alternatives:
                self.alternative_combo.addItem(self._alternative_label(decision, alt), alt.id)
            if decision.chosen:
                self.alternative_combo.setCurrentIndex(self.alternative_combo.findData(decision.chosen))
        self.alternative_combo.blockSignals(False)
        self._alternative_changed()
        self._busy_changed(self.controller.busy)

    def _alternative_changed(self, *_):
        if self._updating:
            return
        doc = self.controller.document
        jid, aid = self.junction_combo.currentData(), self.alternative_combo.currentData()
        decision = next((d for d in doc.junction_decisions if d.id == jid), None) if doc else None
        alt = next((a for a in decision.alternatives if a.id == aid), None) if decision else None
        self.canvas.highlight_junction(jid, alt.pairs if alt else None)

    def _resolve(self):
        jid, aid = self.junction_combo.currentData(), self.alternative_combo.currentData()
        if jid is not None and aid is not None:
            self.controller.resolve(jid, aid)

    def _defer(self):
        jid = self.junction_combo.currentData()
        if jid is not None:
            self.controller.resolve(jid, None)

    def _width_toggled(self, enabled):
        self.canvas.show_diameters = enabled
        self.canvas._redraw()

    def _open_document(self):
        path, _ = QFileDialog.getOpenFileName(self, tr("打开矢量根系文档"), "", tr("根系文档 (*.json)"))
        if path:
            try:
                self.load_document(path)
            except Exception as exc:
                self._show_error(str(exc))

    def load_document(self, path):
        doc = self.facade.load_vector_document(path)
        if doc.is_dicot_trace != self.dicot_workspace:
            raise ValueError(tr("双子叶根系文档与其他根系页面不能混用。"))
        if not doc.is_dicot_trace and doc.is_crown_trace != self.crown_workspace:
            message = "请在冠根识别页打开此文档。" if doc.is_crown_trace else "冠根识别无法打开根系表型beta文档。"
            raise ValueError(tr(message))
        self._leave_dataset_mode()
        self._mask_cache = None
        self._mask_path = doc.source.mask_path if doc.source.mask_path and Path(doc.source.mask_path).is_file() else None
        self._original_path = doc.source.image_path if doc.source.image_path and Path(doc.source.image_path).is_file() else None
        self.mask_name.setText(doc.source.mask_path or tr("矢量文档"))
        background = self._original_path or self._mask_path
        if background:
            size = QImageReader(background).size()
            if (size.width(), size.height()) != (doc.source.width, doc.source.height):
                background = None
        self.canvas.set_background(background, doc.source.width, doc.source.height)
        self._sync_display_mode("image" if background and self._original_path else "mask")
        self.controller.load_document(doc)
        self.canvas.fit_image()
        if not self._mask_path:
            set_text(self.status, "源掩码不可用，已加载矢量结果。")
        elif not self._source_valid:
            set_text(self.status, "源掩码已变化，接续校正已停用。")
        self._busy_changed(False)

    def _save_document(self):
        if self.controller.document is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, tr("保存矢量根系文档"), f"{self.default_filename}.json", tr("根系文档 (*.json)"))
        if path:
            try:
                self.facade.save_vector_document(self.controller.document, path)
                set_text(self.status, "已保存：{}", path)
            except Exception as exc:
                self._show_error(str(exc))

    def _export(self, extension):
        doc = self.controller.document
        if doc is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, tr("导出根系结果"), f"{self.default_filename}.{extension}", f"{extension.upper()} (*.{extension})")
        if not path:
            return
        if not Path(path).suffix:
            path += "."+extension
        try:
            if extension in ("csv", "xlsx"):
                self.facade.export_vector_tables(doc, path, include_global_traits=(extension == "xlsx"))
            elif extension == "svg":
                self.facade.export_vector_svg(doc, path)
            else:
                self.canvas.export_png(path)
            set_text(self.status, "已导出：{}", path)
        except Exception as exc:
            self._show_error(str(exc))


class RootPhenotypeBetaTab(RootVectorTab):
    workspace_title = "根系表型beta"
    mask_status = "待选根"
    modes = (("点选根系", "base"), ("选择根", "select"), ("编辑节点", "nodes"),
             ("校正交汇", "junction"), ("直线测距", "measure"))

    def _build_analysis_controls(self, side):
        repair = QGroupBox("解析参数")
        repair.setToolTip("这些参数仅用于点选根系。")
        form = QFormLayout(repair)
        form.setContentsMargins(8, 10, 8, 8)
        form.setSpacing(6)
        self.gap_limit = _NoWheelDoubleSpinBox()
        self.gap_limit.setRange(0, 200)
        self.gap_limit.setValue(20)
        self.gap_limit.setSuffix(" px")
        self.gap_limit.setToolTip('0 关闭连接，过大可能误连相邻根。')
        form.addRow("断根连接上限:", self.gap_limit)
        self.spur_limit = _NoWheelDoubleSpinBox()
        self.spur_limit.setRange(0, 100)
        self.spur_limit.setValue(5)
        self.spur_limit.setSuffix(" px")
        self.spur_limit.setToolTip('0 保留全部细侧根')
        form.addRow("去毛刺长度:", self.spur_limit)
        for control in (self.gap_limit, self.spur_limit):
            control.valueChanged.connect(self._scale_input_changed)
        side.addWidget(repair)

    def _connect_analysis(self, top):
        self.canvas.baseClicked.connect(self._add_base)
        self.remove_base_btn = self._button("撤销上次点选", self._remove_base, top,
            "移除最后一个选点，并用剩余选点重新解析")
        self.analyze_btn = self._button("重新解析", self._analyze, top, "参数改变后用当前全部选点重新解析")
        self.analyze_btn.setProperty("mdRole", "filled")
        equalize_widths([self.remove_base_btn, self.analyze_btn])

    def _update_analysis_controls(self, busy):
        self.analyze_btn.setEnabled(not busy and bool(self._mask_path) and bool(self._base_marks))
        self.remove_base_btn.setEnabled(bool(self._base_marks))

    def _add_base(self, x, y):
        if self._mask_path is None:
            return
        mask = self._foreground_mask()
        col, row = round(x), round(y)
        if not (0 <= row < mask.shape[0] and 0 <= col < mask.shape[1]) or not mask[row, col]:
            set_text(self.status, "选点不在根系上")
            return
        self._base_marks.append({"id": "base-"+uuid4().hex[:12], "x": x, "y": y})
        self.canvas.set_base_marks(self._base_marks)
        self._analyze()
        if self.controller.busy:
            set_text(self.status, "正在解析 · {} 个选点", len(self._base_marks))

    def _foreground_mask(self):
        cache = getattr(self, "_mask_cache", None)
        if cache is None or cache[0] != self._mask_path:
            from plant_phenotype.root_phenotype.vector.features import load_mask
            cache = (self._mask_path, load_mask(self._mask_path))
            self._mask_cache = cache
        return cache[1]

    def _remove_base(self):
        if not self._base_marks:
            set_text(self.status, "当前没有选点。")
            return
        self._base_marks.pop()
        self.canvas.set_base_marks(self._base_marks)
        if self._base_marks and self._mask_path:
            self._analyze()
            return
        self.controller.reset()
        self._busy_changed(False)
        set_text(self.status, "已撤销全部选点")

    def _analyze(self):
        if not self._base_marks:
            set_text(self.status, "请先选根。")
            return
        if self._mask_path:
            mm_per_px = self._current_mm_per_pixel()
            self.controller.analyze(self._mask_path, [], self._original_path,
                selection_points=list(self._base_marks),
                config={"mm_per_pixel": mm_per_px,
                        "connect_gap_px": self.gap_limit.value(), "spur_length_px": self.spur_limit.value()})
