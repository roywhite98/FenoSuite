# -*- coding: utf-8 -*-
"""当前数据集样本面板：切换共享的当前数据集，按状态筛选样本，选中时发出信号。"""
from __future__ import annotations

from typing import Callable, Optional

from PyQt6.QtCore import QModelIndex, QSignalBlocker, QTimer, Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from .i18n import set_text, tr
from .names import DatasetComboBox
from .sample_model import SampleTableView
from plant_phenotype.datasets.schema import TASK_TYPE_LABELS, Sample
from plant_phenotype.datasets.store import Dataset

_FILTERS = (("all", "全部"), ("annotated", "已标注"), ("unlabeled", "未标注"), ("predicted", "预测/候选"))
_SORTS = (("default", "默认顺序"), ("uncertainty", "不确定性优先"))


class DatasetSamplePanel(QWidget):
    sampleSelected = pyqtSignal(str, str)  # dataset_id, sample_id
    dataRefreshed = pyqtSignal()
    displayModeChanged = pyqtSignal(str)  # "image" 或 "mask"

    def __init__(self, service, parent=None, sample_filter: Optional[Callable[[Sample], bool]] = None,
                 empty_hint: str = "", default_display: str = "image", *,
                 show_dataset_info: bool = False, show_tooltips: bool = True) -> None:
        super().__init__(parent)
        self._service = service
        self._sample_filter = sample_filter
        self._empty_hint = empty_hint
        self._show_dataset_info = show_dataset_info
        self._dataset: Dataset | None = None
        self._selected_id: str | None = None
        self._display_mode = "mask" if default_display == "mask" else "image"
        self._pending = False
        self._pending_full = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        layout.addWidget(QLabel("当前数据集:"))
        self._combo = DatasetComboBox()
        self._combo.setProperty("dataItems", True)
        if show_tooltips:
            self._combo.setToolTip("所有页面共享当前数据集")
        self._combo.currentIndexChanged.connect(self._on_combo_changed)
        layout.addWidget(self._combo)

        self._info = QLabel("")
        self._info.setWordWrap(True)
        self._info.setProperty("mdRole", "caption")
        layout.addWidget(self._info)

        row = QHBoxLayout()
        row.addWidget(QLabel("筛选:"))
        self._filter = QComboBox()
        self._filter.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        for key, label in _FILTERS:
            self._filter.addItem(label, key)
        self._filter.currentIndexChanged.connect(self._fill_samples)
        row.addWidget(self._filter, 1)
        self._sort = QComboBox()
        self._sort.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        for key, label in _SORTS:
            self._sort.addItem(label, key)
        if show_tooltips:
            self._sort.setToolTip("按模型预测不确定性降序排列，优先审核最难样本")
        self._sort.currentIndexChanged.connect(self._fill_samples)
        row.addWidget(self._sort, 1)
        layout.addLayout(row)

        view_row = QHBoxLayout()
        view_row.addWidget(QLabel("显示:"))
        self._view_group = QButtonGroup(self)
        self._view_group.setExclusive(True)
        self._image_btn = QPushButton("原图")
        self._mask_btn = QPushButton("掩码")
        for key, button in (("image", self._image_btn), ("mask", self._mask_btn)):
            button.setCheckable(True)
            if show_tooltips:
                button.setToolTip("切换当前样本在画布上显示原图或对应掩码")
            self._view_group.addButton(button)
            button.clicked.connect(lambda _checked=False, mode=key: self.set_display_mode(mode))
            view_row.addWidget(button)
        self._image_btn.setChecked(self._display_mode == "image")
        self._mask_btn.setChecked(self._display_mode == "mask")
        layout.addLayout(view_row)

        self._list = SampleTableView(compact=True, show_tooltips=show_tooltips)
        self._list.selectionModel().currentChanged.connect(self._on_item_changed)
        layout.addWidget(self._list, 1)

        service.on_current_changed(self._on_service_current)
        service.on_dataset_changed(self._on_service_changed)
        self.destroyed.connect(lambda *_: self._detach(service))
        self.refresh()

    def _detach(self, service) -> None:
        service.remove_listener(self._on_service_current)
        service.remove_listener(self._on_service_changed)

    # ---------- 外部接口 ----------
    def dataset(self) -> Dataset | None:
        return self._dataset

    def selected_sample_id(self) -> str | None:
        return self._selected_id

    def display_mode(self) -> str:
        """当前画布应显示 ``image``（原图）或 ``mask``（掩码）。"""
        return self._display_mode

    def set_display_mode(self, mode: str) -> None:
        mode = "mask" if mode == "mask" else "image"
        button = self._mask_btn if mode == "mask" else self._image_btn
        button.setChecked(True)
        if mode == self._display_mode:
            return
        self._display_mode = mode
        self.displayModeChanged.emit(mode)

    def refresh(self) -> None:
        self._refresh_combo_only()
        try:
            self._dataset = self._service.current()
        except Exception as e:
            self._dataset = None
            set_text(self._info, "加载失败: {}", e)
            self._info.show()
        else:
            self._info.setVisible(self._show_dataset_info and self._dataset is not None)
            if self._show_dataset_info:
                self._update_info()
        self._fill_samples()
        self.dataRefreshed.emit()

    def select_sample(self, sample_id: str, emit: bool = True) -> bool:
        row = self._list.model().row_for(sample_id)
        if row is None:
            return False
        self._selected_id = sample_id
        if emit:
            self._list.setCurrentRow(row)
        else:
            with QSignalBlocker(self):
                self._list.setCurrentRow(row)
        return True

    def relative_sample_id(self, delta: int) -> str | None:
        """Look up a neighbour in the currently filtered and sorted sample order."""
        sample = self._list.model().sample_at(self._list.currentRow() + delta)
        return sample.id if sample is not None else None

    def select_relative(self, delta: int) -> bool:
        sample_id = self.relative_sample_id(delta)
        return sample_id is not None and self.select_sample(sample_id)

    def clear_selection(self) -> None:
        self._list.selectionModel().clear()
        self._selected_id = None

    # ---------- 内部 ----------
    def retranslate_data(self) -> None:
        if self._combo.count():
            self._combo.setItemText(0, tr("未选择"))
        if self._dataset is None:
            return
        if self._show_dataset_info:
            self._update_info()
        self._list.model().retranslate()

    def _update_info(self) -> None:
        ds = self._dataset
        if ds is None:
            self._info.clear()
            return
        s = ds.summary()
        text = tr("{} · {} 张 · 已标注 {} · 预测 {}", tr(TASK_TYPE_LABELS.get(s.task_type, s.task_type)),
                  s.n_samples, s.n_annotated, s.n_predicted)
        if s.has_splits:
            text += "\n" + s.split_text(tr)
        if ds.meta.task_type == "instance":
            text += "\n" + tr("实例分割标注仅供预览。")
        self._info.setText(text)

    def _fill_samples(self) -> None:
        self._list.model().refresh(
            self._dataset, self._filter.currentData(), predicate=self._sample_filter,
            uncertainty_first=self._sort.currentData() == "uncertainty", empty_hint=self._empty_hint,
        )
        if self._selected_id:
            self.select_sample(self._selected_id, emit=False)

    def _on_combo_changed(self, _index: int) -> None:
        did = self._combo.currentData()
        try:
            self._service.set_current(did)
        except ValueError as e:
            QMessageBox.warning(self, tr("数据集"), str(e))
            self.refresh()

    def _on_item_changed(self, item: QModelIndex, _prev) -> None:
        if not item.isValid() or self._dataset is None:
            return
        sid = item.data(Qt.ItemDataRole.UserRole)
        if not sid:
            return
        self._selected_id = sid
        self.sampleSelected.emit(self._dataset.id, sid)

    def _schedule(self, full: bool) -> None:
        # 回调可能来自本面板的选中信号处理过程，延迟到下一轮事件循环再重建列表
        self._pending_full = self._pending_full or full
        if not self._pending:
            self._pending = True
            QTimer.singleShot(0, self._run_pending)

    def _run_pending(self) -> None:
        full, self._pending, self._pending_full = self._pending_full, False, False
        if full:
            self.refresh()
        else:
            self._refresh_combo_only()

    def _on_service_current(self, _did) -> None:
        self._selected_id = None
        self._schedule(True)

    def _on_service_changed(self, did) -> None:
        self._schedule(did is None or self._dataset is None or did == self._dataset.id)

    def _refresh_combo_only(self) -> None:
        current = self._service.current_id
        self._combo.blockSignals(True)
        self._combo.clear()
        self._combo.addItem(tr("未选择"), None)
        for s in self._service.store.list_summaries():
            self._combo.addItem(s.name, s.id)
        self._combo.setCurrentIndex(max(0, self._combo.findData(current) if current else 0))
        self._combo.blockSignals(False)
        self._combo.updateGeometry()
