"""Select multiple root systems, review detections and export matching crops."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from PIL.Image import DecompressionBombError
from PyQt6.QtCore import QSignalBlocker, Qt
from PyQt6.QtGui import QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QCheckBox, QDoubleSpinBox, QGridLayout, QGroupBox, QHBoxLayout, QLabel,
    QLineEdit, QListWidget, QMessageBox, QProgressBar, QPushButton, QSizePolicy,
    QSplitter, QVBoxLayout, QWidget,
)

from plant_phenotype.datasets.paths import workspace_root
from plant_phenotype.gui.dataset_panel import DatasetSamplePanel
from plant_phenotype.gui.i18n import set_text, tr
from plant_phenotype.gui.roi_canvas import RoiCanvas
from plant_phenotype.gui.segmentation_preview import numpy_rgb_to_qimage
from plant_phenotype.gui.utils import browse_directory, browse_file, paired_file
from plant_phenotype.image_io import DEFAULT_IMAGE_EXTENSIONS
from plant_phenotype.roi import Roi
from plant_phenotype.roi.images import preview_rgb, read_image


def _button(text, action, role=None):
    button = QPushButton(text)
    button.clicked.connect(action)
    if role:
        button.setProperty("mdRole", role)
    return button


def _threshold(value):
    spin = QDoubleSpinBox()
    spin.setRange(0, 1)
    spin.setSingleStep(0.05)
    spin.setValue(value)
    return spin


class RoiTab(QWidget):
    def __init__(self, parent=None, *, platform_app):
        super().__init__(parent)
        self._tasks = platform_app.tasks
        self._task_id = None
        self._image = self._mask = None
        self._source_key = None
        self._drafts: dict[tuple[Path, int], list[Roi]] = {}
        self._rois: list[Roi] = []
        self._undo = []
        self._redo = []
        self.setProperty("mdDensity", "compact")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 4)
        split = QSplitter()
        split.setChildrenCollapsible(False)
        layout.addWidget(split, 1)

        sources = QWidget()
        left = QVBoxLayout(sources)
        left.setContentsMargins(0, 0, 0, 0)
        self._open_btn = _button("打开图像", self._open_image, "tonal")
        left.addWidget(self._open_btn)
        self._panel = DatasetSamplePanel(platform_app.datasets, show_dataset_info=False, show_tooltips=False)
        self._panel.sampleSelected.connect(self._open_sample)
        self._panel.dataRefreshed.connect(self._sync_sample_mask)
        self._panel.displayModeChanged.connect(self._show_image)
        left.addWidget(self._panel, 1)
        split.addWidget(sources)
        split.addWidget(self._build_view())
        split.addWidget(self._build_controls())
        split.setStretchFactor(1, 1)
        split.setSizes([220, 760, 278])

        bottom = QHBoxLayout()
        self.status = QLabel()
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setProperty("mdRole", "status")
        self.status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        bottom.addWidget(self.status, 1)
        self._progress = QProgressBar()
        self._progress.setMaximumWidth(175)
        bottom.addWidget(self._progress)
        self._cancel_btn = _button("取消任务", self._cancel)
        bottom.addWidget(self._cancel_btn)
        layout.addLayout(bottom)
        if self._tasks:
            self._tasks.task_state_changed.connect(self._task_changed)
        for key, button in ((QKeySequence.StandardKey.Undo, self._undo_btn),
                            (QKeySequence.StandardKey.Redo, self._redo_btn),
                            (QKeySequence.StandardKey.Delete, self._delete_btn)):
            shortcut = QShortcut(key, self, activated=button.click)
            shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self._refresh()

    def _build_view(self):
        view = QWidget()
        layout = QVBoxLayout(view)
        layout.setContentsMargins(0, 0, 0, 0)
        bar = QHBoxLayout()
        bar.addStretch(1)
        self.canvas = RoiCanvas()
        self.canvas.roiCreated.connect(self._add)
        self.canvas.roiEdited.connect(self._edit)
        self.canvas.selectionChanged.connect(self._select)
        self._undo_btn = _button("撤销", lambda: self._restore(self._undo, self._redo))
        self._redo_btn = _button("重做", lambda: self._restore(self._redo, self._undo))
        bar.addWidget(self._undo_btn)
        bar.addWidget(self._redo_btn)
        self._zoom_buttons = (
            _button("−", self.canvas.zoom_out), _button("+", self.canvas.zoom_in),
            _button("适应画面", self.canvas.fit_image),
        )
        for button in self._zoom_buttons:
            bar.addWidget(button)
        layout.addLayout(bar)
        layout.addWidget(self.canvas, 1)
        return view

    def _build_controls(self):
        controls = QWidget()
        layout = QVBoxLayout(controls)
        layout.setContentsMargins(0, 0, 0, 0)
        self._detector = QGroupBox("目标检测")
        grid = QGridLayout(self._detector)
        grid.setContentsMargins(8, 10, 8, 8)
        self._model = QLineEdit()
        self._model.textChanged.connect(self._refresh)
        grid.addWidget(self._model, 0, 0, 1, 2)
        grid.addWidget(_button("选择模型", self._browse_model), 0, 2)
        self._confidence = _threshold(0.25)
        self._iou = _threshold(0.45)
        grid.addWidget(QLabel("置信度"), 1, 0)
        grid.addWidget(self._confidence, 1, 1, 1, 2)
        grid.addWidget(QLabel("去重阈值 (IoU)"), 2, 0)
        grid.addWidget(self._iou, 2, 1, 1, 2)
        self._detect_btn = _button("检测根系", self._detect, "tonal")
        grid.addWidget(self._detect_btn, 3, 0, 1, 3)
        layout.addWidget(self._detector)

        self._count = QLabel()
        layout.addWidget(self._count)
        self._list = QListWidget()
        self._list.currentRowChanged.connect(self._select)
        layout.addWidget(self._list, 1)
        actions = QHBoxLayout()
        self._delete_btn = _button("删除", self._delete)
        self._clear_btn = _button("清空选框", lambda: self._commit([], -1))
        actions.addWidget(self._delete_btn)
        actions.addWidget(self._clear_btn)
        layout.addLayout(actions)
        self._with_mask = QCheckBox("同时裁剪掩码")
        layout.addWidget(self._with_mask)
        self._export_btn = _button("导出全部 ROI", self._export, "filled")
        layout.addWidget(self._export_btn)
        return controls

    def _open_image(self):
        extensions = " ".join("*" + ext for ext in DEFAULT_IMAGE_EXTENSIONS)
        path = browse_file(self, tr("打开图像"), "last_dir/roi_image", tr("图像 ({})", extensions))
        if path:
            self.load_image(path)

    def _open_sample(self, dataset_id, sample_id):
        dataset = self._panel.dataset()
        if dataset is None or dataset.id != dataset_id:
            return
        sample = dataset.sample(sample_id)
        if sample:
            self.load_image(dataset.abs(sample.image), mask_path=dataset.abs(sample.mask) if sample.mask else None,
                            from_dataset=True)

    def load_image(self, path, *, mask_path=None, from_dataset=False):
        if self._task_id:
            return
        path = Path(path).resolve()
        try:
            key = (path, path.stat().st_mtime_ns)
            image = read_image(path)
        except (OSError, ValueError, DecompressionBombError) as exc:
            self._panel.clear_selection()
            QMessageBox.warning(self, tr("打开图像"), tr("无法加载: {}", exc))
            return
        if not from_dataset:
            self._panel.clear_selection()
            if not mask_path:
                mask_path = paired_file(path, path.stem + "_mask")
        self._source_key = key
        self._image = image
        self.status.clear()
        self._read_mask(mask_path)
        self._with_mask.setChecked(self._mask is not None)
        self._undo.clear()
        self._redo.clear()
        self._rois = self._drafts.get(key, [])
        if self._mask is None or not from_dataset:
            with QSignalBlocker(self._panel):
                self._panel.set_display_mode("image")
        self._show_image()
        self._render(0 if self._rois else -1)

    def _read_mask(self, mask_path):
        self._mask = None
        if mask_path:
            try:
                mask = read_image(Path(mask_path))
                if mask.size == self._image.size:
                    self._mask = mask
            except (OSError, ValueError, DecompressionBombError):
                pass
            if self._mask is None:
                set_text(self.status, "掩码不可用")

    def _sync_sample_mask(self):
        # Annotation and segmentation can change the selected sample in another tab.
        dataset = self._panel.dataset()
        sample_id = self._panel.selected_sample_id()
        if not sample_id or not dataset or not self._source_key:
            return
        sample = dataset.sample(sample_id)
        include = self._mask is None or self._with_mask.isChecked()
        self._read_mask(dataset.abs(sample.mask) if sample and sample.mask else None)
        self._with_mask.setChecked(include and self._mask is not None)
        if self._panel.display_mode() == "mask":
            if self._mask is None:
                self._panel.set_display_mode("image")
            else:
                self._show_image()
        self._refresh()

    def _show_image(self):
        show_mask = self._panel.display_mode() == "mask"
        if show_mask and self._mask is None:
            with QSignalBlocker(self._panel):
                self._panel.set_display_mode("image")
            set_text(self.status, "无匹配掩码")
            return
        if self._image is not None:
            rgb = preview_rgb(self._mask if show_mask else self._image, mask=show_mask)
            self.canvas.set_image(numpy_rgb_to_qimage(rgb))
            self.canvas.set_rois(self._rois, self._list.currentRow())

    def _select(self, index):
        with QSignalBlocker(self._list):
            self._list.setCurrentRow(index)
        self.canvas.set_selected(index)
        self._refresh()

    def _render(self, selected):
        with QSignalBlocker(self._list):
            self._list.clear()
            for i, r in enumerate(self._rois):
                label = tr("手动") if r.score is None or r.edited else f"{r.score:.1%}"
                self._list.addItem(f"  {i + 1}    ·    {r.x2 - r.x1} × {r.y2 - r.y1} px    ·    {label}")
            self._list.setCurrentRow(selected)
        set_text(self._count, "根系选框  ·  {}", len(self._rois))
        self.canvas.set_rois(self._rois, selected)
        self._refresh()

    def retranslate_data(self):
        self._render(self._list.currentRow())

    def _commit(self, rois, selected):
        if rois == self._rois:
            return
        self._undo.append((self._rois, self._list.currentRow()))
        self._redo.clear()
        self._apply(rois, selected)

    def _restore(self, stack, opposite):
        if stack:
            opposite.append((self._rois, self._list.currentRow()))
            self._apply(*stack.pop())

    def _apply(self, rois, selected):
        self.status.clear()
        self._drafts[self._source_key] = self._rois = rois
        self._render(selected)

    def _add(self, roi):
        self._commit([*self._rois, roi], len(self._rois))

    def _edit(self, index, roi):
        # A user-corrected detection becomes a manual box for subsequent runs.
        rois = self._rois.copy()
        rois[index] = replace(roi, edited=True)
        self._commit(rois, index)

    def _delete(self):
        index = self._list.currentRow()
        if index >= 0:
            rois = self._rois.copy()
            rois.pop(index)
            self._commit(rois, min(index, len(rois) - 1))

    def _refresh(self):
        busy = bool(self._task_id)
        ready = self._image is not None and not busy
        self._open_btn.setEnabled(not busy)
        self._panel.setEnabled(not busy)
        self._detector.setEnabled(not busy)
        self.canvas.setEnabled(ready)
        self._undo_btn.setEnabled(ready and bool(self._undo))
        self._redo_btn.setEnabled(ready and bool(self._redo))
        for button in self._zoom_buttons:
            button.setEnabled(ready)
        self._delete_btn.setEnabled(ready and self._list.currentRow() >= 0)
        self._clear_btn.setEnabled(ready and bool(self._rois))
        self._with_mask.setEnabled(ready and self._mask is not None)
        self._export_btn.setEnabled(ready and bool(self._rois) and self._tasks is not None)
        self._detect_btn.setEnabled(ready and bool(self._model.text().strip()) and self._tasks is not None)
        self._progress.setVisible(busy)
        self._cancel_btn.setVisible(busy)

    def _browse_model(self):
        path = browse_file(self, tr("选择检测模型"), "last_dir/roi_model", "Faster R-CNN / YOLO (*.pth *.onnx *.pt)",
                           str(workspace_root() / "weights"))
        if path:
            self._model.setText(Path(path).as_posix())

    def _detect(self):
        model = Path(self._model.text().strip())
        if not model.is_file() or model.suffix.lower() not in (".onnx", ".pt", ".pth"):
            QMessageBox.warning(self, tr("目标检测"), tr("请选择有效的检测权重。"))
            return
        if model.suffix.lower() == ".pt":
            dialog = QMessageBox(QMessageBox.Icon.Warning, tr("目标检测"),
                                 tr(".pt 模型可能执行代码\n{}", model), parent=self)
            load = dialog.addButton(tr("信任并加载"), QMessageBox.ButtonRole.AcceptRole)
            dialog.setDefaultButton(dialog.addButton(QMessageBox.StandardButton.Cancel))
            dialog.exec()
            if dialog.clickedButton() != load:
                return
        set_text(self.status, "正在检测根系…")
        self._start("roi.detect", model_path=str(model), confidence=self._confidence.value(), iou=self._iou.value())

    def _export(self):
        folder = browse_directory(self, tr("选择导出目录"), "last_dir/roi_export", str(workspace_root()))
        if folder:
            set_text(self.status, "正在导出 ROI…")
            self._start("roi.export", directory=folder, source=self._source_key[0], rois=self._rois,
                        mask=self._mask if self._with_mask.isChecked() else None)

    def _start(self, tool, **inputs):
        self._task_id = self._tasks.run_tool(tool, dict(inputs, image=self._image))
        self._progress.setRange(0, 0)
        self._cancel_btn.setEnabled(True)
        self._refresh()

    def _cancel(self):
        self._cancel_btn.setEnabled(False)
        set_text(self.status, "正在取消…")
        self._tasks.cancel(self._task_id)

    def _task_changed(self, state):
        if not self._task_id or state.id != self._task_id:
            return
        if state.status in ("queued", "running"):
            if state.progress is not None:
                self._progress.setRange(0, 100)
                self._progress.setValue(round(state.progress * 100))
            return
        self._task_id = None
        self._refresh()
        if state.status == "cancelled":
            set_text(self.status, "已取消")
        elif state.status == "failed":
            self.status.clear()
            QMessageBox.warning(self, tr("任务失败"), tr(state.error or state.message))
        elif state.tool_id == "roi.detect":
            self._apply_detections(state.result.artifacts[0].data)
        else:
            path = state.result.artifacts[0].path
            set_text(self.status, "已导出 {} 个 ROI 至 {}", len(self._rois), path.as_posix())

    def _apply_detections(self, detections):
        if not detections:
            set_text(self.status, "未检测到根系")
            return
        manual = [roi for roi in self._rois if roi.score is None or roi.edited]
        threshold = self._iou.value()
        new = [r for r in detections if not any(r.box == m.box or r.iou(m) > threshold for m in manual)]
        self._commit(manual + new, len(manual) if new else 0)
        self.status.clear()
