# -*- coding: utf-8 -*-
"""图像分割与目标检测的单张预览和批量预测。"""
from __future__ import annotations

from html import escape
import logging
import time
from pathlib import Path
import numpy as np
from plant_phenotype.gui.i18n import set_text, tr

from PyQt6.QtCore import Qt, QSignalBlocker
from PyQt6.QtGui import QPixmap, QKeyEvent, QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QPlainTextEdit,
    QFileDialog,
    QMessageBox,
    QGroupBox,
    QGridLayout,
    QCheckBox,
    QButtonGroup,
    QSplitter,
    QSlider,
    QDoubleSpinBox,
    QSpinBox,
    QStackedWidget,
    QComboBox,
    QInputDialog,
    QSizePolicy,
)

from plant_phenotype.datasets.mask_io import color_key, write_label_mask
from plant_phenotype.datasets.schema import LabelClass
from plant_phenotype.datasets.paths import workspace_root
from plant_phenotype.gui.names import NameLabel
from plant_phenotype.gui.utils import browse_directory, browse_file, match_width
from plant_phenotype.gui.segmentation_preview import PreviewCanvasView, numpy_rgb_to_qimage
from plant_phenotype.segmentation.facade import get_facade
from plant_phenotype.segmentation.predict import checkpoint_defaults, list_input_images


class SegmentationTab(QWidget):
    """使用权重内的模型设置，单张预览和批量分割共用后处理参数。"""

    def __init__(self, parent=None, platform_app=None):
        super().__init__(parent)
        self._platform_app = platform_app
        self._task_id: str | None = None
        self._task_kind: str | None = None
        self._task_logs_shown = 0
        self._stop_requested = False
        self._preview_image_rgb: np.ndarray | None = None
        self._preview_mask: np.ndarray | None = None
        self._preview_classes: list[LabelClass] = []
        self._preview_image_list: list = []
        self._preview_index: int = -1
        self._preview_mask_alpha: float = 0.45
        self._preview_show_mask: bool = True
        self.setProperty("mdDensity", "compact")
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 8, 12, 12)

        self._detection = False
        self._paths_by_task = {}
        self._prediction_modes = QButtonGroup(self)
        task_row = QHBoxLayout()
        for index, label in enumerate(("图像分割", "目标检测")):
            button = QPushButton(label)
            button.setCheckable(True)
            button.setChecked(index == 0)
            self._prediction_modes.addButton(button, index)
            task_row.addWidget(button)
        self._prediction_modes.idClicked.connect(self._select_prediction)
        task_row.addStretch()
        layout.addLayout(task_row)
        grp = QGroupBox("路径")
        grp.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        grid = QGridLayout(grp)
        grid.setVerticalSpacing(6)
        grid.setHorizontalSpacing(8)
        grid.setContentsMargins(8, 8, 8, 8)
        grid.setColumnStretch(1, 1)
        grid.addWidget(QLabel("权重文件:"), 0, 0)
        self._ckpt_edit = QLineEdit()
        if platform_app is not None:
            checkpoint = platform_app.context.get_last_checkpoint_path()
            if checkpoint:
                self._ckpt_edit.setText(Path(checkpoint).as_posix())
        grid.addWidget(self._ckpt_edit, 0, 1)
        self._btn_ckpt = QPushButton("浏览")
        self._btn_ckpt.clicked.connect(self._browse_checkpoint)
        grid.addWidget(self._btn_ckpt, 0, 2)

        grid.addWidget(QLabel("图像来源:"), 1, 0)
        self._source_combo = QComboBox()
        self._source_combo.addItem("当前数据集", "dataset")
        self._source_combo.addItem("自定义目录", "dir")
        grid.addWidget(self._source_combo, 1, 1)
        self._scope_combo = QComboBox()
        self._scope_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self._scope_combo.addItem("全部样本", "all")
        self._scope_combo.addItem("仅未标注与预测", "non_annotated")
        self._scope_combo.addItem("仅未标注", "unlabeled")
        self._scope_combo.setToolTip("选择批量预测时使用的数据集样本范围。")
        grid.addWidget(self._scope_combo, 1, 2)

        grid.addWidget(QLabel("图像目录:"), 2, 0)
        self._image_edit = QLineEdit()
        self._image_edit.textChanged.connect(self._image_edit.setToolTip)
        grid.addWidget(self._image_edit, 2, 1)
        self._btn_img = QPushButton("浏览")
        self._btn_img.clicked.connect(self._browse_image_dir)
        grid.addWidget(self._btn_img, 2, 2)

        grid.addWidget(QLabel("输出目录:"), 3, 0)
        self._output_edit = QLineEdit()
        grid.addWidget(self._output_edit, 3, 1)
        btn_out = QPushButton("浏览")
        btn_out.clicked.connect(self._browse_output)
        grid.addWidget(btn_out, 3, 2)

        layout.addWidget(grp)

        parameters = QHBoxLayout()
        parameters.addWidget(QLabel("分割阈值:"))
        self._threshold_spin = QDoubleSpinBox()
        self._threshold_spin.setDecimals(3)
        self._threshold_spin.setRange(0, 1)
        self._threshold_spin.setSingleStep(0.05)
        self._threshold_spin.setToolTip("降低阈值可保留更多前景。多类别模型设为 0 时直接选取得分最高的类别。")
        parameters.addWidget(self._threshold_spin)
        parameters.addSpacing(12)
        parameters.addWidget(QLabel("最小连通域面积:"))
        self._min_area_spin = QSpinBox()
        self._min_area_spin.setRange(0, 2147483647)
        self._min_area_spin.setSuffix(" px²")
        self._min_area_spin.setToolTip("按类别过滤小于该面积的区域，面积按模型输出尺寸计算。设为 0 关闭过滤。")
        parameters.addWidget(self._min_area_spin)
        parameters.addSpacing(8)
        parameters.addWidget(QLabel("滞后低阈值:"))
        self._hysteresis_spin = QDoubleSpinBox()
        self._hysteresis_spin.setDecimals(3)
        self._hysteresis_spin.setRange(0, 1)
        self._hysteresis_spin.setSingleStep(0.05)
        self._hysteresis_spin.setToolTip("沿高置信种子补全暗弱细根的低阈值（须小于分割阈值，0 关闭）")
        parameters.addWidget(self._hysteresis_spin)
        self._tta_check = QCheckBox("翻转 TTA")
        self._tta_check.setToolTip("水平/垂直翻转集成推理，提升细根连续性并强化不确定性估计")
        parameters.addWidget(self._tta_check)
        self._reset_params_btn = QPushButton("恢复权重默认值")
        self._reset_params_btn.clicked.connect(self._reset_parameters)
        parameters.addWidget(self._reset_params_btn)
        parameters.addStretch()
        self._seg_parameters = QWidget()
        parameters.setContentsMargins(0, 0, 0, 0)
        self._seg_parameters.setLayout(parameters)
        layout.addWidget(self._seg_parameters)
        self._det_parameters = QWidget()
        det_row = QHBoxLayout(self._det_parameters)
        det_row.setContentsMargins(0, 0, 0, 0)
        det_row.addWidget(QLabel("Faster R-CNN"))
        self._confidence = QDoubleSpinBox()
        self._iou = QDoubleSpinBox()
        for title, spin, value in (("置信度", self._confidence, .25), ("去重阈值 (IoU)", self._iou, .45)):
            spin.setRange(0, 1)
            spin.setSingleStep(.05)
            spin.setValue(value)
            spin.valueChanged.connect(self._parameters_changed)
            det_row.addWidget(QLabel(title))
            det_row.addWidget(spin)
        det_row.addStretch()
        self._det_parameters.hide()
        layout.addWidget(self._det_parameters)

        cpu_row = QHBoxLayout()
        self._no_cuda_check = QCheckBox("仅使用 CPU")
        cpu_row.addWidget(self._no_cuda_check)
        self._store_label = QLabel("结果入库:")
        cpu_row.addWidget(self._store_label)
        self._store_combo = QComboBox()
        self._store_combo.addItem("不入库", "none")
        self._store_combo.addItem("写回当前数据集", "current")
        self._store_combo.addItem("另存为新数据集", "new")
        cpu_row.addWidget(self._store_combo)
        self._protect_annotated_check = QCheckBox("保留已标注")
        self._protect_annotated_check.setToolTip("写回当前数据集时跳过已标注样本；取消勾选则允许覆盖粗糙标注后重新审核")
        cpu_row.addWidget(self._protect_annotated_check)
        self._start_btn = QPushButton("开始分割")
        self._start_btn.setProperty("mdRole", "filled")
        self._start_btn.clicked.connect(self._start_prediction)
        cpu_row.addWidget(self._start_btn)
        self._detect_btn = QPushButton("批量检测")
        self._detect_btn.setProperty("mdRole", "filled")
        self._detect_btn.clicked.connect(self._start_prediction)
        self._detect_btn.hide()
        cpu_row.addWidget(self._detect_btn)
        self._stop_btn = QPushButton("停止")
        self._stop_btn.setEnabled(False)
        self._stop_btn.clicked.connect(self._stop_task)
        cpu_row.addWidget(self._stop_btn)
        cpu_row.addStretch()
        layout.addLayout(cpu_row)

        layout.setSpacing(8)

        main_splitter = QSplitter(Qt.Orientation.Horizontal)

        preview_grp = QGroupBox("单张预览")
        preview_layout = QVBoxLayout(preview_grp)
        preview_layout.setContentsMargins(8, 8, 8, 8)
        preview_layout.setSpacing(6)
        preview_row = QHBoxLayout()
        preview_row.addWidget(QLabel("预览图像:"))
        self._preview_image_edit = QLineEdit()
        self._preview_image_edit.textChanged.connect(self._preview_image_edit.setToolTip)
        preview_row.addWidget(self._preview_image_edit)
        self._preview_browse_btn = QPushButton("浏览")
        self._preview_browse_btn.clicked.connect(self._browse_preview_image)
        preview_row.addWidget(self._preview_browse_btn)
        self._preview_btn = QPushButton("运行预览")
        self._preview_btn.setProperty("mdRole", "tonal")
        self._preview_btn.clicked.connect(self._run_preview)
        preview_row.addWidget(self._preview_btn)
        preview_layout.addLayout(preview_row)
        ctrl_row = QHBoxLayout()
        ctrl_row.addWidget(QLabel("掩码透明度:"))
        self._preview_alpha_slider = QSlider(Qt.Orientation.Horizontal)
        self._preview_alpha_slider.setRange(0, 100)
        self._preview_alpha_slider.setValue(45)
        self._preview_alpha_slider.valueChanged.connect(self._on_preview_alpha_changed)
        ctrl_row.addWidget(self._preview_alpha_slider, 1)
        self._preview_alpha_label = QLabel("45%")
        ctrl_row.addWidget(self._preview_alpha_label)
        self._preview_show_mask_check = QCheckBox("显示掩码")
        self._preview_show_mask_check.setChecked(True)
        self._preview_show_mask_check.toggled.connect(self._on_preview_show_mask_toggled)
        ctrl_row.addWidget(self._preview_show_mask_check)
        self._save_mask_btn = QPushButton("保存掩码")
        self._save_mask_btn.setToolTip("按原图尺寸保存 PNG 掩码，保留类别编号，不含叠加效果。")
        self._save_mask_btn.setEnabled(False)
        self._save_mask_btn.clicked.connect(self._save_preview_mask)
        ctrl_row.addWidget(self._save_mask_btn)
        ctrl_row.setContentsMargins(0, 0, 0, 0)
        self._mask_controls = QWidget()
        self._mask_controls.setLayout(ctrl_row)
        preview_layout.addWidget(self._mask_controls)
        self._preview_info_label = NameLabel()
        self._preview_info_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._preview_info_label.setProperty("mdRole", "caption")
        self._preview_info_label.hide()
        preview_layout.addWidget(self._preview_info_label)
        self._preview_legend = QLabel()
        self._preview_legend.setWordWrap(True)
        self._preview_legend.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._preview_legend.hide()
        preview_layout.addWidget(self._preview_legend)
        self._preview_canvas = PreviewCanvasView()
        self._preview_canvas.setObjectName("previewCanvas")
        self._preview_canvas.setMinimumSize(280, 200)
        self._preview_placeholder = QLabel()
        self._preview_placeholder.setObjectName("previewPlaceholder")
        self._preview_placeholder.setMinimumSize(280, 200)
        self._preview_placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._preview_stack = QStackedWidget()
        self._preview_stack.addWidget(self._preview_canvas)
        self._preview_stack.addWidget(self._preview_placeholder)
        self._preview_stack.setCurrentWidget(self._preview_placeholder)
        self._preview_image_edit.textChanged.connect(self._preview_source_changed)
        preview_layout.addWidget(self._preview_stack, 1)
        main_splitter.addWidget(preview_grp)
        # 用 QShortcut 保证在 Tab 内任意控件有焦点时 ← → 都能切换预览
        self._shortcut_prev = QShortcut(QKeySequence(Qt.Key.Key_Left), self)
        self._shortcut_prev.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self._shortcut_prev.activated.connect(lambda: self._preview_go(-1))
        self._shortcut_next = QShortcut(QKeySequence(Qt.Key.Key_Right), self)
        self._shortcut_next.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self._shortcut_next.activated.connect(lambda: self._preview_go(1))

        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)
        right_layout.setContentsMargins(0, 0, 0, 0)
        self._log = QPlainTextEdit()
        self._log.setReadOnly(True)
        self._log.setPlaceholderText("预测日志")
        right_layout.addWidget(self._log)
        main_splitter.addWidget(right_widget)
        main_splitter.setSizes([420, 380])
        layout.addWidget(main_splitter, 1)
        match_width(
            [self._preview_browse_btn, self._preview_btn, self._stop_btn, self._save_mask_btn],
            self._start_btn,
        )
        if platform_app is not None:
            platform_app.tasks.task_state_changed.connect(self._on_task_state_changed)

        self._pending_store: dict | None = None
        service = self._dataset_service()
        if service is None:
            self._source_combo.setCurrentIndex(self._source_combo.findData("dir"))
            self._source_combo.setEnabled(False)
            self._store_combo.setEnabled(False)
        self._source_combo.currentIndexChanged.connect(self._on_source_changed)
        self._store_combo.currentIndexChanged.connect(self._on_source_changed)
        self._on_source_changed()
        self._ckpt_edit.textChanged.connect(self._checkpoint_changed)
        self._threshold_spin.valueChanged.connect(self._parameters_changed)
        self._min_area_spin.valueChanged.connect(self._parameters_changed)
        self._hysteresis_spin.valueChanged.connect(self._parameters_changed)
        self._tta_check.toggled.connect(self._parameters_changed)
        self._checkpoint_changed()

    def _select_prediction(self, index):
        detection = index == 1
        if self._task_id or self._detection == detection:
            return
        from plant_phenotype.app.data_context import KEY_LAST_DETECTOR_PATH
        self._paths_by_task[self._detection] = self._ckpt_edit.text()
        self._detection = detection
        self._prediction_modes.button(index).setChecked(True)
        self._preview_canvas.resetTransform()
        default = self._platform_app.context.get(KEY_LAST_DETECTOR_PATH, "") if self._platform_app else ""
        for widget in (self._seg_parameters, self._store_label, self._store_combo, self._protect_annotated_check,
                       self._mask_controls, self._start_btn):
            widget.setVisible(not detection)
        self._det_parameters.setVisible(detection)
        self._detect_btn.setVisible(detection)
        self._log.clear()
        self._clear_preview()
        self._ckpt_edit.setText(self._paths_by_task.get(detection, default if detection else ""))

    def use_detector(self, checkpoint):
        if self._task_id is not None:
            QMessageBox.warning(self, tr("目标检测"), tr("请先等待当前预测完成。"))
            return False
        self._select_prediction(1)
        self._ckpt_edit.setText(Path(checkpoint).as_posix())
        return True

    def _dataset_service(self):
        return getattr(self._platform_app, "datasets", None)

    def _use_dataset(self) -> bool:
        return self._source_combo.currentData() == "dataset"

    def _on_source_changed(self, *_args) -> None:
        use_ds = self._use_dataset()
        self._image_edit.setEnabled(not use_ds)
        self._btn_img.setEnabled(not use_ds)
        self._scope_combo.setEnabled(use_ds and self._dataset_service() is not None)
        item = self._store_combo.model().item(self._store_combo.findData("current"))
        item.setEnabled(use_ds)
        if not use_ds and self._store_combo.currentData() == "current":
            self._store_combo.setCurrentIndex(self._store_combo.findData("none"))
        self._protect_annotated_check.setEnabled(
            use_ds and self._store_combo.currentData() == "current" and self._dataset_service() is not None
        )

    def _checkpoint_changed(self) -> None:
        self._clear_preview()
        if self._detection:
            return
        path = Path(self._ckpt_edit.text().strip())
        self._defaults = (0.5, 0)
        try:
            if path.is_file():
                self._defaults = checkpoint_defaults(path)
        except Exception:
            # Leave full validation and reporting to the prediction worker.
            logging.debug("Cannot inspect checkpoint defaults: %s", path, exc_info=True)
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        with (
            QSignalBlocker(self._threshold_spin),
            QSignalBlocker(self._min_area_spin),
            QSignalBlocker(self._hysteresis_spin),
            QSignalBlocker(self._tta_check),
        ):
            self._threshold_spin.setValue(self._defaults[0])
            self._min_area_spin.setValue(self._defaults[1])
            self._hysteresis_spin.setValue(0.0)
            self._tta_check.setChecked(False)
        self._parameters_changed()

    def _parameters_changed(self) -> None:
        if self._preview_image_rgb is not None:
            self._clear_preview()

    def _prediction_inputs(self) -> dict:
        if self._detection:
            return dict(checkpoint_path=self._ckpt_edit.text().strip(), confidence=self._confidence.value(),
                        iou=self._iou.value(), no_cuda=self._no_cuda_check.isChecked())
        hyst = self._hysteresis_spin.value()
        return {
            "checkpoint_path": self._ckpt_edit.text().strip(),
            "threshold": self._threshold_spin.value(),
            "remove_small_objects": self._min_area_spin.value(),
            "hysteresis_low": hyst if hyst > 0 else None,
            "tta": self._tta_check.isChecked(),
            "no_cuda": self._no_cuda_check.isChecked(),
        }

    def _browse_checkpoint(self) -> None:
        if self._detection:
            path = browse_file(self, tr("选择检测模型"), "last_dir/detect_ckpt", "Faster R-CNN (*.pth)",
                               str(workspace_root() / "runs" / "detection"))
            if path:
                self._ckpt_edit.setText(Path(path).as_posix())
            return
        path = browse_file(self, tr("选择权重文件"), "last_dir/seg_ckpt",
                           "PyTorch (*.pth *.pt);;All (*)", str(workspace_root() / "weights"))
        if path:
            self._ckpt_edit.setText(Path(path).as_posix())

    def _browse_image_dir(self) -> None:
        path = browse_directory(self, tr("选择图像目录"), "last_dir/seg_image")
        if path:
            self._image_edit.setText(path)

    def _browse_output(self) -> None:
        path = browse_directory(self, tr("选择输出目录"), "last_dir/seg_output")
        if path:
            self._output_edit.setText(path)

    def _browse_preview_image(self) -> None:
        path = browse_file(self, tr("选择预览图像"), "last_dir/seg_preview_image",
                           tr("图像 (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp *.gif);;All (*)"))
        if path:
            self._preview_image_edit.setText(path)

    def _set_running(self, running: bool) -> None:
        for widget in (self._ckpt_edit, self._btn_ckpt, self._threshold_spin, self._min_area_spin,
                       self._hysteresis_spin, self._tta_check,
                       self._reset_params_btn, self._no_cuda_check):
            widget.setEnabled(not running)
        self._det_parameters.setEnabled(not running)
        self._detect_btn.setEnabled(not running)
        for button in self._prediction_modes.buttons():
            button.setEnabled(not running)
        self._start_btn.setEnabled(not running)
        self._preview_btn.setEnabled(not running)
        self._stop_btn.setEnabled(running)
        for widget in (self._source_combo, self._store_combo):
            widget.setEnabled(self._dataset_service() is not None and self._task_kind not in ("batch", "store"))
        self._scope_combo.setEnabled(
            self._use_dataset() and self._dataset_service() is not None and self._task_kind not in ("batch", "store")
        )
        self._protect_annotated_check.setEnabled(
            self._use_dataset()
            and self._store_combo.currentData() == "current"
            and self._dataset_service() is not None
            and self._task_kind not in ("batch", "store")
        )
        self._preview_image_edit.setEnabled(self._task_kind != "preview")
        self._preview_browse_btn.setEnabled(self._task_kind != "preview")

    def _start_task(self, kind: str, tool_id: str, inputs: dict) -> None:
        if kind in ("preview", "batch"):
            inputs = {**self._prediction_inputs(), **inputs}
            if self._detection:
                tool_id = "detection.predict"
                self._append_log(tr("{} · 置信度 {} · IoU {}", Path(inputs["checkpoint_path"]).name,
                                    inputs["confidence"], inputs["iou"]))
            else:
                self._append_log(tr("{} · 阈值 {} · 最小连通域面积 {} px²",
                                    Path(inputs["checkpoint_path"]).name,
                                    inputs["threshold"], inputs["remove_small_objects"]))
        self._task_kind = kind
        self._task_logs_shown = 0
        self._stop_requested = False
        self._task_id = self._platform_app.tasks.run_tool(tool_id, inputs)
        self._set_running(True)

    def _stop_task(self) -> None:
        if self._task_id is None or self._stop_requested:
            return
        self._stop_requested = True
        self._stop_btn.setEnabled(False)
        self._append_log(tr("正在停止…"))
        if self._task_kind == "preview":
            set_text(self._preview_placeholder, "正在停止…")
        self._platform_app.tasks.cancel(self._task_id)

    def _run_preview(self) -> None:
        if self._task_id is not None:
            return
        checkpoint_path = self._ckpt_edit.text().strip()
        image_path = self._preview_image_edit.text().strip()
        if not checkpoint_path or not Path(checkpoint_path).is_file():
            QMessageBox.warning(self, tr("预览"), tr("请先选择有效的权重文件。"))
            return
        if not image_path or not Path(image_path).is_file():
            QMessageBox.warning(self, tr("预览"), tr("请选择一张要预览的图像。"))
            return
        self._clear_preview()
        set_text(self._preview_placeholder, "正在预测…")
        self._start_task("preview", "segmentation.preview", {"image_path": image_path})

    def _preview_source_changed(self) -> None:
        self._preview_image_list = []
        self._preview_index = -1
        self._clear_preview()

    def _clear_preview(self) -> None:
        self._preview_image_rgb = self._preview_mask = None
        self._preview_classes = []
        self._preview_legend.hide()
        self._save_mask_btn.setEnabled(False)
        self._preview_canvas.clear()
        self._preview_info_label.hide()
        set_text(self._preview_placeholder, "")
        self._preview_stack.setCurrentWidget(self._preview_placeholder)

    def _save_preview_mask(self) -> None:
        if self._preview_mask is None:
            return
        source = Path(self._preview_image_edit.text().strip())
        output = self._output_edit.text().strip()
        folder = Path(output) if output and Path(output).is_dir() else source.parent
        dialog = QFileDialog(self, tr("保存掩码"), str(folder), "PNG (*.png)")
        dialog.setAcceptMode(QFileDialog.AcceptMode.AcceptSave)
        dialog.setDefaultSuffix("png")
        dialog.selectFile(f"{source.stem}_mask.png")
        accepted = dialog.exec()
        dialog.deleteLater()
        if not accepted:
            return
        dest = Path(dialog.selectedFiles()[0])
        try:
            if dest.suffix.lower() != ".png" or dest.resolve() == source.resolve():
                QMessageBox.warning(self, tr("保存掩码"), tr("请选择与原图不同的 PNG 文件。"))
                return
            write_label_mask(dest, self._preview_mask, self._preview_classes or None)
        except OSError as exc:
            QMessageBox.critical(self, tr("PNG 保存失败"), str(exc))
            return
        self._append_log(tr("已保存: {}", dest.as_posix()))

    def _on_preview_ok(self, image_rgb: np.ndarray, mask: np.ndarray,
                       classes: list[LabelClass] | None = None) -> None:
        self._preview_image_rgb = image_rgb
        self._preview_mask = mask
        self._preview_classes = classes or []
        entries = [f'<font color="{color_key(c.color)}">■</font> {c.id} {escape(c.name)}'
                   for c in self._preview_classes]
        self._preview_legend.setText(" &nbsp; ".join(entries[:8]) + (" …" if len(entries) > 8 else ""))
        self._preview_legend.setToolTip("<br>".join(entries))
        self._preview_legend.setVisible(bool(entries))
        path = self._preview_image_edit.text().strip()
        if self._platform_app is not None:
            from ..statistics.sources import publish_mask
            publish_mask(self._platform_app.statistics, "图像分割", path, mask, self._preview_classes)
        p = Path(path)
        self._update_navigation(p)
        self._refresh_preview_display()
        self._refresh_preview_info()
        self._save_mask_btn.setEnabled(True)
        count = int(np.count_nonzero(mask))
        self._append_log(tr("预览完成 · {} · 前景 {} 像素（{}%）", p.name, count, f"{100 * count / mask.size:.3f}"))

    def _on_detection_ok(self, result):
        artifacts = {item.id: item.data for item in result.artifacts}
        self._preview_image_rgb = artifacts["preview_rgb"]
        self._preview_canvas.set_pixmap(QPixmap.fromImage(numpy_rgb_to_qimage(self._preview_image_rgb)))
        self._preview_stack.setCurrentWidget(self._preview_canvas)
        p = Path(self._preview_image_edit.text())
        self._update_navigation(p)
        self._refresh_preview_info()
        self._preview_stack.parentWidget().layout().activate()
        self._preview_canvas.fitInView(self._preview_canvas.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
        names = {c["id"]: c["name"] for c in result.metrics["label_classes"]}
        self._append_log(tr("{} · 检测到 {} 个目标", p.name, len(artifacts["boxes"])))
        for r in artifacts["boxes"]:
            self._append_log(f"{names[r.class_id]} · {r.score:.1%} · {r.box}")

    def _update_navigation(self, p):
        try:
            self._preview_image_list = list_input_images(p.parent) if p.is_file() else []
            self._preview_index = self._preview_image_list.index(p)
        except (ValueError, OSError):
            # A manually opened mask is not a source image in the navigation list.
            self._preview_image_list = []
            self._preview_index = -1

    def _refresh_preview_info(self) -> None:
        if not self._preview_image_list or self._preview_index < 0:
            self._preview_info_label.hide()
            return
        name = self._preview_image_list[self._preview_index].name
        total = len(self._preview_image_list)
        idx = self._preview_index + 1
        if total > 1:
            set_text(self._preview_info_label, "{}  ·  文件夹内第 {} 张，共 {} 张", name, idx, total)
        else:
            set_text(self._preview_info_label, "{}", name)
        self._preview_info_label.show()

    def _refresh_preview_display(self) -> None:
        if self._preview_image_rgb is None or self._preview_mask is None:
            return
        if self._preview_show_mask:
            display = get_facade().overlay_mask(
                self._preview_image_rgb, self._preview_mask, alpha=self._preview_mask_alpha,
                classes=self._preview_classes,
            )
        else:
            display = self._preview_image_rgb.copy()
        qimg = numpy_rgb_to_qimage(display)
        pix = QPixmap.fromImage(qimg)
        self._preview_canvas.set_pixmap(pix)
        self._preview_stack.setCurrentWidget(self._preview_canvas)

    def _on_preview_alpha_changed(self, value: int) -> None:
        self._preview_mask_alpha = value / 100.0
        self._preview_alpha_label.setText(f"{value}%")
        self._refresh_preview_display()

    def _on_preview_show_mask_toggled(self, checked: bool) -> None:
        self._preview_show_mask = checked
        self._refresh_preview_display()

    def _on_preview_error(self, msg: str) -> None:
        self._append_log(tr("预览失败: {}", msg))
        set_text(self._preview_placeholder, "预览失败: {}", msg)
        self._preview_stack.setCurrentWidget(self._preview_placeholder)
        QMessageBox.warning(self, tr("预览失败"), msg)

    def _preview_go(self, delta: int) -> None:
        if not self._preview_image_list or self._task_id is not None:
            return
        idx = self._preview_index + delta
        if idx < 0 or idx >= len(self._preview_image_list):
            return
        path = self._preview_image_list[idx]
        self._preview_image_edit.setText(path.as_posix())
        self._run_preview()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() in (Qt.Key.Key_Left, Qt.Key.Key_Right):
            delta = -1 if event.key() == Qt.Key.Key_Left else 1
            self._preview_go(delta)
            event.accept()
            return
        super().keyPressEvent(event)

    def _start_prediction(self) -> None:
        if self._task_id is not None:
            return
        title = tr("目标检测") if self._detection else tr("分割")
        checkpoint_path = self._ckpt_edit.text().strip()
        if not checkpoint_path:
            QMessageBox.warning(self, title, tr("请选择权重文件。"))
            return
        if not Path(checkpoint_path).is_file():
            QMessageBox.warning(self, title, tr("权重文件不存在: {}", checkpoint_path))
            return
        output_dir = self._output_edit.text().strip()
        store_mode = "none" if self._detection else self._store_combo.currentData()
        source_ds = None
        image_files = None
        if self._use_dataset():
            try:
                source_ds = self._dataset_service().current()
            except Exception as e:
                QMessageBox.warning(self, title, tr("数据集加载失败: {}", e))
                return
            if source_ds is None:
                QMessageBox.warning(self, title, tr("请选择数据集或图像目录。"))
                return
            # 样本可能分布在 images/ 与 train|val|test/images/ 下，按样本列表与范围逐个预测
            image_dir = str(source_ds.path)
            scope = self._scope_combo.currentData()
            selected_samples = [
                s for s in source_ds.samples
                if scope == "all"
                or (scope == "non_annotated" and s.status != "annotated")
                or (scope == "unlabeled" and not s.has_annotation)
            ]
            image_files = [str(p) for p in (source_ds.abs(s.image) for s in selected_samples) if p.is_file()]
            if not image_files:
                QMessageBox.warning(self, title, tr("数据集「{}」中没有可预测的原图。", source_ds.name))
                return
            # Keep temporary *_mask.png predictions out of the dataset's own masks/ folders.
            if not output_dir or (store_mode == "current" and
                                  (Path(output_dir) / "masks").resolve() in source_ds.data_dirs()):
                output_dir = str(
                    self._dataset_service().root / ".cache" / "predictions" / source_ds.id
                    / time.strftime("%Y%m%d-%H%M%S")
                )
        else:
            image_dir = self._image_edit.text().strip()
            if not image_dir:
                QMessageBox.warning(self, title, tr("请选择图像目录。"))
                return
            if not Path(image_dir).is_dir():
                QMessageBox.warning(self, title, tr("图像目录不存在: {}", image_dir))
                return
            if not output_dir:
                QMessageBox.warning(self, title, tr("请选择输出目录。"))
                return

        self._pending_store = None
        if store_mode == "current":
            from plant_phenotype.datasets.store import DatasetError

            try:
                if source_ds.meta.task_type != "semantic":
                    raise DatasetError(tr("实例数据集不能写入语义掩码。"))
            except DatasetError as e:
                QMessageBox.warning(self, tr("分割"), tr("不能写回数据集「{}」:\n{}\n\n可改为「另存为新数据集」。", source_ds.name, e))
                return
            self._pending_store = {"target": "current", "dataset_id": source_ds.id}
        elif store_mode == "new":
            base = source_ds.name if source_ds is not None else Path(image_dir).name
            name, ok = QInputDialog.getText(
                self, tr("另存为新数据集"), tr("新数据集名称:"),
                text=tr("{} 预测 {}", base, time.strftime("%m%d-%H%M")),
            )
            if not ok or not name.strip():
                return
            prov = {"source_dataset_id": source_ds.id, "source_name": source_ds.name} if source_ds else {}
            self._pending_store = {"target": "new", "name": name.strip(), "provenance": prov}
            if source_ds is not None and source_ds.has_splits:
                self._pending_store["splits"] = {str(source_ds.abs(s.image)): s.split for s in source_ds.samples}
        if self._pending_store is not None:
            self._pending_store.update({
                "image_dir": image_dir,
                "image_files": image_files,
                "mask_dir": str(Path(output_dir) / "masks"),
                "prob_dir": str(Path(output_dir) / "probs"),
                "protect_annotated": bool(
                    store_mode == "current" and self._protect_annotated_check.isChecked()
                ),
                "info": (f"checkpoint={checkpoint_path}, threshold={self._threshold_spin.value()}, "
                         f"remove_small_objects={self._min_area_spin.value()}"),
            })
        Path(output_dir).mkdir(parents=True, exist_ok=True)

        self._log.clear()
        self._start_task(
            "batch", "segmentation.batch_predict",
            {
                "image_dir": image_dir,
                **({"image_files": image_files} if image_files is not None else {}),
                "output_dir": output_dir,
                **({"save_prob": True} if self._pending_store is not None else {}),
            },
        )

    def wait_workers(self) -> None:
        """关闭前等待所有后台线程结束，避免 QThread destroyed while still running。"""
        if self._task_id is not None:
            self._platform_app.tasks.wait_task(self._task_id)

    def _append_log(self, line: str) -> None:
        self._log.appendPlainText(line)

    def _on_finished_ok(self, success_count: int, failed_list: list) -> None:
        msg = tr("完成：成功 {} 张", success_count)
        if failed_list:
            msg += tr("，失败 {} 张", len(failed_list))
        self._log.appendPlainText(msg)
        if failed_list:
            QMessageBox.warning(self, tr("分割"), msg + tr("\n失败: ") + ", ".join(failed_list[:10]) + (" …" if len(failed_list) > 10 else ""))
        pending, self._pending_store = self._pending_store, None
        if pending is not None and success_count > 0:
            self._start_store(pending, set(failed_list))

    def _start_store(self, pending: dict, failed: set) -> None:
        image_dir = Path(pending.pop("image_dir"))
        image_files = pending.pop("image_files", None)
        if image_files is not None:
            pending["images"] = [f for f in image_files if Path(f).name not in failed]
        else:
            pending["images"] = [str(f) for f in list_input_images(image_dir) if f.name not in failed]
        pending["datasets_root"] = str(self._dataset_service().root)
        self._log.appendPlainText(tr("正在把分割结果写入数据集…"))
        self._start_task("store", "datasets.import_predictions", pending)

    def _on_store_finished(self, result) -> None:
        dataset_id = (result.metrics or {}).get("dataset_id")
        self._dataset_service().notify_changed(dataset_id)
        report = (result.metrics or {}).get("report") or {}
        failed = report.get("failed") or []
        text = tr("已保存 {} 张预测", report["written"])
        if failed:
            text += tr("\n\n失败:\n") + "\n".join(f"{f.get('file')}: {f.get('error')}" for f in failed[:10])
            QMessageBox.warning(self, tr("分割结果入库"), text)
        self._log.appendPlainText(text)

    def _on_finished_error(self, msg: str) -> None:
        self._log.appendPlainText(tr("错误: {}", msg))
        QMessageBox.critical(self, tr("目标检测") if self._detection else tr("分割失败"), msg)

    def _on_task_state_changed(self, state) -> None:
        if state.tool_id == "training.detect" and state.status == "success":
            checkpoint = Path(state.result.metrics["checkpoint"]).as_posix()
            self._paths_by_task[True] = checkpoint
            if self._detection and self._task_id is None:
                self._ckpt_edit.setText(checkpoint)
        if self._task_id is None and state.tool_id in (
            "training.local_train", "training.ssh_train", "training.auto_train", "training.auto_attach"
        ) and state.status == "success" and not (state.result and state.result.metrics.get("detached")):
            checkpoint = self._platform_app.context.get_last_checkpoint_path()
            if checkpoint:
                self._paths_by_task[False] = Path(checkpoint).as_posix()
                if not self._detection:
                    self._ckpt_edit.setText(Path(checkpoint).as_posix())
        if state.id != self._task_id:
            return
        for line in state.logs[self._task_logs_shown:]:
            self._append_log(tr(line))
        self._task_logs_shown = len(state.logs)
        if state.status not in ("success", "failed", "cancelled"):
            return
        kind = self._task_kind
        self._task_id = None
        self._task_kind = None
        self._set_running(False)
        # Stop may arrive after inference finished but before Qt delivers its result.
        if state.status == "cancelled" or (self._stop_requested and state.status == "success" and kind != "store"):
            self._pending_store = None
            self._append_log(tr("已停止"))
            if kind == "preview":
                self._preview_image_rgb = self._preview_mask = None
                set_text(self._preview_placeholder, "已停止")
                self._preview_stack.setCurrentWidget(self._preview_placeholder)
            elif kind == "store":
                self._dataset_service().notify_changed()
            return
        if state.status != "success":
            message = state.error or state.message
            self._pending_store = None
            if kind == "preview":
                self._on_preview_error(message)
            else:
                self._on_finished_error(message)
            return
        if kind == "store":
            self._on_store_finished(state.result)
        elif self._detection and kind == "preview":
            self._on_detection_ok(state.result)
        elif self._detection and kind == "batch":
            metrics = state.result.metrics
            self._append_log(tr("已检测 {} 张 · {} 个目标 · 保存到 {}", metrics["success"], metrics["boxes"],
                                metrics["output_dir"]))
            if metrics["failed"]:
                self._append_log(tr("失败") + " · " + ", ".join(metrics["failed"][:10]))
        elif kind == "preview":
            artifacts = {item.id: item.data for item in state.result.artifacts}
            classes = [LabelClass.from_dict(c) for c in state.result.metrics.get("label_classes", [])]
            self._on_preview_ok(artifacts["preview_rgb"], artifacts["preview_mask"], classes)
        else:
            metrics = state.result.metrics
            self._on_finished_ok(metrics["success"], metrics["failed"])
