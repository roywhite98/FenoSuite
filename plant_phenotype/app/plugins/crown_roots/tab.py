"""Crown root tracing with automatic or manual stem base selection."""

from pathlib import Path

from PyQt6.QtCore import QSignalBlocker, QTimer
from PyQt6.QtWidgets import QCheckBox, QFormLayout, QGroupBox, QHBoxLayout, QMessageBox, QSizePolicy, QSpinBox

from plant_phenotype.app.data_context import KEY_CROWN_DOCUMENT
from plant_phenotype.gui.i18n import set_text, tr
from plant_phenotype.gui.utils import paired_file as _paired_file

from ..root_phenotype_beta.tab import RootVectorTab, _NoWheelDoubleSpinBox


class _NoWheelSpinBox(QSpinBox):
    def wheelEvent(self, event):
        event.ignore()


def _paired_original(mask_path):
    """Only infer an unambiguous, size-matched sibling of a local *_mask file."""
    mask = Path(mask_path)
    if not mask.stem.lower().endswith("_mask"):
        return None
    return _paired_file(mask, mask.stem[:-5])


class CrownRootsTab(RootVectorTab):
    workspace_title = "冠根识别"
    crown_workspace = True
    document_key = KEY_CROWN_DOCUMENT
    default_filename = "crown_roots"
    image_tooltip = "原图用于显示和自动定位茎基，尺寸须与掩码一致"
    modes = (
        ("选择根", "select"),
        ("圈选茎基", "crown"),
        ("绘制冠根", "draw"),
        ("编辑节点", "nodes"),
        ("直线测距", "measure"),
    )

    def __init__(self, parent=None, platform_app=None):
        self._draw_points = []
        self._draw_guided = False
        self._draw_preview = None
        self._document_history = (False, False)
        super().__init__(parent, platform_app)
        self.canvas.rootDraftChanged.connect(self._draft_changed)
        self.canvas.rootDrawFinished.connect(self._finish_drawing)
        self.controller.rootPreviewReady.connect(self._preview_ready)
        self.controller.rootDrawn.connect(self._root_drawn)
        self.controller.statusChanged.connect(self._drawing_status)

    def _history_changed(self, can_undo, can_redo):
        self._document_history = can_undo, can_redo
        if self.controller.drawing == "commit":
            super()._history_changed(False, False)
        else:
            super()._history_changed(can_undo or bool(self._draw_points), can_redo and not self._draw_points)

    def _busy_changed(self, busy):
        super()._busy_changed(busy)
        # Keep the canvas interactive while tracing. Only the final submission
        # must finish before a click can begin the next root.
        committing = self.controller.drawing == "commit"
        self.canvas.setEnabled(not committing)
        self.mode.setEnabled(not committing)
        self._history_changed(*self._document_history)

    def _mode_changed(self, _index=None):
        super()._mode_changed(_index)
        drawing = self.mode.currentData() == "draw"
        self.status.setVisible(drawing)
        if drawing:
            self._drawing_hint()
            self.canvas.setFocus()

    def _drawing_status(self, message):
        if self.mode.currentData() == "draw":
            set_text(self.status, message)

    def _drawing_hint(self):
        if not self._mask_path or not self._source_valid:
            self._drawing_status("请先加载有效的根系掩码。")
        elif not self._draw_points:
            self._drawing_status("从基部往根尖单击绘制，或按住 Shift 在根上点两处，自动追踪整条根。")
        elif self._draw_guided:
            self._drawing_status("按住 Shift 沿根的生长方向再点一处。Backspace 回退，Esc 取消。")
        else:
            self._drawing_status("单击添加节点，双击或 Enter 完成。Backspace 回退，Esc 取消。")

    def _draft_changed(self, points, guided):
        if self.controller.drawing:
            self.controller.cancel()
        self._draw_points, self._draw_guided = points, guided
        self._draw_preview = None
        self._history_changed(*self._document_history)
        if points and (not self._mask_path or not self._source_valid or self.controller.busy):
            self.canvas.clear_root_draft()
            return
        if guided and len(points) >= 2:
            self._run_drawing(points, preview=True)
        else:
            self._drawing_hint()

    def _preview_ready(self, path, fingerprint):
        self._draw_preview = path, fingerprint
        self.canvas.set_root_preview(path)
        self._drawing_status("黄色为整根预览。Shift + 单击补点，Enter 确认，Backspace 回退，Esc 取消。")

    def _finish_drawing(self):
        if len(self._draw_points) < 2 or self.controller.busy:
            return
        if self._draw_guided and not self._draw_preview:
            # Never commit the polyline between hints as a fallback.
            self._run_drawing(self._draw_points, preview=True)
            return
        if self.dicot_workspace and self.controller.document is not None:
            answer = QMessageBox.question(
                self, tr("绘制主根"), tr("替换当前主根并重新分析侧根？可撤销此次修改。"),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        points, fingerprint = self._draw_preview or (self._draw_points, None)
        self._run_drawing(points, preview_fingerprint=fingerprint,
                          guide_points=self._draw_points if self._draw_guided else ())

    def _run_drawing(self, points, **options):
        doc = self.controller.document
        settings = dict(
            self._preprocess_settings(),
            mm_per_pixel=doc.source.mm_per_pixel if doc else self._current_mm_per_pixel(),
            spur_length_px=self.min_lateral_length.value(),
        )
        if self.dicot_workspace:
            settings["connect_gap_px"] = self.gap_limit.value()
        elif doc and not self._settings_match(doc):
            self._drawing_status("请恢复原来的去噪设置后再添加冠根。")
            return
        self.controller.draw_root(
            self._mask_path, points, dicot=self.dicot_workspace, config=settings,
            original_image_path=self._original_path, **options,
        )

    def _root_drawn(self, root_id):
        self.result_tabs.setCurrentIndex(0)
        self._select_root(root_id)
        if self.dicot_workspace:
            self.mode.setCurrentIndex(self.mode.findData("select"))
        else:
            self.canvas.setFocus()

    def _build_analysis_controls(self, side):
        defaults = self.facade.default_params()
        self._preprocess_group = QGroupBox("形态学处理")
        pre = QFormLayout(self._preprocess_group)
        pre.setContentsMargins(8, 10, 8, 8)
        pre.setSpacing(6)
        switches = QHBoxLayout()
        self._denoise = QCheckBox("去噪点")
        self._denoise.setChecked(True)
        self._denoise.setToolTip("先闭运算，再按面积去除小连通域。只处理分析用的掩码，不修改原文件。")
        self._morph_open = QCheckBox("开运算")
        self._morph_open.setChecked(defaults["morph_open"])
        self._morph_open.setToolTip("闭运算后再做开运算，可能去除细根。")
        switches.addWidget(self._denoise)
        switches.addWidget(self._morph_open)
        pre.addRow(switches)
        self._morph_kernel = _NoWheelSpinBox()
        self._morph_kernel.setRange(1, 15)
        self._morph_kernel.setValue(defaults["morph_kernel_size"])
        pre.addRow("形态学核大小:", self._morph_kernel)
        self._min_component_area = _NoWheelSpinBox()
        self._min_component_area.setRange(0, 10000)
        self._min_component_area.setValue(defaults["min_component_area"])
        self._min_component_area.setSuffix(" px²")
        self._min_component_area.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        pre.addRow("最小连通域面积:", self._min_component_area)
        side.addWidget(self._preprocess_group)
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(200)
        self._preview_timer.timeout.connect(self._refresh_mask_preview)
        self._denoise.toggled.connect(self._preprocess_changed)
        self._morph_open.toggled.connect(self._preprocess_changed)
        self._morph_kernel.valueChanged.connect(self._preprocess_changed)
        self._min_component_area.valueChanged.connect(self._preprocess_changed)

        self._build_trace_controls(side)

    def _build_trace_controls(self, side):
        crown = QGroupBox("冠根追踪")
        actions = QHBoxLayout(crown)
        actions.setContentsMargins(8, 10, 8, 8)
        actions.setSpacing(6)
        self.crown_btn = self._button(
            "自动追踪",
            self._trace_crowns,
            actions,
            "用原图定位单株茎基，沿掩码描出冠根。可自动匹配同目录的原图。",
        )
        self.crown_btn.setProperty("mdRole", "filled")
        # Allow the filled button to share the same half-row width as the file buttons.
        self.crown_btn.setStyleSheet("min-width: 0px;")
        self.crown_base_btn = self._button(
            "圈选茎基",
            self._pick_crown_base,
            actions,
            "从茎基中心向外拖动画圆，松开后追踪。只有掩码时也能使用。",
        )
        side.addWidget(crown)

        analysis = QGroupBox("主侧根分析")
        form = QFormLayout(analysis)
        form.setContentsMargins(8, 10, 8, 8)
        form.setSpacing(6)
        self.min_lateral_length = _NoWheelDoubleSpinBox()
        self.min_lateral_length.setRange(0, 10000)
        self.min_lateral_length.setValue(5)
        self.min_lateral_length.setSuffix(" px")
        # The five-digit maximum must not widen the entire scroll area.
        self.min_lateral_length.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.min_lateral_length.setToolTip("自动分析时忽略短于此长度的侧根。")
        form.addRow("最短侧根长度:", self.min_lateral_length)
        self.lateral_btn = self._button(
            "分析主侧根",
            self._analyze_laterals,
            None,
            "沿现有一级冠根追踪二级侧根。重新分析会更新自动识别的侧根。",
        )
        self.lateral_btn.setProperty("mdRole", "tonal")
        form.addRow(self.lateral_btn)
        side.addWidget(analysis)

    def _preprocess_settings(self):
        enabled = self._denoise.isChecked()
        return {
            "morph_kernel_size": self._morph_kernel.value() if enabled else 0,
            "min_component_area": self._min_component_area.value() if enabled else 0,
            "morph_open": enabled and self._morph_open.isChecked(),
        }

    @staticmethod
    def _document_settings(document):
        config = document.config
        return {
            "morph_kernel_size": config.morph_kernel_size or int(config.min_component_area > 0),
            "min_component_area": config.min_component_area,
            "morph_open": config.morph_open,
        }

    def _settings_match(self, document):
        return self._document_settings(document) == self._preprocess_settings()

    def _preprocess_changed(self):
        self._update_analysis_controls(self.controller.busy)
        if self._mask_path:
            self._preview_timer.start()

    def _show_mask_preview(self, path):
        self._preview_timer.stop()
        if not self._denoise.isChecked():
            return super()._show_mask_preview(path)
        try:
            mask = self.facade.crown_mask_preview(path, self._preprocess_settings())
        except (OSError, ValueError) as exc:
            self._show_error(str(exc))
            return
        self.canvas.set_background_array(mask)

    def _refresh_mask_preview(self):
        if not self._mask_path or getattr(self, "_view_path", None) != self._mask_path:
            return
        center = self.canvas.mapToScene(self.canvas.viewport().rect().center())
        transform = self.canvas.transform()
        self._show_mask_preview(self._mask_path)
        self.canvas.setTransform(transform)
        self.canvas.centerOn(center)

    def _analyze_laterals(self):
        self.mode.setCurrentIndex(self.mode.findData("select"))
        self.result_tabs.setCurrentIndex(0)
        self.controller.analyze_crown_laterals(self.min_lateral_length.value())

    def _restore_preprocess(self, document):
        settings = self._document_settings(document)
        if settings == self._preprocess_settings():
            return
        kernel = settings["morph_kernel_size"]
        with QSignalBlocker(self._denoise), QSignalBlocker(self._morph_kernel), \
                QSignalBlocker(self._min_component_area), QSignalBlocker(self._morph_open):
            self._denoise.setChecked(bool(kernel))
            if kernel:
                self._morph_kernel.setValue(kernel)
                self._min_component_area.setValue(settings["min_component_area"])
                self._morph_open.setChecked(settings["morph_open"])
        self._preview_timer.start()

    def _document_changed(self, document):
        if document and document.is_crown_trace:
            previous = self.canvas.document
            # Preserve pending changes during node edits, restore settings on undo/redo.
            if not previous or self._document_settings(previous) != self._document_settings(document):
                self._restore_preprocess(document)
            with QSignalBlocker(self.min_lateral_length):
                self.min_lateral_length.setValue(document.config.spur_length_px)
        super()._document_changed(document)

    def load_document(self, path):
        super().load_document(path)
        self._restore_preprocess(self.controller.document)
        self._update_analysis_controls(self.controller.busy)
        self._preview_timer.stop()
        if self._source_valid and self._mask_path and not self._original_path:
            self._show_mask_preview(self._mask_path)

    def _connect_analysis(self, top):
        self.canvas.crownBaseDrawn.connect(self._trace_manual_crown)

    def _update_analysis_controls(self, busy):
        self._preprocess_group.setEnabled(not busy)
        for control in (self._morph_kernel, self._min_component_area, self._morph_open):
            control.setEnabled(self._denoise.isChecked())
        self.crown_btn.setEnabled(not busy and bool(self._mask_path))
        self.crown_base_btn.setEnabled(not busy and bool(self._mask_path))
        doc = self.controller.document
        self.min_lateral_length.setEnabled(not busy)
        self.lateral_btn.setEnabled(
            bool(
                not busy
                and self._mask_path
                and self._source_valid
                and doc
                and doc.is_crown_trace
                and self._settings_match(doc)
                and any(r.base_mark_id for r in doc.roots)
            )
        )

    def _pick_crown_base(self):
        self.mode.setCurrentIndex(self.mode.findData("crown"))
        self.canvas.setFocus()

    def _trace_manual_crown(self, x, y, radius):
        self._trace_crowns(base=(x, y, radius))

    def _trace_crowns(self, *, base=None):
        if not self._mask_path or self.controller.busy:
            return
        if not self._original_path and self._current_sample is None and base is None:
            self._original_path = _paired_original(self._mask_path)
            if self._original_path:
                self.canvas.set_background(self._original_path)
                self._sync_display_mode("image")
        if base is None and not self._original_path:
            self._pick_crown_base()
            return
        if self._original_path and self._dataset_panel:
            self._dataset_panel.set_display_mode("image")
        self.controller.trace_crowns(
            self._mask_path,
            self._original_path,
            base=base,
            mm_per_pixel=self._current_mm_per_pixel(),
            preprocess=self._preprocess_settings(),
        )
