"""One-click primary tracing and on-mask correction."""

from copy import deepcopy
from pathlib import Path
from uuid import uuid4

from PyQt6.QtCore import QSignalBlocker
from PyQt6.QtWidgets import QFormLayout, QGroupBox, QHBoxLayout, QSizePolicy, QTableWidgetItem

from plant_phenotype.gui.i18n import tr
from ...data_context import KEY_DICOT_DOCUMENT
from ..crown_roots.tab import CrownRootsTab, _paired_file, _paired_original
from ..root_phenotype_beta.tab import _NoWheelDoubleSpinBox, _display


class DicotRootsTab(CrownRootsTab):
    workspace_title = "双子叶根系"
    dicot_workspace = True
    document_key = KEY_DICOT_DOCUMENT
    default_filename = "dicot_roots"
    image_tooltip = "原图可选，用于辅助定位根颈"
    modes = (
        ("选择根", "select"),
        ("校正主根", "via"),
        ("指定根颈", "collar"),
        ("指定根尖", "tip"),
        ("绘制主根", "draw"),
        ("编辑节点", "nodes"),
        ("直线测距", "measure"),
    )

    def load_mask(self, path):
        if self._current_sample is not None:
            return super().load_mask(path)
        source = Path(path)
        if source.stem.lower().endswith("_mask"):
            return super().load_mask(path, original_path=_paired_original(path))
        mask = _paired_file(source, source.stem + "_mask")
        if mask:
            return super().load_mask(mask, original_path=str(source))
        return super().load_mask(path)

    def _load_original(self, path):
        source = Path(path)
        if source.stem.lower().endswith("_mask") and _paired_original(path):
            self._leave_dataset_mode()
            self.load_mask(path)
            return
        mask = _paired_file(source, source.stem + "_mask")
        if mask and (not self._mask_path or Path(self._mask_path) != Path(mask)):
            self._leave_dataset_mode()
            super().load_mask(mask, original_path=str(source))
            return
        super()._load_original(path)

    def _build_trace_controls(self, side):
        with QSignalBlocker(self._denoise):
            self._denoise.setChecked(False)
        group = QGroupBox("主根追踪")
        form = QFormLayout(group)
        form.setContentsMargins(8, 10, 8, 8)
        form.setSpacing(6)
        self.run_btn = self._button("一键分析", self._run, None)
        self.run_btn.setProperty("mdRole", "filled")
        form.addRow(self.run_btn)
        row = QHBoxLayout()
        self.collar_btn = self._button("指定根颈", lambda: self._pick("collar"), row)
        self.tip_btn = self._button("指定根尖", lambda: self._pick("tip"), row)
        form.addRow(row)
        self.via_btn = self._button("校正主根", lambda: self._pick("via"), None)
        form.addRow(self.via_btn)
        self.pop_btn = self._button("移除途经点", self._pop, None)
        form.addRow(self.pop_btn)
        self.reset_btn = self._button("清除约束", lambda: self._run(constraints={}), None)
        form.addRow(self.reset_btn)
        self.alt_btn = self._button("切换备选路径", self._alternate, None)
        form.addRow(self.alt_btn)
        self.gap_limit = _NoWheelDoubleSpinBox()
        self.gap_limit.setRange(0, 1000)
        self.gap_limit.setSuffix(" px")
        self.gap_limit.setValue(8)
        self.gap_limit.valueChanged.connect(self._preprocess_changed)
        form.addRow("断根连接上限:", self.gap_limit)
        self.min_lateral_length = _NoWheelDoubleSpinBox()
        self.min_lateral_length.setRange(0, 10000)
        self.min_lateral_length.setValue(5)
        self.min_lateral_length.setSuffix(" px")
        for field in (self.gap_limit, self.min_lateral_length):
            field.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        form.addRow("最短侧根长度:", self.min_lateral_length)
        self.lateral_btn = self._button("重算侧根", lambda: self._run(lateral_only=True), None)
        form.addRow(self.lateral_btn)
        side.addWidget(group)

    def _connect_analysis(self, top):
        self.canvas.baseClicked.connect(self._clicked)

    def _order_label(self, order):
        if order is None:
            return tr("未归属")
        return tr("1级侧根") if order == 1 else super()._order_label(order)

    def _constraints(self):
        doc = self.controller.document
        return deepcopy(doc.dicot.get("constraints", {})) if doc else {}

    def _update_analysis_controls(self, busy):
        doc = self.controller.document
        ready = not busy and bool(self._mask_path) and self._source_valid
        self._preprocess_group.setEnabled(not busy)
        for w in (self._morph_kernel, self._min_component_area, self._morph_open):
            w.setEnabled(self._denoise.isChecked())
        for w in (self.run_btn, self.tip_btn, self.collar_btn, self.via_btn):
            w.setEnabled(ready)
        for w in (self.gap_limit, self.min_lateral_length):
            w.setEnabled(not busy)
        self.lateral_btn.setEnabled(
            bool(
                ready
                and doc
                and self._settings_match(doc)
                and doc.config.connect_gap_px == self.gap_limit.value()
            )
        )
        constraints = self._constraints()
        self.pop_btn.setVisible(bool(constraints.get("via")))
        self.reset_btn.setVisible(bool(constraints))
        self.pop_btn.setEnabled(ready and bool(constraints.get("via")))
        self.reset_btn.setEnabled(ready and bool(constraints))
        self.alt_btn.setVisible(bool(doc and doc.dicot.get("alternative")))
        self.alt_btn.setEnabled(ready)

    def _pick(self, mode):
        self.mode.setCurrentIndex(self.mode.findData(mode))

    def _clicked(self, x, y):
        mode = self.mode.currentData()
        points = self._constraints()
        if mode == "via":
            points.setdefault("via", []).append([x, y])
        else:
            points["base" if mode == "collar" else "tip"] = [x, y]
            self.mode.setCurrentIndex(0)
        self._run(constraints=points)

    def _pop(self):
        points = self._constraints()
        points["via"].pop()
        self._run(constraints=points)

    def _alternate(self):
        points = self._constraints()
        points["tip"] = self.controller.document.dicot["alternative"][-1]
        self._run(constraints=points)

    def _run(self, checked=False, *, constraints=None, lateral_only=False, edited=None):
        if not self._mask_path or self.controller.busy or not self._source_valid:
            return
        previous = edited or self.controller.document
        settings = dict(
            self._preprocess_settings(),
            mm_per_pixel=self._current_mm_per_pixel(),
            connect_gap_px=self.gap_limit.value(),
            spur_length_px=self.min_lateral_length.value(),
        )
        self.controller._start(
            "root.vector.dicot",
            dict(
                mask_path=self._mask_path,
                original_image_path=self._original_path,
                config=settings,
                previous=previous.clone() if previous else None,
                lateral_only=lateral_only,
                constraints=self._constraints() if constraints is None else constraints,
            ),
            previous.document_id if previous else uuid4().hex,
        )

    def _document_changed(self, document):
        if document:
            self._restore_preprocess(document)
            with QSignalBlocker(self.gap_limit):
                self.gap_limit.setValue(document.config.connect_gap_px)
            self.min_lateral_length.setValue(document.config.spur_length_px)
        super()._document_changed(document)
        if document:
            self.tree.expandAll()

    def _populate_summary(self, table):
        row = self._tables["dicot_summary"].iloc[0]
        length = row.unit
        density = "1/" + length
        metrics = [
            ("主根长度", row.primary_length, length),
            ("主根弯曲度", row.tortuosity, ""),
            ("侧根数", row.lateral_count, ""),
            ("待确认侧根数", row.pending_laterals, ""),
            ("侧根总长", row.lateral_length, length),
            ("平均侧根长", row.mean_lateral_length, length),
            ("侧根密度", row.density_full, density),
            ("分支区密度", row.density_zone, density),
            ("首条侧根位置", row.first_attachment, length),
            ("末条侧根位置", row.last_attachment, length),
            ("分支区长度", row.branch_zone_length, length),
            ("已归属总根长", row.assigned_length, length),
            ("全掩码骨架总长", row.mask_skeleton_length, length),
            ("桥接长度", row.bridge_length, length),
            ("根系深度", row.depth, length),
            ("根系宽度", row.width, length),
        ]
        self.result_tabs.setTabToolTip(1, tr("主根汇总"))
        self.summary.setColumnCount(3)
        self.summary.setRowCount(len(metrics))
        self.summary.setHorizontalHeaderLabels([tr("指标"), tr("数值"), tr("单位")])
        self.summary.verticalHeader().setVisible(False)
        for i, (name, value, unit) in enumerate(metrics):
            precision = 0 if name.endswith("数") else 4 if unit == density else 2
            for j, text in enumerate((tr(name), _display(value, precision), unit)):
                self.summary.setItem(i, j, QTableWidgetItem(text))
        self.summary.resizeColumnsToContents()

    def _select_root(self, root_id):
        super()._select_root(root_id)
        if root_id and self.controller.document.root_by_id(root_id).base_mark_id:
            for btn in (self.reparent_btn, self.detach_btn, self.reverse_btn, self.delete_btn):
                btn.setEnabled(False)

    def _apply_node_move(self, command):
        doc = self.controller.document
        if not doc.root_by_id(command["root_id"]).base_mark_id or not self._source_valid:
            return super()._apply_node_move(command)
        try:
            edited = self.facade.apply_vector_edit(doc, command).document
        except ValueError as exc:
            self._show_error(str(exc))
            return
        edited.dicot["alternative"] = []
        self._run(lateral_only=True, edited=edited)
