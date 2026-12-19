# -*- coding: utf-8 -*-
"""统计面板：展示整体表型、径级分布直方图与按根分块的层级统计。"""
from __future__ import annotations

from plant_phenotype.gui.i18n import language, set_text, tr

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QGroupBox,
    QTableWidget,
    QTableWidgetItem,
    QLabel,
    QScrollArea,
    QTabWidget,
)


def _fmt_num(val, digits: int = 4) -> str:
    if val is None:
        return "—"
    try:
        v = float(val)
        if v != v:
            return "—"
        if abs(v) >= 1000 or (0 < abs(v) < 1e-3):
            return f"{v:.4g}"
        return f"{v:.{digits}f}"
    except (TypeError, ValueError):
        return str(val)


class RootPhenotypeStatsPanel(QWidget):
    """展示 PipelineResult 的整体表型、径级分布直方图与层级统计。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(4)

        self._placeholder = QLabel("未分析")
        self._placeholder.setWordWrap(True)
        outer.addWidget(self._placeholder)

        self._tabs = QTabWidget()
        self._tabs.setUsesScrollButtons(True)
        self._tabs.setVisible(False)
        outer.addWidget(self._tabs, 1)

        # Tab 0: 整体表型
        self._global_table = QTableWidget()
        self._global_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._global_table.verticalHeader().setVisible(False)
        self._tabs.addTab(self._global_table, "表型")

        # Tab 1: 径级分布
        self._hist_table = QTableWidget()
        self._hist_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._hist_table.verticalHeader().setVisible(False)
        self._tabs.addTab(self._hist_table, "分布")

        # Tab 2: 层级统计
        self._level_widget = QWidget()
        self._level_layout = QVBoxLayout(self._level_widget)
        self._level_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        level_scroll = QScrollArea()
        level_scroll.setWidget(self._level_widget)
        level_scroll.setWidgetResizable(True)
        self._tabs.addTab(level_scroll, "层级")

        self._group_boxes: list = []
        self._result = None
        self._scale_factor = None
        self._scale_unit = "mm"
        self._mm_per_pixel = None

    def retranslate_data(self) -> None:
        if self._result is not None:
            self.set_result(
                self._result,
                scale_factor=self._scale_factor,
                scale_unit=self._scale_unit,
                mm_per_pixel=self._mm_per_pixel,
            )

    def _clear_level_boxes(self) -> None:
        for g in self._group_boxes:
            g.setParent(None)
            g.deleteLater()
        self._group_boxes.clear()

    def _populate_global_traits(self, result) -> None:
        df = getattr(result, "global_traits_df", None)
        self._global_table.clear()
        if df is None or df.empty:
            self._global_table.setRowCount(0)
            self._global_table.setColumnCount(0)
            return
        self._global_table.setColumnCount(3)
        self._global_table.setHorizontalHeaderLabels([tr("指标"), tr("数值"), tr("单位")])
        self._global_table.setRowCount(len(df))
        use_en = language() == "en"
        for i, row in enumerate(df.to_dict("records")):
            name = str(row.get("en_name") if use_en else row.get("zh_name"))
            val_str = _fmt_num(row.get("value"), 4)
            unit_str = str(row.get("unit") or "")
            name_item = QTableWidgetItem(name)
            name_item.setToolTip(f"{row.get('zh_name')} / {row.get('en_name')}")
            self._global_table.setItem(i, 0, name_item)
            self._global_table.setItem(i, 1, QTableWidgetItem(val_str))
            self._global_table.setItem(i, 2, QTableWidgetItem(unit_str))
        self._global_table.resizeColumnsToContents()

    def _populate_diameter_histogram(self, result) -> None:
        df = getattr(result, "diameter_histogram_df", None)
        self._hist_table.clear()
        if df is None or df.empty:
            self._hist_table.setRowCount(0)
            self._hist_table.setColumnCount(0)
            return
        mm_per_px = getattr(result, "mm_per_pixel", None)
        cal = mm_per_px is not None and mm_per_px > 0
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
        self._hist_table.setColumnCount(len(headers))
        self._hist_table.setHorizontalHeaderLabels(headers)
        self._hist_table.setRowCount(len(df))
        for i, row in enumerate(df.to_dict("records")):
            self._hist_table.setItem(i, 0, QTableWidgetItem(str(row.get("diameter_class", ""))))
            self._hist_table.setItem(i, 1, QTableWidgetItem(_fmt_num(row.get(l_col), 3)))
            self._hist_table.setItem(i, 2, QTableWidgetItem(_fmt_num(row.get("length_ratio_pct"), 1)))
            self._hist_table.setItem(i, 3, QTableWidgetItem(_fmt_num(row.get(p_col), 3)))
            self._hist_table.setItem(i, 4, QTableWidgetItem(_fmt_num(row.get(s_col), 3)))
            self._hist_table.setItem(i, 5, QTableWidgetItem(_fmt_num(row.get(v_col), 3)))
        self._hist_table.resizeColumnsToContents()

    def _populate_level_stats(self, result) -> None:
        self._clear_level_boxes()
        mm_per_px = self._mm_per_pixel
        if mm_per_px is None:
            mm_per_px = getattr(result, "mm_per_pixel", None)
        scale_factor = self._scale_factor
        scale_unit = self._scale_unit or "mm"
        if mm_per_px is not None and mm_per_px > 0:
            scale_factor = 1.0 / mm_per_px
            scale_unit = "mm"

        def _fmt(v):
            if scale_factor is not None and scale_factor > 0:
                return f"{(v / scale_factor):.4f}"
            return f"{v:.2f}"

        headers = [tr(label) for label in ("层级", "名称", "数量", "总长度", "平均长度", "平均直径")]
        if scale_factor is not None and scale_factor > 0:
            headers = [
                tr("层级"),
                tr("名称"),
                tr("数量"),
                tr("总长度 {}", scale_unit),
                tr("平均长度 {}", scale_unit),
                tr("平均直径 {}", scale_unit),
            ]

        roots = getattr(result, "roots", None) or []
        if roots:
            for k, root in enumerate(roots):
                summary_df = root.get("summary_df")
                if summary_df is None or summary_df.empty:
                    continue
                g = QGroupBox(tr("根{}", k + 1))
                self._level_layout.addWidget(g)
                self._group_boxes.append(g)
                ly = QVBoxLayout(g)
                table = QTableWidget()
                table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
                table.setColumnCount(6)
                table.setHorizontalHeaderLabels(headers)
                table.setRowCount(len(summary_df))
                for i, row in summary_df.iterrows():
                    table.setItem(i, 0, QTableWidgetItem(str(int(row.get("level", 0)))))
                    table.setItem(i, 1, QTableWidgetItem(tr(str(row.get("name", "")))))
                    table.setItem(i, 2, QTableWidgetItem(str(int(row.get("count", 0)))))
                    table.setItem(i, 3, QTableWidgetItem(_fmt(row.get("total_length", 0))))
                    table.setItem(i, 4, QTableWidgetItem(_fmt(row.get("avg_length", 0))))
                    table.setItem(i, 5, QTableWidgetItem(_fmt(row.get("avg_diameter", 0))))
                table.resizeColumnsToContents()
                ly.addWidget(table)
            return

        df = getattr(result, "summary_df", None)
        if df is None or df.empty:
            return
        g = QGroupBox(tr("统计"))
        self._level_layout.addWidget(g)
        self._group_boxes.append(g)
        ly = QVBoxLayout(g)
        table = QTableWidget()
        table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        table.setColumnCount(6)
        table.setHorizontalHeaderLabels(headers)
        table.setRowCount(len(df))
        for i, row in df.iterrows():
            table.setItem(i, 0, QTableWidgetItem(str(int(row.get("level", 0)))))
            table.setItem(i, 1, QTableWidgetItem(tr(str(row.get("name", "")))))
            table.setItem(i, 2, QTableWidgetItem(str(int(row.get("count", 0)))))
            table.setItem(i, 3, QTableWidgetItem(_fmt(row.get("total_length", 0))))
            table.setItem(i, 4, QTableWidgetItem(_fmt(row.get("avg_length", 0))))
            table.setItem(i, 5, QTableWidgetItem(_fmt(row.get("avg_diameter", 0))))
        table.resizeColumnsToContents()
        ly.addWidget(table)

    def set_result(self, result, scale_factor=None, scale_unit: str = "mm", mm_per_pixel=None) -> None:
        """result: PipelineResult 或 None。支持 mm_per_pixel（优先）或旧参数 scale_factor (px/unit)。"""
        self._result = result
        self._scale_factor = scale_factor
        self._scale_unit = scale_unit or "mm"
        self._mm_per_pixel = mm_per_pixel

        self._clear_level_boxes()
        self._global_table.clear()
        self._global_table.setRowCount(0)
        self._hist_table.clear()
        self._hist_table.setRowCount(0)

        if result is None:
            self._tabs.setVisible(False)
            self._placeholder.setVisible(True)
            set_text(self._placeholder, "未分析")
            return
        if getattr(result, "error", None):
            self._tabs.setVisible(False)
            self._placeholder.setVisible(True)
            self._placeholder.setText(tr("错误: ") + (result.error or "")[:200])
            return

        has_global = getattr(result, "global_traits_df", None) is not None and not result.global_traits_df.empty
        has_roots = bool(getattr(result, "roots", None))
        has_summary = getattr(result, "summary_df", None) is not None and not result.summary_df.empty
        if not has_global and not has_roots and not has_summary:
            self._tabs.setVisible(False)
            self._placeholder.setVisible(True)
            set_text(self._placeholder, "无统计")
            return

        self._placeholder.setVisible(False)
        self._tabs.setVisible(True)
        self._populate_global_traits(result)
        self._populate_diameter_histogram(result)
        self._populate_level_stats(result)
