# -*- coding: utf-8 -*-
"""数据标注 Tab：与 dataset-tool 一致的画布标注、保存、切块与还原。"""
from __future__ import annotations

from pathlib import Path
from typing import Any, List, Optional

import numpy as np
from plant_phenotype.gui.i18n import set_text, tr, translate_ui

from PyQt6.QtCore import Qt, QSettings, QSignalBlocker, QSize, QThread, pyqtSignal, QRectF
from PyQt6.QtGui import (
    QImage,
    QIcon,
    QPixmap,
    QPainter,
    QColor,
    QKeySequence,
    QShortcut,
    QPen,
    QBrush,
)
from PyQt6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QPushButton,
    QSpinBox,
    QLabel,
    QCheckBox,
    QComboBox,
    QInputDialog,
    QFileDialog,
    QMessageBox,
    QFrame,
    QSplitter,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QDoubleSpinBox,
    QButtonGroup,
    QSlider,
    QGraphicsEllipseItem,
    QApplication,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QTabWidget,
)

from plant_phenotype.annotation import class_mask
from plant_phenotype.annotation.facade import BrushShape, get_facade
from plant_phenotype.datasets.schema import LabelClass, default_color
from plant_phenotype.gui.image_loading import ImageQueue
from plant_phenotype.gui.names import NameLabel
from .image_reader import AnnotationReader
from plant_phenotype.datasets.store import DatasetError, DatasetProtectedError, DatasetStore
from plant_phenotype.gui.canvas import CanvasView
from plant_phenotype.gui.dataset_panel import DatasetSamplePanel
from plant_phenotype.gui.utils import equalize_widths
from plant_phenotype.gui.workdir_tree import WorkdirTreePanel

_facade = get_facade()
IMAGE_EXTENSIONS = _facade.image_extensions()
MASK_SUFFIX = _facade.mask_suffix()
_TILE_DEFAULTS = _facade.default_tile_params()
DEFAULT_TILE_SIZE = _TILE_DEFAULTS["tile_size"]
DEFAULT_MIN_FOREGROUND_RATIO = _TILE_DEFAULTS["min_foreground_ratio"]


def _brush_icon(shape: BrushShape, size: int = 24) -> QIcon:
    """生成圆形或方形笔刷的工具栏图标。"""
    pix = QPixmap(size, size)
    pix.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pix)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(QColor(60, 60, 60))
    painter.setBrush(QColor(0, 160, 0))
    margin = 2
    r = (size - 2 * margin) // 2
    cx = cy = size // 2
    if shape == BrushShape.CIRCLE:
        painter.drawEllipse(cx - r, cy - r, 2 * r, 2 * r)
    else:
        painter.drawRect(cx - r, cy - r, 2 * r, 2 * r)
    painter.end()
    return QIcon(pix)


def _mask_bool_to_overlay_qimage(mask: np.ndarray, rgba: tuple[int, int, int, int] = (255, 200, 0, 120)) -> QImage:
    """二值 mask → RGBA QImage，用于画布半透明预览。"""
    h, w = mask.shape[:2]
    rgba_arr = np.zeros((h, w, 4), dtype=np.uint8)
    m = mask.astype(bool)
    rgba_arr[m, 0] = rgba[0]
    rgba_arr[m, 1] = rgba[1]
    rgba_arr[m, 2] = rgba[2]
    rgba_arr[m, 3] = rgba[3]
    if not rgba_arr.flags["C_CONTIGUOUS"]:
        rgba_arr = np.ascontiguousarray(rgba_arr)
    return QImage(rgba_arr.data, w, h, w * 4, QImage.Format.Format_RGBA8888).copy()


class Sam2Worker(QThread):
    finished_ok = pyqtSignal(object, object, str, int)
    finished_err = pyqtSignal(str, int)

    def __init__(
        self,
        model: Any,
        image_rgb: np.ndarray,
        marks: List[dict],
        cached_emb: Optional[dict],
        cache_key: str,
        generation: int,
    ) -> None:
        super().__init__()
        self.setObjectName("Sam2Worker")
        self._model = model
        self._image_rgb = np.ascontiguousarray(image_rgb)
        self._marks = [dict(m) for m in marks]
        self._cached_emb = cached_emb
        self._cache_key = cache_key
        self._generation = generation

    def run(self) -> None:
        try:
            mask_f, emb_out = get_facade().predict_sam2_mask(
                self._model,
                self._image_rgb,
                self._marks,
                embedding=self._cached_emb,
            )
            mask_b = mask_f > 0.0
            self.finished_ok.emit(mask_b, emb_out, self._cache_key, self._generation)
        except Exception as e:
            self.finished_err.emit(str(e), self._generation)


class AnnotationTab(QWidget):
    """数据标注页：左侧工具 + 上方主操作栏/工具选项 + 画布 + 右侧工作目录树（与 dataset-tool/rootmask 一致）。"""

    def __init__(self, parent=None, platform_app=None):
        super().__init__(parent)
        self._platform_app = platform_app
        self._task_id: str | None = None
        self._task_kind: str | None = None
        self._current_image_path: Path | None = None
        self._current_sample: tuple[str, str] | None = None  # (dataset_id, sample_id)
        self._folder_tile: tuple[Path, str] | None = None  # (切块数据集目录, 样本编号)
        self._local_classes = [LabelClass(1, "前景", (0, 255, 0))]
        self._classes = self._local_classes
        self._read_only = False
        store = platform_app.datasets.store if platform_app else None
        self._reader = AnnotationReader(store, IMAGE_EXTENSIONS, MASK_SUFFIX)
        self._images = ImageQueue(self)
        self._images.ready.connect(self._show_image)
        self._images.failed.connect(self._image_failed)
        self._pending = None
        self._direction = 1
        self._output_dir: Path | None = None
        self._tiles_base_dir: Path | None = None
        self._undo_stack = _facade.new_undo_stack()
        self._annotation_modified = False  # 仅在实际编辑过标注时为 True，加载/保存后为 False
        self._auto_save_on_switch = False  # 勾选“下次默认保存”后为 True，切换时自动保存不提示；重启后重置
        self._last_save_dir: Path | None = None  # 上次保存所在目录，勾选默认保存后自动保存时使用，不再弹窗选路径
        self._sam2_model: Any = None
        self._sam2_model_paths: tuple[Path, Path] | None = None
        self._sam2_marks: List[dict] = []
        self._sam2_marker_items: List[QGraphicsEllipseItem] = []
        self._sam2_preview_mask: Optional[np.ndarray] = None
        self._sam2_worker: Optional[Sam2Worker] = None
        self._sam2_gen: int = 0
        self._sam2_cache = _facade.new_sam2_embedding_cache(max_items=2)
        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)

        # ---------- 左侧：仅标注工具（Labelme 式窄栏）----------
        tools_side = QWidget()
        tools_side.setObjectName("toolsSideBar")
        tools_side_layout = QVBoxLayout(tools_side)
        tools_side_layout.setContentsMargins(6, 6, 6, 6)
        tools_side_layout.setSpacing(6)

        self._tool_group = QButtonGroup(self)
        self._tool_group.setExclusive(True)
        theme = "dark" if self.palette().window().color().lightness() < 128 else "light"
        icons = Path(__file__).resolve().parents[3] / "resources" / "icons"
        sheet = QImage(str(icons / f"annotation-{theme}.png"))

        def tool_button(name, tip, column=None, *, labeled=False):
            button = QPushButton()
            button.setCheckable(True)
            button.setAccessibleName(name)
            button.setToolTip(tip)
            button.setIconSize(QSize(34, 40) if labeled else QSize(27, 27))
            if column is None:
                image = QImage(str(icons / f"pointer-{theme}.png")).copy(288, 288, 1472, 1472)
                image = image.scaledToWidth(108, Qt.TransformationMode.SmoothTransformation)
            else:
                # 第二排保留图内的 Otsu、RG、SAM2 字样。
                x = (508, 1248, 1988)[column]
                image = sheet.copy(x - 244, 916, 488, 560) if labeled else sheet.copy(x - 220, 254, 440, 440)
            if image.isNull():
                button.setText(name)
            else:
                button.setIcon(QIcon(QPixmap.fromImage(image)))
            self._tool_group.addButton(button)
            tools_side_layout.addWidget(button)
            return button

        self._pointer_btn = tool_button("鼠标指针", "切换到鼠标指针，浏览图像而不修改标注")
        self._brush_btn = tool_button("笔刷", "笔刷绘制前景", 0)
        self._erase_btn = tool_button("橡皮", "橡皮擦除", 1)
        self._fill_btn = tool_button("油漆桶", "填充连通区域", 2)
        self._otsu_fill_btn = tool_button("大津油漆桶", "按灰度阈值填充", 0, labeled=True)
        self._region_grow_btn = tool_button("区域增长", "填充灰度差在容差内的相邻像素", 1, labeled=True)
        self._sam2_btn = tool_button("SAM2\n点提示", "左键添加提示点，右键移除", 2, labeled=True)
        self._brush_btn.setChecked(True)
        tools_side_layout.addStretch(1)
        self._tool_group.buttonClicked.connect(self._on_tool_changed)

        # ---------- 工具选项栏（随左侧工具切换）----------
        self._tool_options_stack = QStackedWidget()
        self._tool_options_stack.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum)

        # 页 0：笔刷 / 橡皮（共用形状与大小）
        page_brush = QWidget()
        brush_row = QHBoxLayout(page_brush)
        brush_row.setContentsMargins(4, 0, 4, 0)
        brush_row.setSpacing(6)
        brush_row.addWidget(QLabel("笔刷形状:"))
        self._brush_shape_group = QButtonGroup(self)
        self._brush_circle_btn = QPushButton()
        self._brush_circle_btn.setToolTip("圆形笔刷")
        self._brush_circle_btn.setIcon(_brush_icon(BrushShape.CIRCLE, size=20))
        self._brush_circle_btn.setCheckable(True)
        self._brush_circle_btn.setChecked(True)
        self._brush_circle_btn.setProperty("mdShape", "square")
        self._brush_circle_btn.clicked.connect(lambda: self._on_brush_shape_changed(BrushShape.CIRCLE))
        self._brush_shape_group.addButton(self._brush_circle_btn)
        brush_row.addWidget(self._brush_circle_btn)
        self._brush_square_btn = QPushButton()
        self._brush_square_btn.setToolTip("方形笔刷")
        self._brush_square_btn.setIcon(_brush_icon(BrushShape.SQUARE, size=20))
        self._brush_square_btn.setCheckable(True)
        self._brush_square_btn.setProperty("mdShape", "square")
        self._brush_square_btn.clicked.connect(lambda: self._on_brush_shape_changed(BrushShape.SQUARE))
        self._brush_shape_group.addButton(self._brush_square_btn)
        brush_row.addWidget(self._brush_square_btn)
        brush_row.addWidget(QLabel("笔刷大小:"))
        self._brush_spin = QSpinBox()
        self._brush_spin.setRange(1, 200)
        self._brush_spin.setValue(20)
        self._brush_spin.valueChanged.connect(self._on_brush_size_changed)
        self._brush_spin.setMaximumHeight(28)
        brush_row.addWidget(self._brush_spin)
        brush_row.addStretch(1)
        self._tool_options_stack.addWidget(page_brush)

        # 页 1：鼠标指针和油漆桶均无额外选项
        self._tool_options_stack.addWidget(QWidget())

        # 页 2：大津油漆桶
        page_otsu = QWidget()
        otsu_row = QHBoxLayout(page_otsu)
        otsu_row.setContentsMargins(4, 0, 4, 0)
        otsu_row.setSpacing(6)
        otsu_row.addWidget(QLabel("阈值:"))
        self._otsu_threshold_slider = QSlider(Qt.Orientation.Horizontal)
        self._otsu_threshold_slider.setRange(0, 255)
        self._otsu_threshold_slider.setValue(128)
        self._otsu_threshold_slider.setMinimumWidth(120)
        self._otsu_threshold_slider.setMaximumWidth(220)
        self._otsu_threshold_slider.valueChanged.connect(self._on_otsu_threshold_changed)
        self._otsu_threshold_slider.setMaximumHeight(24)
        otsu_row.addWidget(self._otsu_threshold_slider)
        self._otsu_threshold_label = QLabel("128")
        self._otsu_threshold_label.setMinimumWidth(28)
        otsu_row.addWidget(self._otsu_threshold_label)
        self._otsu_auto_btn = QPushButton("取大津")
        self._otsu_auto_btn.setToolTip("计算大津阈值")
        self._otsu_auto_btn.clicked.connect(self._on_otsu_auto_clicked)
        otsu_row.addWidget(self._otsu_auto_btn)
        otsu_row.addStretch(1)
        self._tool_options_stack.addWidget(page_otsu)

        # 页 3：区域增长
        page_region = QWidget()
        region_row = QHBoxLayout(page_region)
        region_row.setContentsMargins(4, 0, 4, 0)
        region_row.setSpacing(6)
        region_row.addWidget(QLabel("容差:"))
        self._region_grow_slider = QSlider(Qt.Orientation.Horizontal)
        self._region_grow_slider.setRange(0, 255)
        self._region_grow_slider.setValue(32)
        self._region_grow_slider.setMinimumWidth(100)
        self._region_grow_slider.setMaximumWidth(200)
        self._region_grow_slider.valueChanged.connect(self._on_region_grow_tolerance_changed)
        self._region_grow_slider.setMaximumHeight(24)
        region_row.addWidget(self._region_grow_slider)
        self._region_grow_label = QLabel("32")
        self._region_grow_label.setMinimumWidth(28)
        region_row.addWidget(self._region_grow_label)
        region_row.addStretch(1)
        self._tool_options_stack.addWidget(page_region)

        # 页 4：SAM2（权重由标注门面统一解析）
        page_sam2 = QWidget()
        sam2_outer = QVBoxLayout(page_sam2)
        sam2_outer.setContentsMargins(0, 0, 0, 0)
        sam2_scroll = QScrollArea()
        sam2_scroll.setWidgetResizable(True)
        sam2_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        sam2_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        sam2_scroll.setFrameShape(QFrame.Shape.NoFrame)
        sam2_scroll.setMaximumHeight(72)
        sam2_inner = QWidget()
        # 分两行：上行为提示点参数，下行为清除/写入，窄屏下主操作仍可见
        sam2_v = QVBoxLayout(sam2_inner)
        sam2_v.setContentsMargins(4, 0, 4, 0)
        sam2_v.setSpacing(2)
        sam2_h = QHBoxLayout()
        sam2_h.setSpacing(6)
        sam2_action_row = QHBoxLayout()
        sam2_action_row.setSpacing(6)
        sam2_v.addLayout(sam2_h)
        sam2_v.addLayout(sam2_action_row)

        self._sam2_pos_btn = QPushButton("正点")
        self._sam2_pos_btn.setCheckable(True)
        self._sam2_pos_btn.setChecked(True)
        self._sam2_pos_btn.setToolTip("标记前景")
        self._sam2_neg_btn = QPushButton("负点")
        self._sam2_neg_btn.setCheckable(True)
        self._sam2_neg_btn.setToolTip("标记背景")
        self._sam2_polarity_group = QButtonGroup(self)
        self._sam2_polarity_group.setExclusive(True)
        self._sam2_polarity_group.addButton(self._sam2_pos_btn)
        self._sam2_polarity_group.addButton(self._sam2_neg_btn)
        self._sam2_pos_btn.clicked.connect(self._on_sam2_polarity_changed)
        self._sam2_neg_btn.clicked.connect(self._on_sam2_polarity_changed)
        sam2_h.addWidget(self._sam2_pos_btn)
        sam2_h.addWidget(self._sam2_neg_btn)
        equalize_widths([self._sam2_pos_btn, self._sam2_neg_btn])

        sam2_h.addWidget(QLabel("点半径:"))
        self._sam2_point_radius_spin = QSpinBox()
        self._sam2_point_radius_spin.setRange(2, 40)
        pr_saved = QSettings().value("annotation_sam2_point_radius", 8)
        try:
            self._sam2_point_radius_spin.setValue(int(pr_saved))
        except (TypeError, ValueError):
            self._sam2_point_radius_spin.setValue(8)
        self._sam2_point_radius_spin.setToolTip("Ctrl+滚轮调整半径")
        self._sam2_point_radius_spin.valueChanged.connect(self._on_sam2_point_radius_changed)
        self._sam2_point_radius_spin.setMaximumHeight(28)
        sam2_h.addWidget(self._sam2_point_radius_spin)

        ov_saved = QSettings().value("annotation_sam2_overlay_opacity", 45)
        try:
            ov_i = int(ov_saved)
        except (TypeError, ValueError):
            ov_i = 45
        ov_i = max(5, min(100, ov_i))
        self._sam2_overlay_opacity = ov_i / 100.0
        sam2_h.addWidget(QLabel("预览透明度:"))
        self._sam2_overlay_slider = QSlider(Qt.Orientation.Horizontal)
        self._sam2_overlay_slider.setRange(5, 100)
        self._sam2_overlay_slider.setValue(ov_i)
        self._sam2_overlay_slider.setMinimumWidth(60)
        self._sam2_overlay_slider.setMaximumWidth(120)
        self._sam2_overlay_slider.setToolTip("仅影响预览")
        self._sam2_overlay_slider.valueChanged.connect(self._on_sam2_overlay_opacity_changed)
        self._sam2_overlay_slider.setMaximumHeight(24)
        sam2_h.addWidget(self._sam2_overlay_slider)
        self._sam2_overlay_opacity_label = QLabel(str(ov_i))
        self._sam2_overlay_opacity_label.setMinimumWidth(28)
        sam2_h.addWidget(self._sam2_overlay_opacity_label)

        sam2_h.addStretch(1)

        self._sam2_clear_btn = QPushButton("清除提示点")
        self._sam2_clear_btn.setToolTip("清除提示点和预览")
        self._sam2_clear_btn.clicked.connect(self._sam2_clear_prompts)
        sam2_action_row.addWidget(self._sam2_clear_btn)
        self._sam2_apply_btn = QPushButton("写入标注")
        self._sam2_apply_btn.setToolTip(
            "合并到标注层 · Ctrl+Z 撤销"
        )
        self._sam2_apply_btn.setProperty("mdRole", "filled")
        self._sam2_apply_btn.clicked.connect(self._sam2_apply_preview)
        sam2_action_row.addWidget(self._sam2_apply_btn)
        sam2_action_row.addStretch(1)

        sam2_scroll.setWidget(sam2_inner)
        sam2_outer.addWidget(sam2_scroll)
        self._tool_options_stack.addWidget(page_sam2)

        # ---------- 顶栏：上行文件与切块，下行工具选项与透明度 ----------
        top_bar = QWidget()
        top_bar.setObjectName("annotationTopBar")
        self._top_bar = top_bar
        top_outer = QVBoxLayout(top_bar)
        top_outer.setContentsMargins(6, 2, 6, 2)
        top_outer.setSpacing(2)

        file_row = QHBoxLayout()
        file_row.setSpacing(4)
        file_row.setAlignment(Qt.AlignmentFlag.AlignVCenter)
        top_outer.addLayout(file_row)

        open_btn = QPushButton("打开图像")
        open_btn.clicked.connect(self._open_image)
        file_row.addWidget(open_btn)

        save_btn = QPushButton("保存掩码")
        save_btn.clicked.connect(self._save_mask)
        file_row.addWidget(save_btn)

        out_btn = QPushButton("选择标注目录")
        out_btn.clicked.connect(self._select_output_dir)
        file_row.addWidget(out_btn)

        tile_btn = QPushButton("批量切块")
        tile_btn.setToolTip("切分目录中的原图与掩码")
        tile_btn.clicked.connect(self._run_preprocessing)
        file_row.addWidget(tile_btn)
        reassemble_btn = QPushButton("拼接还原")
        reassemble_btn.setToolTip("还原原图与掩码")
        reassemble_btn.clicked.connect(self._run_reassemble)
        file_row.addWidget(reassemble_btn)
        equalize_widths([open_btn, save_btn, out_btn, tile_btn, reassemble_btn])
        file_row.addStretch(1)
        file_row.addWidget(QLabel("类别:"))
        self._class_combo = QComboBox()
        self._class_combo.setProperty("dataItems", True)
        self._class_combo.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self._class_combo.setMinimumWidth(95)
        self._class_combo.setMaximumWidth(180)
        self._class_combo.currentIndexChanged.connect(self._select_class)
        file_row.addWidget(self._class_combo, 2)
        self._add_class_btn = QPushButton("+")
        self._add_class_btn.setProperty("mdShape", "square")
        self._add_class_btn.setToolTip("新增类别")
        self._add_class_btn.setAccessibleName("新增类别")
        self._add_class_btn.clicked.connect(self._add_class)
        file_row.addWidget(self._add_class_btn)
        self._tile_btn = tile_btn
        self._reassemble_btn = reassemble_btn

        tool_row = QHBoxLayout()
        tool_row.setSpacing(4)
        tool_row.setAlignment(Qt.AlignmentFlag.AlignVCenter)
        tool_row.addWidget(self._tool_options_stack, 1)

        sep_view = QFrame()
        sep_view.setFrameShape(QFrame.Shape.VLine)
        sep_view.setFrameShadow(QFrame.Shadow.Sunken)
        sep_view.setFixedWidth(1)
        sep_view.setMinimumHeight(18)
        sep_view.setMaximumHeight(48)
        tool_row.addWidget(sep_view)

        tool_row.addWidget(QLabel("标注透明度:"))
        self._annotation_opacity_slider = QSlider(Qt.Orientation.Horizontal)
        self._annotation_opacity_slider.setRange(10, 100)
        self._annotation_opacity_slider.setValue(100)
        self._annotation_opacity_slider.setMaximumWidth(100)
        self._annotation_opacity_slider.setMaximumHeight(24)
        self._annotation_opacity_slider.valueChanged.connect(self._on_annotation_opacity_changed)
        tool_row.addWidget(self._annotation_opacity_slider)
        self._show_mask_check = QCheckBox("显示标注层")
        self._show_mask_check.setChecked(True)
        self._show_mask_check.toggled.connect(self._on_show_mask_toggled)
        tool_row.addWidget(self._show_mask_check)
        top_outer.addLayout(tool_row)

        # 垂直方向固定为内容高度，随当前工具选项行变化，不参与画布的拉伸分配
        top_bar.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)

        # ---------- 中间：顶栏 + 画布 ----------
        content_widget = QWidget()
        content_layout = QVBoxLayout(content_widget)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.setSpacing(0)

        self._canvas = CanvasView(self)
        self._fill_class_combo()
        self._canvas.brushSizeChanged.connect(self._on_canvas_brush_size_changed)
        self._canvas.annotationVisibilityChanged.connect(self._on_annotation_visibility_changed)
        self._canvas.prevImageRequested.connect(self._go_prev_image)
        self._canvas.nextImageRequested.connect(self._go_next_image)
        self._canvas.sam2PromptClicked.connect(self._on_sam2_prompt_clicked)
        self._canvas.sam2RemoveNearestRequested.connect(self._sam2_remove_nearest_point)
        self._canvas.sam2PointRadiusChanged.connect(self._on_canvas_sam2_point_radius_changed)
        self._canvas.set_sam2_point_radius(self._sam2_point_radius_spin.value())

        def on_before_edit():
            layer = self._canvas.get_annotation_layer()
            if layer:
                self._undo_stack.push(layer)
            self._annotation_modified = True

        self._canvas.set_on_before_edit(on_before_edit)
        self._canvas.set_on_stroke_done(lambda: None)

        QShortcut(QKeySequence.StandardKey.Undo, self, self._undo)
        QShortcut(QKeySequence.StandardKey.Save, self, self._save_mask)
        QShortcut(QKeySequence(Qt.Key.Key_BracketLeft), self,
                  lambda: self._brush_spin.setValue(max(1, self._brush_spin.value() - 5)))
        QShortcut(QKeySequence(Qt.Key.Key_BracketRight), self,
                  lambda: self._brush_spin.setValue(min(200, self._brush_spin.value() + 5)))

        content_layout.addWidget(top_bar)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        splitter.setHandleWidth(6)
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.addWidget(self._canvas)
        self._status_label = NameLabel()
        self._status_label.setProperty("mdRole", "status")
        left_layout.addWidget(self._status_label)
        splitter.addWidget(left)

        self._workdir_panel = WorkdirTreePanel(
            self,
            title="",
            file_extensions=IMAGE_EXTENSIONS,
            settings_key="annotation_last_work_directory",
        )
        self._workdir_panel.fileSelected.connect(self._request_file)
        self._side_tabs = QTabWidget()
        self._dataset_panel: DatasetSamplePanel | None = None
        if platform_app is not None:
            self._dataset_panel = DatasetSamplePanel(platform_app.datasets, self)
            platform_app.datasets.on_dataset_changed(self._refresh_annotation)
            self.destroyed.connect(lambda: platform_app.datasets.remove_listener(self._refresh_annotation))
            platform_app.datasets.on_current_changed(self._cancel_dataset_request)
            self.destroyed.connect(lambda: platform_app.datasets.remove_listener(self._cancel_dataset_request))
            self._dataset_panel.sampleSelected.connect(self._request_sample)
            self._dataset_panel.displayModeChanged.connect(self._apply_dataset_display)
            self._side_tabs.addTab(self._dataset_panel, "数据集")
        self._side_tabs.addTab(self._workdir_panel, "文件夹")
        splitter.addWidget(self._side_tabs)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 0)
        splitter.setSizes([760, 260])
        content_layout.addWidget(splitter)

        tools_scroll = QScrollArea()
        tools_scroll.setWidgetResizable(True)
        tools_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        tools_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        tools_scroll.setFrameShape(QFrame.Shape.NoFrame)
        tools_scroll.setWidget(tools_side)
        tools_scroll.setMinimumWidth(60)
        tools_scroll.setMaximumWidth(76)

        outer_splitter = QSplitter(Qt.Orientation.Horizontal)
        outer_splitter.setChildrenCollapsible(False)
        outer_splitter.setHandleWidth(6)
        outer_splitter.addWidget(tools_scroll)
        outer_splitter.addWidget(content_widget)
        outer_splitter.setStretchFactor(0, 0)
        outer_splitter.setStretchFactor(1, 1)
        outer_splitter.setSizes([60, 1200])

        main_layout.addWidget(outer_splitter, 1)

        self._sync_tool_options_page()
        if platform_app is not None:
            platform_app.tasks.task_state_changed.connect(self._on_task_state_changed)

    def _fill_class_combo(self, selected=None):
        if selected is None:
            selected = self._class_combo.currentData()
        with QSignalBlocker(self._class_combo):
            self._class_combo.clear()
            for cls in self._classes:
                swatch = QPixmap(14, 14)
                swatch.fill(QColor(*cls.color))
                name = tr("前景") if not self._current_sample and cls.name == "前景" else cls.name
                self._class_combo.addItem(QIcon(swatch), f"{cls.id} · {name}", cls.id)
            if self._classes:
                self._class_combo.setCurrentIndex(max(0, self._class_combo.findData(selected)))
        self._select_class()

    def retranslate_data(self):
        self._fill_class_combo()

    def _select_class(self):
        layer = self._canvas.get_annotation_layer()
        cid = self._class_combo.currentData()
        if layer is not None and cid in layer.class_colors:
            layer.select_class(cid)
            self._canvas.set_brush_color(layer.color)
            if self._sam2_btn.isChecked() and self._sam2_preview_mask is not None:
                self._sam2_show_overlay(self._sam2_preview_mask)
        self._class_combo.setToolTip(self._class_combo.currentText())

    def _set_classes(self, classes, index=None, selected=None):
        layer = self._canvas.get_annotation_layer()
        if layer is not None and classes:
            layer.set_classes({c.id: c.color for c in classes}, index)
            self._canvas.refresh_annotation_display()
        self._classes = classes
        if self._current_sample is None and self._folder_tile is None:
            self._local_classes = classes
        self._fill_class_combo(selected)
        self._set_read_only(self._read_only)

    def _refresh_annotation(self, dataset_id):
        if self._pending and self._pending[1] and dataset_id in (None, self._pending[1][0]):
            # A prediction or class change may have landed mid-decode.
            self._request_sample(*self._pending[1])
        if self._read_only or not (self._current_sample or self._folder_tile):
            return
        service = self._platform_app.datasets
        if self._folder_tile:
            root, _ = self._folder_tile
            if root.parent.resolve() != service.root.resolve():
                return
            active_id = root.name
        else:
            active_id = self._current_sample[0]
        if dataset_id not in (None, active_id) or not service.store.exists(active_id):
            return
        ds = service.store.snapshot(active_id)
        sid = (self._current_sample or self._folder_tile)[1]
        classes = ds.meta.foreground_classes
        if classes != self._classes:
            # A merge or removal invalidates both the open mask and its undo history.
            if {c.id for c in self._classes} - {c.id for c in classes}:
                self._set_read_only(True)
                set_text(self._status_label, "类别已合并或删除，请重新打开样本。")
                return
            self._set_classes(classes)
        # A write-back can change the open mask without changing the class table.
        sample = ds.sample(sid)
        if sample is None or sample.status != "predicted" or self._annotation_modified:
            return
        layer = self._canvas.get_annotation_layer()
        index = ds.load_index_mask(sample)
        if layer is not None and index is not None and not np.array_equal(layer.get_class_mask(), index):
            self._set_classes(classes, index)
            self._undo_stack.clear()

    def _add_class(self):
        if self._pending or self._read_only:
            return
        cid = max((c.id for c in self._classes), default=0) + 1
        name, ok = QInputDialog.getText(self, tr("新增类别"), tr("类别 {} 名称:", cid))
        if not ok or not name.strip():
            return
        name = name.strip()
        try:
            if cid > 65535 or any(c.name == name for c in self._classes):
                raise DatasetError(tr("类别名重复或编号超出范围。"))
            if self._current_sample or self._folder_tile:
                ds, _ = self._annotation_dataset()
                cls = ds.add_class(name)
                ds.save()
                self._set_classes(ds.meta.foreground_classes, selected=cls.id)
                self._notify_annotation_saved(ds)
            else:
                self._set_classes([*self._classes, LabelClass(cid, name, default_color(cid))], selected=cid)
        except (DatasetError, ValueError, OSError) as exc:
            QMessageBox.warning(self, tr("新增类别"), str(exc))

    def _set_read_only(self, read_only):
        self._read_only = read_only
        if read_only or not self._classes:
            self._pointer_btn.click()
        for button in self._tool_group.buttons():
            if button is not self._pointer_btn:
                button.setEnabled(not read_only and bool(self._classes))
        self._class_combo.setEnabled(not read_only)
        self._add_class_btn.setEnabled(not read_only)

    def _sam2_reset_on_new_image(self) -> None:
        self._sam2_gen += 1
        self._sam2_marks.clear()
        self._sam2_remove_all_markers()
        self._sam2_preview_mask = None
        self._canvas.set_overlay(None)
        self._sam2_cache.clear()

    def _sam2_remove_all_markers(self) -> None:
        sc = self._canvas.scene()
        for it in self._sam2_marker_items:
            sc.removeItem(it)
        self._sam2_marker_items.clear()

    def _sam2_invalidate_model(self) -> None:
        self._sam2_model = None
        self._sam2_model_paths = None

    def _on_sam2_polarity_changed(self) -> None:
        self._canvas.set_sam2_positive_point(self._sam2_pos_btn.isChecked())

    def _on_sam2_point_radius_changed(self, value: int) -> None:
        self._canvas.set_sam2_point_radius(value)
        QSettings().setValue("annotation_sam2_point_radius", value)
        self._sam2_sync_marker_sizes()

    def _on_canvas_sam2_point_radius_changed(self, value: int) -> None:
        self._sam2_point_radius_spin.blockSignals(True)
        if self._sam2_point_radius_spin.value() != value:
            self._sam2_point_radius_spin.setValue(value)
        self._sam2_point_radius_spin.blockSignals(False)
        QSettings().setValue("annotation_sam2_point_radius", value)
        self._sam2_sync_marker_sizes()

    def _on_sam2_overlay_opacity_changed(self, value: int) -> None:
        v = max(5, min(100, int(value)))
        self._sam2_overlay_opacity = v / 100.0
        self._sam2_overlay_opacity_label.setText(str(v))
        QSettings().setValue("annotation_sam2_overlay_opacity", v)
        self._canvas.set_overlay_opacity(self._sam2_overlay_opacity)

    def _sam2_sync_marker_sizes(self) -> None:
        r = self._sam2_point_radius_spin.value()
        if len(self._sam2_marker_items) != len(self._sam2_marks):
            return
        for item, m in zip(self._sam2_marker_items, self._sam2_marks):
            if m.get("type") != "point":
                continue
            x, y = m["data"]
            item.setRect(QRectF(x - r, y - r, 2 * r, 2 * r))

    def _ensure_sam2_model(self) -> bool:
        # 旧版 QSettings 中自动保存的缓存路径不能覆盖当前工作区的模型。
        try:
            pair = get_facade().ensure_sam2_weights(
                status=self._status_label.setText,
                pulse=QApplication.processEvents,
            )
        except Exception as e:
            QMessageBox.warning(
                self,
                "SAM2",
                tr("无法使用本地 ONNX，且根据配置自动下载失败：\n{}\n\n请检查网络，或编辑 resources/configs/sam2_weights.yaml / 缓存目录中的权重。", e),
            )
            return False

        if self._sam2_model is not None and self._sam2_model_paths == pair:
            return True
        try:
            self._sam2_model = get_facade().create_sam2_session(*pair)
            self._sam2_cache.clear()
            self._sam2_model_paths = pair
            return True
        except Exception as e:
            QMessageBox.warning(self, "SAM2", tr("加载 ONNX 失败:\n{}", e))
            self._sam2_model = None
            self._sam2_model_paths = None
            return False

    def _sam2_remove_nearest_point(self, x: int, y: int) -> None:
        if not self._sam2_btn.isChecked() or not self._sam2_marks:
            return
        layer = self._canvas.get_annotation_layer()
        if layer is None:
            return
        r = self._canvas.get_sam2_point_radius()
        max_dist = max(12.0, float(r) * 2.8)
        w, h = layer.width, layer.height
        xi = max(0, min(w - 1, x))
        yi = max(0, min(h - 1, y))
        best_i = -1
        best_d2 = max_dist * max_dist
        for i, m in enumerate(self._sam2_marks):
            if m.get("type") != "point":
                continue
            px, py = m["data"]
            d2 = (px - xi) ** 2 + (py - yi) ** 2
            if d2 <= best_d2:
                best_d2 = d2
                best_i = i
        if best_i < 0:
            set_text(self._status_label, "附近无提示点")
            return
        self._sam2_marks.pop(best_i)
        it = self._sam2_marker_items.pop(best_i)
        self._canvas.scene().removeItem(it)
        set_text(self._status_label, "已删除提示点")
        self._sam2_schedule_infer_or_clear_preview()

    def _sam2_schedule_infer_or_clear_preview(self) -> None:
        if not get_facade().marks_need_positive(self._sam2_marks):
            self._sam2_preview_mask = None
            self._canvas.set_overlay(None)
            set_text(self._status_label, "缺少正点")
            return
        self._sam2_schedule_infer()

    def _on_sam2_prompt_clicked(self, x: int, y: int, positive: bool) -> None:
        if not self._sam2_btn.isChecked():
            return
        layer = self._canvas.get_annotation_layer()
        if layer is None:
            return
        w, h = layer.width, layer.height
        xi = max(0, min(w - 1, x))
        yi = max(0, min(h - 1, y))
        self._sam2_marks.append({"type": "point", "data": [xi, yi], "label": 1 if positive else 0})
        self._sam2_add_marker_item(xi, yi, positive)
        self._sam2_schedule_infer()

    def _sam2_add_marker_item(self, x: int, y: int, positive: bool) -> None:
        r = self._sam2_point_radius_spin.value()
        item = QGraphicsEllipseItem(QRectF(x - r, y - r, 2 * r, 2 * r))
        item.setZValue(80)
        col = QColor(0, 200, 0) if positive else QColor(220, 40, 40)
        item.setPen(QPen(col, 2))
        item.setBrush(QBrush(col))
        item.setVisible(self._sam2_btn.isChecked())
        self._canvas.scene().addItem(item)
        self._sam2_marker_items.append(item)

    def _sam2_show_overlay(self, mask_b: np.ndarray) -> None:
        layer = self._canvas.get_annotation_layer()
        if layer is None:
            return
        qimg = _mask_bool_to_overlay_qimage(mask_b, (*layer.color, 120))
        self._canvas.set_overlay(qimg, opacity=self._sam2_overlay_opacity)

    def _sam2_schedule_infer(self) -> None:
        if self._sam2_worker is not None and self._sam2_worker.isRunning():
            return
        if not get_facade().marks_need_positive(self._sam2_marks):
            set_text(self._status_label, "缺少正点")
            return
        if not self._ensure_sam2_model():
            return
        img = self._canvas.get_base_image_np()
        if img is None or img.size == 0:
            return
        key = str(self._current_image_path.resolve()) if self._current_image_path else "_nosave_"
        emb = self._sam2_cache.get(key)
        self._sam2_worker = Sam2Worker(
            self._sam2_model, img, self._sam2_marks, emb, key, self._sam2_gen
        )
        self._sam2_worker.finished_ok.connect(self._on_sam2_infer_ok)
        self._sam2_worker.finished_err.connect(self._on_sam2_infer_err)
        self._sam2_worker.finished.connect(self._on_sam2_worker_finished)
        set_text(self._status_label, "SAM2：推理中…")
        self._sam2_worker.start()

    def _on_sam2_infer_ok(self, mask_b, emb_out, cache_key: str, gen: int) -> None:
        if gen != self._sam2_gen:
            return
        self._sam2_cache.put(cache_key, emb_out)
        self._sam2_preview_mask = mask_b
        if not self._sam2_btn.isChecked():
            return
        self._sam2_show_overlay(mask_b)
        set_text(self._status_label, "预览已更新")

    def _on_sam2_infer_err(self, msg: str, gen: int) -> None:
        if gen != self._sam2_gen:
            return
        QMessageBox.warning(self, tr("SAM2 推理失败"), msg)

    def _on_sam2_worker_finished(self) -> None:
        w = self.sender()
        if w is self._sam2_worker:
            self._sam2_worker = None

    def wait_workers(self) -> None:
        """关闭时等待图像解码及推理线程退出。"""
        self._images.wait()
        w = self._sam2_worker
        if w is not None:
            if w.isRunning():
                w.wait(600_000)
            self._sam2_worker = None
        if self._task_id is not None:
            self._platform_app.tasks.wait_task(self._task_id)

    def _sam2_clear_prompts(self) -> None:
        self._sam2_gen += 1
        self._sam2_marks.clear()
        self._sam2_remove_all_markers()
        self._sam2_preview_mask = None
        self._canvas.set_overlay(None)
        set_text(self._status_label, "已清除提示点与预览")

    def _sam2_apply_preview(self) -> None:
        if self._pending or self._read_only:
            return
        pm = self._sam2_preview_mask
        if pm is None or not np.any(pm):
            QMessageBox.information(
                self,
                tr("确定分割"),
                tr("暂无可写入的预览。"),
            )
            return
        layer = self._canvas.get_annotation_layer()
        if layer is None:
            return
        self._undo_stack.push(layer)
        self._annotation_modified = True
        layer.apply_mask(pm, is_erase=False)
        self._canvas.refresh_annotation_display()
        self._sam2_marks.clear()
        self._sam2_remove_all_markers()
        self._sam2_preview_mask = None
        self._canvas.set_overlay(None)
        set_text(self._status_label, "已写入标注")

    def _settings_key_open_dir(self) -> str:
        return "annotation_last_open_directory"

    def _settings_key_output_dir(self) -> str:
        return "annotation_last_output_directory"

    def _select_output_dir(self) -> None:
        start = str(Path.home())
        saved = QSettings().value(self._settings_key_output_dir(), None)
        if saved is not None and Path(str(saved)).is_dir():
            start = str(saved)
        elif self._output_dir and self._output_dir.is_dir():
            start = str(self._output_dir)
        d = QFileDialog.getExistingDirectory(self, tr("选择标注目录"), start)
        if d:
            self._output_dir = Path(d)
            QSettings().setValue(self._settings_key_output_dir(), str(self._output_dir.resolve()))
            set_text(self._status_label, "标注输出目录: {}", self._output_dir)

    def _open_image(self) -> None:
        start = str(Path.home())
        saved = QSettings().value(self._settings_key_open_dir(), None)
        if saved is not None and Path(str(saved)).is_dir():
            start = str(saved)
        elif self._current_image_path and self._current_image_path.parent.is_dir():
            start = str(self._current_image_path.parent)
        path, _ = QFileDialog.getOpenFileName(
            self,
            tr("选择图像"),
            start,
            tr("图像 (") + " ".join(f"*{e}" for e in IMAGE_EXTENSIONS) + ")",
        )
        if path:
            self._request_file(Path(path))

    def _request_file(self, path):
        self._load_image_at_path(path, background=True)

    def _request_sample(self, dataset_id, sample_id):
        if self._current_sample and self._current_sample[0] == dataset_id:
            previous = self._current_sample[1]
            if self._dataset_panel.relative_sample_id(1) == previous:
                self._direction = -1
            elif self._dataset_panel.relative_sample_id(-1) == previous:
                self._direction = 1
        self._on_dataset_sample_selected(dataset_id, sample_id, background=True)

    def _on_dataset_sample_selected(self, dataset_id, sample_id, *, background=False):
        ref = (dataset_id, sample_id)
        if not self._load_image_at_path(None, ref, background=background):
            self._restore_selection()

    def _restore_selection(self):
        panel = self._dataset_panel
        if panel is None:
            return
        if self._current_sample and panel.dataset() and panel.dataset().id == self._current_sample[0]:
            panel.select_sample(self._current_sample[1], emit=False)
        else:
            panel.clear_selection()

    def _cancel_dataset_request(self, dataset_id):
        if self._pending and self._pending[1] and self._pending[1][0] != dataset_id:
            self._images.cancel()
            self._finish_request()

    def _finish_request(self):
        if self._pending:
            self._status_label.setText(self._pending[2])
            self._pending = None
            self._canvas.viewport().setEnabled(True)

    def _load_image_at_path(self, path, sample_ref=None, *, background=False) -> bool:
        """Interactive opens are queued. Direct callers may request a synchronous result."""
        self._images.cancel()
        same = sample_ref == self._current_sample and (sample_ref is not None or path == self._current_image_path)
        if same and not self._read_only:
            self._finish_request()
            return True
        if not self._pending and self._current_image_path is not None and not self._ask_save_before_switch():
            return False
        args = (path, sample_ref, list(self._local_classes), self._output_dir)
        if background:
            # The old frame stays visible until its replacement is complete. Never
            # allow a stroke or a save to land on the previous sample meanwhile.
            status = self._pending[2] if self._pending else self._status_label.text()
            self._pending = (path, sample_ref, status)
            self._canvas.viewport().setEnabled(False)
            set_text(self._status_label, "正在加载图像…")
            self._images.request(self._reader.read, *args)
            return True
        self._finish_request()
        try:
            frame = self._reader.read(*args)
        except Exception as exc:
            self._image_failed(str(exc))
            return False
        self._show_image(frame)
        return True

    def _image_failed(self, error):
        self._finish_request()
        self._restore_selection()
        QMessageBox.warning(self, tr("打开失败"), error)

    def _show_image(self, frame):
        interactive = self._pending is not None
        self._finish_request()
        self._sam2_reset_on_new_image()
        self._current_image_path = frame.path
        self._current_sample = frame.sample_ref
        self._folder_tile = frame.folder_tile
        if frame.sample_ref is None:
            if self._dataset_panel is not None:
                self._dataset_panel.clear_selection()
            QSettings().setValue(self._settings_key_open_dir(), str(frame.path.parent))
        self._undo_stack.clear()
        rgb = frame.rgb
        h, w = rgb.shape[:2]
        # CanvasView retains the backing array as the original for fill and SAM.
        qimg = QImage(rgb.data, w, h, rgb.strides[0], QImage.Format.Format_RGB888)
        self._canvas.set_image(qimg, rgb)
        status = frame.name
        if frame.size_mismatch:
            frame.error = tr("掩码尺寸与原图不一致，未加载；请在「数据集」页校验")
        if frame.unknown:
            frame.classes += [LabelClass(i, tr("未定义"), (255, 0, 255)) for i in frame.unknown]
            status += tr("　⚠ 掩码含未定义类别，请先校验数据集。")
        if frame.instance:
            status += "  " + tr("实例分割标注仅供预览。")
        try:
            self._set_classes(frame.classes, frame.index)
        except ValueError as exc:
            self._set_classes([])
            frame.error = str(exc)
        if frame.error:
            frame.read_only = True
            status = tr("{}　⚠ 掩码读取失败: {}", status, frame.error)
        self._set_read_only(frame.read_only)
        self._annotation_modified = False
        self._canvas.set_brush_size(self._brush_spin.value())
        self._status_label.setText(status)
        self._apply_dataset_display()
        self._canvas.set_annotation_visible(True)
        if interactive:
            self._prefetch(frame)

    def _prefetch(self, frame):
        if frame.sample_ref:
            panel = self._dataset_panel
            if panel.selected_sample_id() != frame.sample_ref[1]:
                return
            ids = (panel.relative_sample_id(d) for d in (self._direction, -self._direction))
            targets = [(frame.sample_ref[0], sid) for sid in ids if sid]
        else:
            # Build the directory index in the background, including on first open.
            targets = self._reader.nearby_files(frame.path, self._direction)
        self._images.prefetch(self._reader.prefetch, self._reader.plan_prefetch(targets))

    def _apply_dataset_display(self, _mode: str | None = None) -> None:
        if self._current_sample is not None and self._dataset_panel is not None:
            self._canvas.set_black_background(self._dataset_panel.display_mode() == "mask")
            self._canvas.set_annotation_visible(True)

    def _undo(self) -> None:
        layer = self._canvas.get_annotation_layer()
        if self._pending or self._read_only or layer is None or not self._undo_stack.can_undo():
            return
        prev = self._undo_stack.undo(layer)
        if prev is not None:
            if prev.class_colors != layer.class_colors:
                prev.set_classes(layer.class_colors)
            self._canvas.set_annotation_layer(prev)
            self._select_class()
            self._annotation_modified = True
            self._canvas.scene().update()
            set_text(self._status_label, "已撤销")

    def _has_unsaved_annotation(self) -> bool:
        """当前图像是否有未保存的修改（仅当用户实际编辑过标注时为 True，仅加载已有 mask 未改不算）。"""
        if self._current_image_path is None or not self._annotation_modified:
            return False
        return self._canvas.get_annotation_layer() is not None

    def _ask_save_before_switch(self) -> bool:
        """切换图片前若存在未保存标注则提示。返回 True 表示可以继续切换，False 表示取消切换。"""
        if not self._has_unsaved_annotation():
            return True
        if self._auto_save_on_switch and not self._read_only:
            return self._save_mask()
        dlg = QDialog(self)
        dlg.setWindowTitle("未保存的标注")
        layout = QVBoxLayout(dlg)
        layout.addWidget(QLabel("当前图像有未保存的标注，是否保存？"))
        auto_save_cb = QCheckBox("本次会话切图时自动保存")
        auto_save_cb.setChecked(False)
        layout.addWidget(auto_save_cb)
        btns = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Yes | QDialogButtonBox.StandardButton.No | QDialogButtonBox.StandardButton.Cancel,
        )
        result_holder: list = []

        def on_yes():
            self._auto_save_on_switch = auto_save_cb.isChecked()
            result_holder.append(self._save_mask())
            dlg.accept()

        def on_no():
            self._auto_save_on_switch = auto_save_cb.isChecked()
            result_holder.append(True)
            dlg.accept()

        def on_cancel():
            result_holder.append(False)
            dlg.reject()

        yes_btn = btns.button(QDialogButtonBox.StandardButton.Yes)
        no_btn = btns.button(QDialogButtonBox.StandardButton.No)
        cancel_btn = btns.button(QDialogButtonBox.StandardButton.Cancel)
        yes_btn.clicked.connect(on_yes)
        no_btn.clicked.connect(on_no)
        cancel_btn.clicked.connect(on_cancel)
        layout.addWidget(btns)
        translate_ui(dlg)
        dlg.exec()
        if not result_holder:
            return False
        return result_holder[0]

    def _save_mask(self) -> bool:
        if self._pending:
            return False
        layer = self._canvas.get_annotation_layer()
        if layer is None:
            QMessageBox.information(self, tr("保存掩码"), tr("请先打开一张图像并标注。"))
            return False
        if self._read_only or not self._classes:
            QMessageBox.warning(self, tr("保存失败"), tr("当前样本只读或没有可用的前景类别。"))
            return False
        if self._current_sample is not None or self._folder_tile is not None:
            return self._save_to_dataset(layer.get_class_mask())

        directory = self._output_dir or self._last_save_dir
        default_path = None
        if self._current_image_path is not None:
            stem = self._current_image_path.stem.removesuffix("_mask")
            default_path = self._current_image_path.parent / f"{stem}{MASK_SUFFIX}.png"
        if directory and directory.is_dir() and default_path:
            path = directory / default_path.name
        else:
            start = str(default_path or QSettings().value("last_dir/annotation_save_mask", str(Path.home())))
            filename, _ = QFileDialog.getSaveFileName(self, tr("保存掩码"), start, "PNG (*.png)")
            if not filename:
                return False
            path = Path(filename)
            QSettings().setValue("last_dir/annotation_save_mask", str(path.parent))
        try:
            index = layer.get_class_mask()
            class_mask.write_mask(path, index, self._classes)
        except Exception as exc:
            QMessageBox.warning(self, tr("保存失败"), str(exc))
            return False
        self._annotation_modified = False
        self._last_save_dir = path.parent
        set_text(self._status_label, "已保存: {}", path.name)
        if self._platform_app is not None:
            from ..statistics.sources import publish_mask
            publish_mask(self._platform_app.statistics, "数据标注", path, index)
        return True

    def _annotation_dataset(self):
        if self._folder_tile:
            root, sample_id = self._folder_tile
            return DatasetStore(root.parent).load_from_path(root), sample_id
        dataset_id, sample_id = self._current_sample
        return self._platform_app.datasets.store.load(dataset_id), sample_id

    def _notify_annotation_saved(self, ds):
        if self._platform_app and ds.path.parent.resolve() == self._platform_app.datasets.root.resolve():
            self._platform_app.datasets.notify_changed(ds.id)

    def _save_to_dataset(self, index: np.ndarray) -> bool:
        try:
            ds, sample_id = self._annotation_dataset()
            sample = ds.save_semantic_annotation(sample_id, index)
        except DatasetProtectedError as exc:
            QMessageBox.warning(self, tr("已保护，未保存"), str(exc))
            return False
        except Exception as exc:
            QMessageBox.warning(self, tr("保存失败"), str(exc))
            return False
        self._annotation_modified = False
        set_text(self._status_label, "已保存到数据集「{}」: {}", ds.name, sample.mask)
        if self._platform_app is not None:
            from ..statistics.sources import publish_mask
            publish_mask(self._platform_app.statistics, "数据标注", f"{ds.name}/{sample.mask}", index)
        self._notify_annotation_saved(ds)
        return True

    def _on_brush_shape_changed(self, shape: BrushShape) -> None:
        self._canvas.set_brush_shape(shape)
        if shape == BrushShape.CIRCLE:
            self._brush_circle_btn.setChecked(True)
        else:
            self._brush_square_btn.setChecked(True)

    def _on_annotation_opacity_changed(self, value: int) -> None:
        self._canvas.set_annotation_opacity(value / 100.0)

    def _on_show_mask_toggled(self, checked: bool) -> None:
        self._canvas.set_annotation_visible(checked)

    def _on_annotation_visibility_changed(self, visible: bool) -> None:
        self._show_mask_check.blockSignals(True)
        self._show_mask_check.setChecked(visible)
        self._show_mask_check.blockSignals(False)

    def _get_workdir_image_list(self) -> list:
        root = self._workdir_panel.get_root_path() if self._workdir_panel else None
        if root is None or not root.is_dir():
            return []
        exts = {e.lower() for e in IMAGE_EXTENSIONS}
        return sorted(
            [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in exts],
            key=lambda x: (str(x).lower(), x.name),
        )

    def _go_relative(self, delta):
        self._direction = delta
        if self._pending:
            path, ref, _ = self._pending
        else:
            path, ref = self._current_image_path, self._current_sample
        if ref is not None and self._dataset_panel is not None:
            self._dataset_panel.select_relative(delta)
        elif path:
            try:
                neighbours = self._reader.neighbours(path, delta)
            except OSError:
                return
            if neighbours and neighbours[0]:
                self._request_file(neighbours[0])

    def _go_prev_image(self) -> None:
        self._go_relative(-1)

    def _go_next_image(self) -> None:
        self._go_relative(1)

    def _on_brush_size_changed(self, value: int) -> None:
        self._canvas.set_brush_size(value)

    def _on_canvas_brush_size_changed(self, value: int) -> None:
        self._brush_spin.blockSignals(True)
        self._brush_spin.setValue(value)
        self._brush_spin.blockSignals(False)

    def _sync_tool_options_page(self, btn=None) -> None:
        """左侧工具切换时，更新画布上方「工具选项」面板。"""
        if btn is None:
            btn = self._tool_group.checkedButton()
        if btn is self._brush_btn or btn is self._erase_btn:
            self._tool_options_stack.setCurrentIndex(0)
        elif btn is self._pointer_btn or btn is self._fill_btn:
            self._tool_options_stack.setCurrentIndex(1)
        elif btn is self._otsu_fill_btn:
            self._tool_options_stack.setCurrentIndex(2)
        elif btn is self._region_grow_btn:
            self._tool_options_stack.setCurrentIndex(3)
        elif btn is self._sam2_btn:
            self._tool_options_stack.setCurrentIndex(4)
        # 工具选项独占第二行。非 SAM2 压成单行；SAM2 为两行控件，另留横向滚动条高度
        if btn is self._sam2_btn:
            self._tool_options_stack.setMinimumHeight(58)
            self._tool_options_stack.setMaximumHeight(74)
        else:
            self._tool_options_stack.setMinimumHeight(0)
            self._tool_options_stack.setMaximumHeight(28)
        self._top_bar.updateGeometry()

    def _on_tool_changed(self, btn) -> None:
        self._sync_tool_options_page(btn)
        self._canvas.set_pointer_mode(btn is self._pointer_btn)
        is_sam2 = btn is self._sam2_btn
        self._canvas.set_sam2_mode(is_sam2)
        for it in self._sam2_marker_items:
            it.setVisible(is_sam2)
        if is_sam2:
            self._canvas.set_erase(False)
            self._canvas.set_fill(False)
            self._canvas.set_otsu_fill(False)
            self._canvas.set_region_grow_fill(False)
            self._canvas.set_sam2_positive_point(self._sam2_pos_btn.isChecked())
            self._canvas.set_sam2_point_radius(self._sam2_point_radius_spin.value())
            if self._sam2_preview_mask is not None:
                self._sam2_show_overlay(self._sam2_preview_mask)
        else:
            self._canvas.set_erase(btn is self._erase_btn)
            self._canvas.set_fill(btn is self._fill_btn)
            self._canvas.set_otsu_fill(btn is self._otsu_fill_btn)
            self._canvas.set_region_grow_fill(btn is self._region_grow_btn)
            self._canvas.set_overlay(None)

    def _on_region_grow_tolerance_changed(self, value: int) -> None:
        self._canvas.set_region_grow_tolerance(value)
        self._region_grow_label.setText(str(value))

    def _on_otsu_threshold_changed(self, value: int) -> None:
        self._canvas.set_otsu_threshold(value)
        self._otsu_threshold_label.setText(str(value))

    def _on_otsu_auto_clicked(self) -> None:
        """根据当前底图计算大津阈值并更新滑块与画布。"""
        base = self._canvas.get_base_image_np()
        if base is None or base.size == 0:
            QMessageBox.information(
                self,
                tr("取大津"),
                tr("请先打开一张图像。"),
            )
            return
        th = get_facade().compute_otsu_threshold(base)
        self._otsu_threshold_slider.blockSignals(True)
        self._otsu_threshold_slider.setValue(th)
        self._otsu_threshold_slider.blockSignals(False)
        self._otsu_threshold_label.setText(str(th))
        self._canvas.set_otsu_threshold(th)

    def _run_preprocessing(self) -> None:
        """切分原图目录或已有语义数据集，写入单独的切块数据集。"""
        if self._task_id is not None:
            return
        start = str(Path.home())
        work_root = self._workdir_panel.get_root_path() if self._workdir_panel else None
        if work_root is not None and work_root.is_dir():
            start = str(work_root)
        elif self._output_dir and self._output_dir.is_dir():
            start = str(self._output_dir)
        elif self._tiles_base_dir and self._tiles_base_dir.is_dir():
            start = str(self._tiles_base_dir)
        saved_src = QSettings().value("last_dir/annotation_tiles_source", None)
        if saved_src and Path(str(saved_src)).is_dir():
            start = str(saved_src)
        source_dir = QFileDialog.getExistingDirectory(
            self,
            tr("选择原图目录或数据集目录"),
            start,
        )
        if not source_dir:
            return
        source_dir = Path(source_dir)
        QSettings().setValue("last_dir/annotation_tiles_source", str(source_dir))
        service = getattr(self._platform_app, "datasets", None)
        tiles_start = str(service.root if service and service.root.is_dir() else source_dir.parent)
        saved_tiles = QSettings().value("last_dir/annotation_tiles_dir", None)
        if saved_tiles and Path(str(saved_tiles)).is_dir():
            tiles_start = str(saved_tiles)
        tiles_dir = QFileDialog.getExistingDirectory(
            self, tr("选择切块输出根目录"), tiles_start,
        )
        if not tiles_dir:
            return
        output = Path(tiles_dir)
        if (service and output.resolve() == service.root.resolve()) or any(output.iterdir()):
            name = f"{source_dir.name}_tiles"
            output = Path(tiles_dir) / name
            i = 1
            while output.exists():
                output = Path(tiles_dir) / f"{name}_{i}"
                i += 1
        QSettings().setValue("last_dir/annotation_tiles_dir", tiles_dir)
        dlg = QDialog(self)
        dlg.setWindowTitle("切块参数")
        form = QFormLayout(dlg)
        destination = QLabel(output.as_posix())
        destination.setTextFormat(Qt.TextFormat.PlainText)
        destination.setWordWrap(True)
        form.addRow("输出目录:", destination)
        tile_spin = QSpinBox()
        tile_spin.setRange(64, 2048)
        tile_spin.setValue(DEFAULT_TILE_SIZE)
        tile_spin.setSingleStep(128)
        form.addRow("切块大小 (像素):", tile_spin)
        ratio_spin = QDoubleSpinBox()
        ratio_spin.setRange(0.0, 1.0)
        ratio_spin.setValue(DEFAULT_MIN_FOREGROUND_RATIO)
        ratio_spin.setSingleStep(0.01)
        ratio_spin.setDecimals(4)
        form.addRow("前景比例阈值 (低于则排除):", ratio_spin)
        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        btns.accepted.connect(dlg.accept)
        btns.rejected.connect(dlg.reject)
        form.addRow(btns)
        translate_ui(dlg)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        self._tiles_base_dir = output
        tile_size = tile_spin.value()
        min_ratio = ratio_spin.value()
        self._start_tool_task(
            "annotation.tile_directory",
            {
                "annotated_dir": str(source_dir),
                "tiles_base_dir": str(self._tiles_base_dir),
                "tile_size": tile_size,
                "min_foreground_ratio": min_ratio,
            },
            "tile",
        )

    def _run_reassemble(self) -> None:
        """从切块目录按 meta.json 拼接还原整图与 mask。"""
        if self._task_id is not None:
            return
        start = str(self._tiles_base_dir) if self._tiles_base_dir and self._tiles_base_dir.is_dir() else str(Path.home())
        saved = QSettings().value("last_dir/annotation_reassemble_dir", None)
        if saved and Path(str(saved)).is_dir():
            start = str(saved)
        tile_dir = QFileDialog.getExistingDirectory(self, tr("选择切块目录"), start)
        if not tile_dir:
            return
        tile_dir = Path(tile_dir)
        QSettings().setValue("last_dir/annotation_reassemble_dir", str(tile_dir))
        if not (tile_dir / "meta.json").exists():
            QMessageBox.warning(self, tr("错误"), tr("该目录下无 meta.json"))
            return
        try:
            sources = _facade.tile_sources(tile_dir)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, tr("错误"), str(exc))
            return
        source = sources[0] if sources else None
        if len(sources) > 1:
            source, ok = QInputDialog.getItem(
                self, tr("拼接还原"), tr("选择要还原的原图"), sources, 0, False,
            )
            if not ok:
                return
        save_start = str(QSettings().value("last_dir/annotation_reassemble_save", str(Path.home())))
        if source:
            save_start = str(Path(save_start) / f"{Path(source).name}_restored.png")
        out_path, _ = QFileDialog.getSaveFileName(self, tr("保存还原后的图像"), save_start, "PNG (*.png)")
        if not out_path:
            return
        out_path = Path(out_path)
        QSettings().setValue("last_dir/annotation_reassemble_save", str(out_path.parent))
        self._start_tool_task(
            "annotation.reassemble_tiles",
            {
                "tile_dir": str(tile_dir),
                **({"source": source} if source else {}),
                "output_image_path": str(out_path),
                "output_mask_path": str(out_path.parent / (out_path.stem + MASK_SUFFIX + ".png")),
            },
            "reassemble",
        )

    def _start_tool_task(self, tool_id: str, inputs: dict, kind: str) -> None:
        self._task_kind = kind
        self._tile_btn.setEnabled(False)
        self._reassemble_btn.setEnabled(False)
        self._task_id = self._platform_app.tasks.run_tool(tool_id, inputs)

    def _on_task_state_changed(self, state) -> None:
        if state.id != self._task_id or state.status not in ("success", "failed", "cancelled"):
            return
        kind = self._task_kind
        self._task_id = None
        self._task_kind = None
        self._tile_btn.setEnabled(True)
        self._reassemble_btn.setEnabled(True)
        if state.status != "success":
            QMessageBox.critical(self, tr("任务失败"), state.error or state.message)
        elif kind == "tile":
            count = state.result.metrics["image_count"]
            if count:
                QSettings().setValue("last_dir/annotation_reassemble_dir", str(self._tiles_base_dir))
                service = getattr(self._platform_app, "datasets", None)
                if service and self._tiles_base_dir.parent.resolve() == service.root.resolve():
                    service.notify_changed(self._tiles_base_dir.name)
                QMessageBox.information(self, tr("完成"), tr("已对 {} 张图执行切块，结果写入: {}", count, self._tiles_base_dir))
            else:
                QMessageBox.warning(self, tr("切块"), tr("源目录中未找到可切块的图像。"))
        else:
            artifact_paths = [str(item.path) for item in state.result.artifacts]
            QMessageBox.information(self, tr("完成"), tr("已保存: ") + tr(" 与 ").join(artifact_paths))
