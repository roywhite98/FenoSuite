"""多根 ROI 画布。坐标以原图像素为单位，右边和下边为开区间。"""
from __future__ import annotations

from dataclasses import replace

from PyQt6.QtCore import QPoint, QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QImage, QPainter, QPen, QPixmap

from plant_phenotype.gui.segmentation_preview import PreviewCanvasView
from plant_phenotype.roi import Roi


def _rect(roi: Roi) -> QRectF:
    return QRectF(roi.x1, roi.y1, roi.x2 - roi.x1, roi.y2 - roi.y1)


def _corners(rect: QRectF):
    return rect.topLeft(), rect.topRight(), rect.bottomRight(), rect.bottomLeft()


class RoiCanvas(PreviewCanvasView):
    """拖动时只画预览，松手后由页面接收信号并统一更新列表和画布。"""

    roiCreated = pyqtSignal(object)
    roiEdited = pyqtSignal(int, object)
    selectionChanged = pyqtSignal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("previewCanvas")
        self.setMinimumSize(240, 180)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setResizeAnchor(self.ViewportAnchor.AnchorViewCenter)
        # 缩放时保持视口大小不变，中键仍可通过滚动条的值平移。
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._auto_fit = True
        self._rois: list[Roi] = []
        self._selected = -1
        self._drag: tuple[QPoint, int, int | None] | None = None
        self._preview: Roi | None = None

    def set_image(self, image: QImage | None):
        self.set_rois([])
        if image is None or image.isNull():
            self.clear()
            return
        pix = QPixmap.fromImage(image)
        pix.setDevicePixelRatio(1)
        self.set_pixmap(pix)
        self._pix_item.setShapeMode(self._pix_item.ShapeMode.BoundingRectShape)
        self._pix_item.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
        self.fit_image()

    def set_rois(self, rois: list[Roi], selected: int = -1):
        self._drag = self._preview = None
        self._rois = list(rois)
        self.set_selected(selected)

    def set_selected(self, index: int):
        self._selected = index if 0 <= index < len(self._rois) else -1
        self.viewport().update()

    def fit_image(self):
        self._auto_fit = True
        if self._pix_item is not None:
            self.fitInView(self.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._auto_fit:
            self.fit_image()

    def _zoom(self, factor: float):
        if self._pix_item is None or self._drag is not None:
            return
        size = self.sceneRect().size()
        minimum = min(1, 32 / max(size.width(), size.height()))
        scale = self.transform().m11()
        if (factor < 1 and scale > minimum) or (factor > 1 and scale < 128):
            self._auto_fit = False
            self.scale(factor, factor)

    def zoom_in(self):
        self._zoom(1.25)

    def zoom_out(self):
        self._zoom(1 / 1.25)

    def wheelEvent(self, event):
        if event.angleDelta().y():
            self._zoom(1.15 if event.angleDelta().y() > 0 else 1 / 1.15)
        event.accept()

    def drawForeground(self, painter, rect):
        # 框线、角点和编号使用视口坐标，缩放大图时保持可见。
        painter.save()
        painter.resetTransform()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        font = painter.font()
        font.setBold(True)
        painter.setFont(font)
        transform = self.viewportTransform()
        selected = self._drag[1] if self._drag and self._preview else self._selected
        for i, roi in enumerate(self._rois):
            if i != selected:
                self._draw_box(painter, transform.mapRect(_rect(roi)), i, False)
        if selected >= 0:
            roi = self._preview or self._rois[selected]
            self._draw_box(painter, transform.mapRect(_rect(roi)), selected, True)
        elif self._preview:
            self._draw_box(painter, transform.mapRect(_rect(self._preview)), len(self._rois), True)
        painter.restore()

    @staticmethod
    def _draw_box(painter, rect: QRectF, index: int, selected: bool):
        ink = QColor("#14202b")
        accent = QColor("#ffd34d" if selected else "#42e4cb")
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(ink, 4))
        painter.drawRect(rect)
        painter.setPen(QPen(accent, 2))
        painter.drawRect(rect)
        painter.setPen(ink)
        painter.setBrush(accent)
        label = str(index + 1)
        metrics = painter.fontMetrics()
        badge = QRectF(rect.x() + 6, rect.y() + 6, metrics.horizontalAdvance(label) + 12, metrics.height() + 3)
        painter.drawRoundedRect(badge, 4, 4)
        painter.drawText(badge, Qt.AlignmentFlag.AlignCenter, label)
        if selected:
            for corner in _corners(rect):
                painter.drawEllipse(corner, 4, 4)

    def _hit(self, event):
        if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            return -1, None
        pos = event.position()
        if self._selected >= 0:
            rect = self.viewportTransform().mapRect(_rect(self._rois[self._selected]))
            distance, corner = min(
                ((point - pos).manhattanLength(), i) for i, point in enumerate(_corners(rect))
            )
            if distance <= 9:
                return self._selected, corner
            if rect.contains(pos):
                return self._selected, None
        point = self.mapToScene(pos.toPoint())
        for i in reversed(range(len(self._rois))):
            if _rect(self._rois[i]).contains(point):
                return i, None
        return -1, None

    def mousePressEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton or self._pix_item is None:
            super().mousePressEvent(event)
            return
        pos = event.position().toPoint()
        index, corner = self._hit(event)
        bounds = self.viewportTransform().mapRect(self.sceneRect()).adjusted(-1, -1, 1, 1)
        if index < 0 and not bounds.contains(QPointF(pos)):
            return
        if index >= 0 and index != self._selected:
            self.selectionChanged.emit(index)
        self._drag = (pos, index, corner)
        event.accept()

    def _candidate(self, pos: QPoint) -> Roi | None:
        start, index, corner = self._drag
        if (pos - start).manhattanLength() < 3:
            return None
        a, b = self.mapToScene(start), self.mapToScene(pos)
        if index >= 0:
            roi = self._rois[index]
            delta = (b - a).toPoint()
            if corner is None:
                bounds = self.sceneRect().toRect()
                dx = max(-roi.x1, min(delta.x(), bounds.width() - roi.x2))
                dy = max(-roi.y1, min(delta.y(), bounds.height() - roi.y2))
                return replace(roi, x1=roi.x1 + dx, y1=roi.y1 + dy, x2=roi.x2 + dx, y2=roi.y2 + dy)
            corners = _corners(_rect(roi))
            a, b = corners[(corner + 2) % 4], corners[corner] + QPointF(delta)
        box = QRectF(a, b).normalized().intersected(self.sceneRect())
        x1, y1 = round(box.left()), round(box.top())
        x2, y2 = round(box.right()), round(box.bottom())
        if x1 >= x2 or y1 >= y2:
            return None
        if index < 0:
            return Roi(x1, y1, x2, y2)
        return replace(roi, x1=x1, y1=y1, x2=x2, y2=y2)

    def mouseMoveEvent(self, event):
        if self._drag:
            self._preview = self._candidate(event.position().toPoint())
            self.viewport().update()
            event.accept()
            return
        super().mouseMoveEvent(event)
        index, corner = self._hit(event)
        if event.buttons() & Qt.MouseButton.MiddleButton:
            cursor = Qt.CursorShape.ClosedHandCursor
        elif corner is not None:
            cursor = Qt.CursorShape.SizeBDiagCursor if corner % 2 else Qt.CursorShape.SizeFDiagCursor
        else:
            cursor = Qt.CursorShape.SizeAllCursor if index >= 0 else Qt.CursorShape.CrossCursor
        self.viewport().setCursor(cursor)

    def mouseReleaseEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton or self._drag is None:
            super().mouseReleaseEvent(event)
            if event.button() == Qt.MouseButton.MiddleButton:
                self.viewport().setCursor(Qt.CursorShape.CrossCursor)
            return
        _, index, _ = self._drag
        candidate = self._candidate(event.position().toPoint())
        self._drag = self._preview = None
        self.viewport().update()
        if index < 0:
            if candidate:
                self.roiCreated.emit(candidate)
            else:
                self.selectionChanged.emit(-1)
        elif candidate and candidate != self._rois[index]:
            self.roiEdited.emit(index, candidate)
        event.accept()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape and self._drag:
            self._drag = self._preview = None
            self.viewport().update()
            event.accept()
            return
        super().keyPressEvent(event)
