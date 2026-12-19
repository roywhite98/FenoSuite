"""Image-coordinate vector canvas with screen-space picking and node dragging."""
from __future__ import annotations

import math

from plant_phenotype.gui.i18n import tr

from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen, QPixmap
from PyQt6.QtWidgets import QGraphicsItem, QGraphicsScene, QGraphicsView, QToolTip

from plant_phenotype.root_phenotype.facade import get_facade


class RootVectorCanvas(QGraphicsView):
    baseClicked = pyqtSignal(float, float)
    crownBaseDrawn = pyqtSignal(float, float, float)
    rootDraftChanged = pyqtSignal(object, bool)  # ordered image coordinates, guided
    rootDrawFinished = pyqtSignal()
    rootSelected = pyqtSignal(str)
    nodeSelected = pyqtSignal(str, str)
    nodeMoved = pyqtSignal(str, str, float, float)
    junctionSelected = pyqtSignal(str)
    measureLineFinished = pyqtSignal(float, float, float, float, float)  # x0, y0, x1, y1, dist_px

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        self.setBackgroundBrush(QColor("#17202d"))
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setMinimumSize(280, 240)
        self.document = None
        self.selected_root_id = None
        self.selected_node_id = None
        self.mode = "base"
        self.show_diameters = False
        self._base_item = None
        self._overlays = []
        self._marks = []
        self._edit_root = None
        self._control_pen = QPen()
        self._control_pen.setCosmetic(True)
        self._control_key = None
        self._controls = ()
        self._drag = None
        self._root_paths = {}
        self._diameter_lines = {}
        self._preview_spans = {}
        self._preview_handles = {}
        self._pan = None
        self._image_rect = QRectF(0, 0, 640, 480)
        self._junction_id = None
        self._candidate_pairs = []
        self._last_pick = None
        self._measure_line = None
        self._measure_dragging = False
        self._measure_mm_per_px = None
        self._crown_circle = None
        self._draft_points = []
        self._draft_guided = False
        self._draft_preview = QPainterPath()
        self._draft_hover = None
        self.setSceneRect(self._image_rect)

    def set_background(self, path=None, width=0, height=0):
        self.clear_root_draft()
        if self._base_item is not None:
            self.scene().removeItem(self._base_item)
            self._base_item = None
        pixmap = QPixmap(str(path)) if path else QPixmap()
        if not pixmap.isNull():
            self._base_item = self.scene().addPixmap(pixmap)
            self._base_item.setZValue(-10)
            width, height = pixmap.width(), pixmap.height()
        self._image_rect = QRectF(0, 0, max(1, width or 640), max(1, height or 480))
        self.setSceneRect(self._image_rect)
        self.fit_image()
        return not pixmap.isNull()

    def set_background_array(self, image):
        """用数组作底图。image 为 HxW 或 HxWx3。"""
        import numpy as np
        from PyQt6.QtGui import QImage

        self.clear_root_draft()
        arr = np.ascontiguousarray(image)
        if arr.ndim == 2:
            arr = np.repeat(arr[..., None], 3, axis=2)
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
            arr = np.ascontiguousarray(arr)
        h, w = arr.shape[:2]
        qimg = QImage(arr.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()
        if self._base_item is not None:
            self.scene().removeItem(self._base_item)
            self._base_item = None
        pixmap = QPixmap.fromImage(qimg)
        if not pixmap.isNull():
            self._base_item = self.scene().addPixmap(pixmap)
            self._base_item.setZValue(-10)
        self._image_rect = QRectF(0, 0, max(1, w), max(1, h))
        self.setSceneRect(self._image_rect)
        self.fit_image()
        return not pixmap.isNull()

    def fit_image(self):
        self._cancel_drag()
        self.fitInView(self._image_rect, Qt.AspectRatioMode.KeepAspectRatio)

    def set_mode(self, mode):
        if self.mode != mode:
            self.clear_root_draft()
        self._clear_crown_circle()
        self.mode = mode
        self._measure_dragging = False
        use_cross = mode in ("base", "crown", "draw", "nodes", "measure", "collar", "via", "tip")
        self.setCursor(Qt.CursorShape.CrossCursor if use_cross else Qt.CursorShape.ArrowCursor)
        self._redraw()

    def _draft_changed(self):
        if not self._draft_points:
            self._draft_guided = False
        self._draft_hover = None
        self._draft_preview = QPainterPath()
        self.viewport().update()
        self.rootDraftChanged.emit(self._draft_points.copy(), self._draft_guided)

    def clear_root_draft(self):
        if self._draft_points:
            self._draft_points.clear()
            self._draft_changed()

    def pop_root_point(self):
        if not self._draft_points:
            return False
        self._draft_points.pop()
        self._draft_changed()
        return True

    def set_root_preview(self, points):
        """Cache the guided centerline separately from the user's sparse points."""
        if not self._draft_guided or len(self._draft_points) < 2:
            return
        path = QPainterPath()
        if points is not None:
            for i, point in enumerate(points):
                (path.lineTo if i else path.moveTo)(*point)
        self._draft_preview = path
        self.viewport().update()

    def _add_root_point(self, event, point):
        guided = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        if self._draft_points and guided != self._draft_guided:
            text = (tr("按住 Shift 单击添加提示点，或按 Esc 取消。") if self._draft_guided
                    else tr("松开 Shift 单击添加节点，或按 Esc 取消。"))
            QToolTip.showText(event.globalPosition().toPoint(), text, self.viewport())
            return
        xy = (min(point.x(), self._image_rect.width() - 1), min(point.y(), self._image_rect.height() - 1))
        if self._draft_points and math.dist(xy, self._draft_points[-1]) * self._scale() < 2:
            return
        self._draft_guided = guided
        self._draft_points.append(xy)
        self._draft_changed()

    def _finish_root(self):
        if len(self._draft_points) >= 2:
            self.rootDrawFinished.emit()

    def _clear_crown_circle(self):
        if self._crown_circle is not None:
            self.scene().removeItem(self._crown_circle)
            self._crown_circle = None

    def _crown_radius(self, point):
        delta = point - self._crown_circle.pos()
        return min(math.hypot(delta.x(), delta.y()), max(self._image_rect.width(), self._image_rect.height()))

    def set_measure_scale(self, mm_per_pixel):
        self._measure_mm_per_px = mm_per_pixel if (mm_per_pixel is not None and mm_per_pixel > 0) else None
        if self._measure_line is not None:
            self._redraw()

    def clear_measure_line(self):
        self._measure_line = None
        self._measure_dragging = False
        self._redraw()

    def measure_line_px(self):
        if self._measure_line is None:
            return None
        x0, y0, x1, y1 = self._measure_line
        dist = math.hypot(x1 - x0, y1 - y0)
        return dist if dist > 0 else None

    def set_document(self, document):
        if document is None or self.document is not document:
            self.clear_root_draft()
        if self.document is not None and document is not None and self.document.document_id != document.document_id:
            self.selected_node_id = None
        self.document = document
        ids = {r.id for r in document.roots} if document else set()
        if self.selected_root_id not in ids:
            self.selected_root_id = None
            self.selected_node_id = None
        if document is not None and self._base_item is None:
            self._image_rect = QRectF(0, 0, max(1, document.source.width), max(1, document.source.height))
            self.setSceneRect(self._image_rect)
        self._redraw()

    def set_base_marks(self, marks):
        self._marks = marks
        self._redraw()

    def select_root(self, root_id):
        if root_id != self.selected_root_id:
            self.selected_node_id = None
        self.selected_root_id = root_id
        self._redraw()

    def select_node(self, node_id):
        if self.selected_node_id != node_id:
            self.selected_node_id = node_id
            if self._edit_root is not None:
                self.viewport().update()

    def highlight_junction(self, junction_id, pairs=None):
        self._junction_id = junction_id
        self._candidate_pairs = pairs or []
        self._redraw()
        if self.document is not None and self.mode == 'junction':
            region = next((j for j in self.document.analysis_snapshot.junctions if j.id == junction_id), None)
            if region is not None:
                self.centerOn(region.x, region.y)

    def _add(self, item):
        self._overlays.append(item)
        return item

    def _dot(self, x, y, color, radius=4, outline=None):
        item = self.scene().addEllipse(-radius, -radius, 2*radius, 2*radius,
            QPen(QColor(outline or color), 1), QColor(color))
        item.setPos(x, y)
        item.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
        item.setZValue(5)
        return self._add(item)

    def _label(self, x, y, text, color):
        item = self.scene().addSimpleText(text)
        item.setBrush(QColor(color))
        item.setPos(x, y)
        item.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
        item.setZValue(6)
        return self._add(item)

    def port_display_position(self, port):
        """Place the label outside the shared junction pixel, along its branch."""
        segment = next((s for s in self.document.analysis_snapshot.segments if s.id == port.segment_id), None)
        if segment is None or not segment.nodes:
            return QPointF(port.x, port.y)
        nodes = segment.nodes if segment.start_port == port.id else list(reversed(segment.nodes))
        target = max(28.0 / self._scale(), 2 * (port.diameter_px or 1.0))
        # Do not place a port label at a neighbouring junction on a short segment.
        length = sum(math.hypot(b.x-a.x, b.y-a.y) for a,b in zip(nodes, nodes[1:]))
        target = min(target, length * .45)
        remaining = target
        for a, b in zip(nodes, nodes[1:]):
            step = math.hypot(b.x-a.x, b.y-a.y)
            if step > 0 and remaining <= step:
                t = remaining / step
                return QPointF(a.x+t*(b.x-a.x), a.y+t*(b.y-a.y))
            remaining -= step
        return QPointF(nodes[-1].x, nodes[-1].y)

    def retranslate_data(self):
        self._redraw()

    def _redraw(self):
        for item in self._overlays:
            self.scene().removeItem(item)
        self._overlays.clear()
        self._drag = None
        self._root_paths.clear()
        self._diameter_lines.clear()
        self._preview_spans.clear()
        self._preview_handles.clear()
        self._edit_root = None
        self._control_key = None
        self._controls = ()
        doc = self.document
        if doc is not None:
            for root in doc.visible_roots():
                color = get_facade().vector_root_color(root.id, doc)
                selected = root.id == self.selected_root_id
                if self.show_diameters:
                    for i, (a, b) in enumerate(zip(root.nodes, root.nodes[1:])):
                        if a.diameter_px is not None and b.diameter_px is not None:
                            c = QColor(color)
                            c.setAlpha(50)
                            pen = QPen(c, (a.diameter_px+b.diameter_px)/2)
                            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
                            line = self._add(self.scene().addLine(a.x, a.y, b.x, b.y, pen))
                            self._diameter_lines[root.id, i] = line
                path = QPainterPath()
                if not root.nodes:
                    continue
                if selected and self.mode == "nodes":
                    self._edit_root = root
                    self._control_pen.setColor(QColor(color))
                path.moveTo(root.nodes[0].x, root.nodes[0].y)
                for node in root.nodes[1:]:
                    path.lineTo(node.x, node.y)
                order = doc.root_order(root.id)
                lateral = (doc.is_crown_trace or doc.is_dicot_trace) and root.parent_attachment is not None
                if lateral:
                    width = 3 if selected else 1.6
                else:
                    width = 5 if selected else (3.5 if doc.is_crown_trace or order == 0 else 2.5)
                pen = QPen(QColor(color), width)
                pen.setCosmetic(True)
                items = []
                if doc.is_crown_trace and not lateral:
                    outline = QPen(QColor("#14202b"), pen.widthF() + 1.5)
                    outline.setCosmetic(True)
                    items.append(self._add(self.scene().addPath(path, outline)))
                    items[-1].setZValue(1)
                    if root is not self._edit_root:
                        tip = root.nodes[-1]
                        self._dot(tip.x, tip.y, color, 5 if selected else 3, "#14202b")
                elif root.direction == "unknown" or root.review_state == "pending":
                    pen.setStyle(Qt.PenStyle.DashLine)
                items.append(self._add(self.scene().addPath(path, pen)))
                items[-1].setZValue(2)
                self._root_paths[root.id] = (path, items)
                if root is not self._edit_root and root.parent_attachment is not None and (not lateral or selected):
                    self._dot(root.nodes[0].x, root.nodes[0].y, color, 3, "#ffffff")
            if doc.is_dicot_trace:
                bridges = QPainterPath()
                axis = doc.root_by_id(doc.base_marks[0].root_id)
                for a,b in zip(axis.nodes,axis.nodes[1:]):
                    if "bridge_end" in b.tags:
                        bridges.moveTo(a.x,a.y)
                        bridges.lineTo(b.x,b.y)
                self._add(self.scene().addPath(bridges, QPen(QColor("#ffffff"),1,Qt.PenStyle.DashLine))).setZValue(3)
                fragments = QPainterPath()
                for a, b in doc.dicot.get("fragments", []):
                    fragments.moveTo(*a)
                    fragments.lineTo(*b)
                self._add(self.scene().addPath(fragments, QPen(QColor("#929ba6"), 1.8)))
                path = QPainterPath()
                for i, p in enumerate(doc.dicot.get("alternative", [])):
                    (path.lineTo if i else path.moveTo)(*p)
                pen = QPen(QColor("#ffbe32"), 2, Qt.PenStyle.DashLine)
                pen.setCosmetic(True)
                self._add(self.scene().addPath(path, pen)).setZValue(4)
                for p in doc.dicot.get("constraints", {}).get("via", []):
                    self._dot(*p, "#ffbe32", 4, "#222222")
                if axis is not self._edit_root:
                    mark = doc.base_marks[0]
                    self._dot(mark.x, mark.y, "#43e9b4", 5, "#05281b")
            shared = doc.shared_crown_edges()
            if shared:
                common = QPainterPath()
                for a, b in shared:
                    common.moveTo(*a)
                    common.lineTo(*b)
                pen = QPen(QColor("#ffffff"), 3.5)
                pen.setCosmetic(True)
                self._add(self.scene().addPath(common, pen)).setZValue(3)
            states = {d.id: d.state for d in doc.junction_decisions}
            for j in doc.analysis_snapshot.junctions:
                chosen = j.id == self._junction_id and self.mode == 'junction'
                if states.get(j.id) != "accepted" or chosen:
                    self._dot(j.x, j.y, "#ffab32", 7 if chosen else 5, "#000000")
                    self._label(j.x, j.y, " ?" if not chosen else tr(" 交汇"), "#ffab32")
            ports = {p.id: p for p in doc.analysis_snapshot.ports}
            active = next((j for j in doc.analysis_snapshot.junctions if j.id == self._junction_id), None) if self.mode == 'junction' else None
            if active is not None:
                for i, pid in enumerate(active.port_ids):
                    port = ports.get(pid)
                    if port is not None:
                        position = self.port_display_position(port)
                        self._dot(position.x(), position.y(), "#f4e988", 3)
                        self._label(position.x(), position.y(), f" {i+1}", "#f4e988")
                for i, pair in enumerate(self._candidate_pairs):
                    if len(pair) == 2 and all(p in ports for p in pair):
                        a, b = (ports[p] for p in pair)
                        pen = QPen(QColor(("#f5ff42", "#52ffff", "#ff91fc")[i % 3]), 4)
                        pen.setCosmetic(True)
                        pen.setStyle(Qt.PenStyle.DashLine)
                        pa, pb = self.port_display_position(a), self.port_display_position(b)
                        path = QPainterPath(pa)
                        path.lineTo(a.x, a.y)
                        path.lineTo(b.x, b.y)
                        path.lineTo(pb)
                        self._add(self.scene().addPath(path, pen)).setZValue(7)
        for i, mark in enumerate(self._marks):
            x = mark["x"] if isinstance(mark, dict) else mark.x
            y = mark["y"] if isinstance(mark, dict) else mark.y
            self._dot(x, y, "#43e9b4", 6, "#05281b")
            self._label(x, y, tr(" 选点{}", i + 1), "#43e9b4")
        if self._measure_line is not None:
            x0, y0, x1, y1 = self._measure_line
            halo = QPen(QColor(0, 0, 0, 190), 4)
            halo.setCosmetic(True)
            self._add(self.scene().addLine(x0, y0, x1, y1, halo)).setZValue(9)
            pen = QPen(QColor("#00e5ff"), 2)
            pen.setCosmetic(True)
            self._add(self.scene().addLine(x0, y0, x1, y1, pen)).setZValue(10)
            self._dot(x0, y0, "#00e5ff", 4, "#000000").setZValue(11)
            self._dot(x1, y1, "#00e5ff", 4, "#000000").setZValue(11)
            dist_px = math.hypot(x1 - x0, y1 - y0)
            mm_per_px = self._measure_mm_per_px
            if mm_per_px is None and self.document is not None:
                mm_per_px = self.document.source.mm_per_pixel
            if mm_per_px:
                text = f" {dist_px:.1f} px ({dist_px * mm_per_px:.2f} mm)"
            else:
                text = f" {dist_px:.1f} px"
            lbl = self._label((x0 + x1) / 2.0, (y0 + y1) / 2.0, text, "#00e5ff")
            lbl.setZValue(12)

    def _scale(self):
        return max(1e-9, abs(self.transform().m11()))

    def _control_nodes(self):
        """Paint and pick the same original samples. Only the handles depend on zoom."""
        root = self._edit_root
        if root is None:
            return ()
        scale = self._scale()
        key = (scale, self.selected_node_id)
        if key != self._control_key:
            if self.document.is_crown_trace or self.document.is_dicot_trace:
                indices = get_facade().vector_control_indices(root.nodes, scale, self.selected_node_id)
                self._controls = tuple(root.nodes[i] for i in indices)
            else:
                self._controls = root.nodes
            self._control_key = key
        return self._controls

    def _paint_root_draft(self, painter):
        # A view overlay stays out of scene exports and leaves existing roots intact.
        unit = 1 / self._scale()
        ink = QColor("#14202b")
        accent = QColor("#ffd34d" if self._draft_guided else "#00e5ff")
        path = self._draft_preview
        style = Qt.PenStyle.SolidLine
        if path.isEmpty():
            path = QPainterPath(QPointF(*self._draft_points[0]))
            for point in self._draft_points[1:]:
                path.lineTo(*point)
            if self._draft_guided:
                style = Qt.PenStyle.DashLine
        painter.save()
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(ink, 4 * unit))
        painter.drawPath(path)
        painter.setPen(QPen(accent, 2 * unit, style))
        painter.drawPath(path)
        if self._draft_hover is not None:
            painter.setPen(QPen(accent, 2 * unit, Qt.PenStyle.DashLine))
            painter.drawLine(QPointF(*self._draft_points[-1]), self._draft_hover)
        painter.setPen(QPen(ink, 1.5 * unit))
        painter.setBrush(accent)
        for point in self._draft_points:
            painter.drawEllipse(QPointF(*point), 4.5 * unit, 4.5 * unit)
        # The first hint may be halfway down the root. Mark the actual base.
        if not self._draft_guided or not self._draft_preview.isEmpty():
            base = path.elementAt(0)
            painter.setBrush(QColor("#43e9b4"))
            painter.drawEllipse(QPointF(base.x, base.y), 4.5 * unit, 4.5 * unit)
        painter.restore()

    def drawForeground(self, painter, rect):
        super().drawForeground(painter, rect)
        if self._draft_points:
            self._paint_root_draft(painter)
        if self._edit_root is None:
            return
        scale = self._scale()
        radius, margin = 4 / scale, 5 / scale
        visible = rect.adjusted(-margin, -margin, margin, margin)
        painter.save()
        painter.setPen(self._control_pen)
        painter.setBrush(Qt.GlobalColor.white)
        for node in self._control_nodes():
            x, y = self._preview_handles.get(node.id, (node.x, node.y))
            if visible.contains(x, y):
                selected = node.id == self.selected_node_id
                if selected:
                    painter.setBrush(QColor("#ffd34d"))
                painter.drawEllipse(QPointF(x, y), radius, radius)
                if selected:
                    painter.setBrush(Qt.GlobalColor.white)
        painter.restore()

    def _nearest_node(self, point):
        nodes = self._control_nodes()
        if not nodes:
            return None
        x, y = point.x(), point.y()
        node = min(nodes, key=lambda n: math.hypot(n.x-x, n.y-y))
        return node if math.hypot(node.x-x, node.y-y) * self._scale() <= 7 else None

    def _preview_drag(self, spans):
        """Update the scene paths without touching the document or its measurements."""
        for rid in self._preview_spans.keys() | spans.keys():
            original, items = self._root_paths[rid]
            path = QPainterPath(original)
            for i, x, y in spans.get(rid, ()):
                path.setElementPositionAt(i, x, y)
            for item in items:
                item.setPath(path)
            if self._diameter_lines:
                # Restore segments that left the affected span as the drag shrank.
                ranges = [s for s in (self._preview_spans.get(rid), spans.get(rid)) if s]
                for i in range(min(s[0][0] for s in ranges), max(s[-1][0] for s in ranges)):
                    line = self._diameter_lines.get((rid, i))
                    if line is not None:
                        a, b = path.elementAt(i), path.elementAt(i + 1)
                        line.setLine(a.x, a.y, b.x, b.y)
        self._preview_spans = spans
        root = self._edit_root
        self._preview_handles = {root.nodes[i].id: (x, y) for i, x, y in spans.get(root.id, ())}
        self.viewport().update()

    def _cancel_drag(self):
        if self._drag is not None:
            self._preview_drag({})
            self._drag = None

    def _drag_target(self, event):
        drag, start = self._drag
        delta = self.mapToScene(event.position().toPoint()) - start
        return (max(0, min(drag.node.x + delta.x(), self.document.source.width - 1)),
                max(0, min(drag.node.y + delta.y(), self.document.source.height - 1)))

    def pick_roots(self, point, tolerance=8):
        """Return all coincident root hits; repeated clicks cycle through them."""
        hits = []
        if self.document is None:
            return hits
        for root in self.document.visible_roots():
            closest = float("inf")
            for a, b in zip(root.nodes, root.nodes[1:]):
                dx, dy = b.x-a.x, b.y-a.y
                denom = dx*dx+dy*dy
                t = max(0.0, min(1.0, ((point.x()-a.x)*dx+(point.y()-a.y)*dy)/denom)) if denom else 0
                closest = min(closest, math.hypot(point.x()-a.x-t*dx, point.y()-a.y-t*dy))
            if closest*self._scale() <= tolerance:
                hits.append((closest, root.id))
        return [rid for _, rid in sorted(hits)]

    def mousePressEvent(self, event):
        if event.button() in (Qt.MouseButton.MiddleButton, Qt.MouseButton.RightButton):
            self._pan = event.position().toPoint()
            self._clear_draft_hover()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        if event.button() != Qt.MouseButton.LeftButton:
            super().mousePressEvent(event)
            return
        point = self.mapToScene(event.position().toPoint())
        if not self._image_rect.contains(point):
            return
        if self.mode == "draw":
            self.setFocus(Qt.FocusReason.MouseFocusReason)
            self._add_root_point(event, point)
            event.accept()
            return
        if self.mode == "crown":
            self._clear_crown_circle()
            pen = QPen(QColor("#00e5ff"), 2, Qt.PenStyle.DashLine)
            pen.setCosmetic(True)
            self._crown_circle = self.scene().addEllipse(QRectF(), pen, QColor(0, 229, 255, 35))
            self._crown_circle.setPos(point)
            self._crown_circle.setZValue(12)
            event.accept()
            return
        if self.mode == "measure":
            x = max(0.0, min(point.x(), self._image_rect.width() - 1))
            y = max(0.0, min(point.y(), self._image_rect.height() - 1))
            self._measure_line = (x, y, x, y)
            self._measure_dragging = True
            self._redraw()
            event.accept()
            return
        if self.mode in ("base", "collar", "via", "tip"):
            self.baseClicked.emit(point.x(), point.y())
            return
        if self.mode == "nodes":
            node = self._nearest_node(point)
            if node is not None:
                self.select_node(node.id)
                self.nodeSelected.emit(self.selected_root_id, node.id)
                if self._edit_root.parent_attachment and node is self._edit_root.nodes[0]:
                    return
                drag = get_facade().vector_control_drag(self.document, self.selected_root_id, node.id, self._scale())
                self._drag = (drag, point)
                event.accept()
                return
        if self.mode == "junction" and self.document is not None:
            regions = self.document.analysis_snapshot.junctions
            if regions:
                j = min(regions, key=lambda j: math.hypot(j.x-point.x(), j.y-point.y()))
                if math.hypot(j.x-point.x(), j.y-point.y())*self._scale() < 16:
                    self.junctionSelected.emit(j.id)
                    return
        hits = self.pick_roots(point)
        if hits:
            repeated = self._last_pick is not None and math.hypot(self._last_pick.x()-point.x(), self._last_pick.y()-point.y())*self._scale() < 4
            index = (hits.index(self.selected_root_id)+1) % len(hits) if repeated and self.selected_root_id in hits else 0
            self._last_pick = point
            self.select_root(hits[index])
            self.rootSelected.emit(hits[index])
        event.accept()

    def mouseDoubleClickEvent(self, event):
        if self.mode == "draw" and event.button() == Qt.MouseButton.LeftButton:
            # The first press in a double click has already supplied the last point.
            if self._image_rect.contains(self.mapToScene(event.position().toPoint())):
                self._finish_root()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def _clear_draft_hover(self):
        if self._draft_hover is not None:
            self._draft_hover = None
            self.viewport().update()

    def leaveEvent(self, event):
        self._clear_draft_hover()
        super().leaveEvent(event)

    def mouseMoveEvent(self, event):
        if self._pan is not None:
            pos = event.position().toPoint()
            delta = pos-self._pan
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value()-delta.x())
            self.verticalScrollBar().setValue(self.verticalScrollBar().value()-delta.y())
            self._pan = pos
            event.accept()
            return
        if self._draft_points and not self._draft_guided:
            point = self.mapToScene(event.position().toPoint())
            self._draft_hover = point if self._image_rect.contains(point) else None
            self.viewport().update()
        if self._crown_circle is not None:
            radius = self._crown_radius(self.mapToScene(event.position().toPoint()))
            self._crown_circle.setRect(-radius, -radius, radius * 2, radius * 2)
            event.accept()
            return
        if self._measure_dragging and self._measure_line is not None and (event.buttons() & Qt.MouseButton.LeftButton):
            point = self.mapToScene(event.position().toPoint())
            x1 = max(0.0, min(point.x(), self._image_rect.width() - 1))
            y1 = max(0.0, min(point.y(), self._image_rect.height() - 1))
            x0, y0, _, _ = self._measure_line
            self._measure_line = (x0, y0, x1, y1)
            self._redraw()
            event.accept()
            return
        if self._drag is not None and self.document is not None:
            drag, _ = self._drag
            self._preview_drag(drag.positions(*self._drag_target(event)))
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self._pan is not None:
            self._pan = None
            if self.mode == "draw":
                self.setCursor(Qt.CursorShape.CrossCursor)
            else:
                self.set_mode(self.mode)
            return
        if self.mode == "draw":
            event.accept()
            return
        if self._crown_circle is not None:
            center = self._crown_circle.pos()
            radius = self._crown_radius(self.mapToScene(event.position().toPoint()))
            self._clear_crown_circle()
            if radius >= 2:
                self.crownBaseDrawn.emit(center.x(), center.y(), radius)
            event.accept()
            return
        if self._measure_dragging:
            self._measure_dragging = False
            if self._measure_line is not None:
                point = self.mapToScene(event.position().toPoint())
                x1 = max(0.0, min(point.x(), self._image_rect.width() - 1))
                y1 = max(0.0, min(point.y(), self._image_rect.height() - 1))
                x0, y0, _, _ = self._measure_line
                self._measure_line = (x0, y0, x1, y1)
                self._redraw()
                dist = math.hypot(x1 - x0, y1 - y0)
                if dist > 0:
                    self.measureLineFinished.emit(x0, y0, x1, y1, dist)
            event.accept()
            return
        if self._drag is not None:
            drag, _ = self._drag
            x, y = self._drag_target(event)
            self._cancel_drag()
            if math.hypot(x - drag.node.x, y - drag.node.y) * drag.scale >= 2 and drag.positions(x, y):
                self.nodeMoved.emit(drag.root.id, drag.node.id, x, y)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event):
        if self.mode == "draw":
            if event.key() == Qt.Key.Key_Escape:
                self.clear_root_draft()
            elif event.key() == Qt.Key.Key_Backspace:
                self.pop_root_point()
            elif event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                if not event.isAutoRepeat():
                    self._finish_root()
            else:
                super().keyPressEvent(event)
                return
            event.accept()
            return
        if self._drag is not None and event.key() == Qt.Key.Key_Escape:
            self._cancel_drag()
            event.accept()
            return
        if self.mode == "crown" and event.key() == Qt.Key.Key_Escape:
            self._clear_crown_circle()
            event.accept()
            return
        if self.mode == "measure" and event.key() == Qt.Key.Key_Escape:
            self.clear_measure_line()
            event.accept()
            return
        super().keyPressEvent(event)

    def wheelEvent(self, event):
        if self._drag is not None:
            event.accept()
            return
        factor = 1.2 if event.angleDelta().y() > 0 else 1/1.2
        if .005 <= self._scale()*factor <= 200:
            self.scale(factor, factor)
            if self._junction_id is not None:
                self._redraw()
        event.accept()

    def export_png(self, path):
        self._clear_crown_circle()
        width, height = math.ceil(self._image_rect.width()), math.ceil(self._image_rect.height())
        if width * height > 100_000_000:
            raise ValueError(tr("图像超过 1 亿像素，请使用 SVG 导出"))
        image = QImage(width, height, QImage.Format.Format_ARGB32)
        if image.isNull():
            raise ValueError(tr("无法分配导出图像"))
        image.fill(QColor("#17202d"))
        selection = (self.selected_root_id, self.selected_node_id, self._junction_id, self._candidate_pairs, self._measure_line)
        self.selected_root_id = self.selected_node_id = self._junction_id = None
        self._candidate_pairs = []
        self._measure_line = None
        self._redraw()
        painter = QPainter(image)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            self.scene().render(painter, QRectF(0, 0, width, height), self._image_rect)
        finally:
            painter.end()
            self.selected_root_id, self.selected_node_id, self._junction_id, self._candidate_pairs, self._measure_line = selection
            self._redraw()
        if not image.save(str(path), "PNG"):
            raise ValueError(tr("PNG 保存失败"))
