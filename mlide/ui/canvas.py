"""Image canvas: zoom/pan, draw boxes & polygons, select/move/resize, suggestions."""
from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (QBrush, QColor, QCursor, QFont, QImage, QPainter, QPen, QPolygonF)
from PySide6.QtWidgets import QWidget

from ..model import Annotation, ImageEntry
from . import style

HANDLE = 5          # px radius of handles (view space)


class Canvas(QWidget):
    beforeChange = Signal()          # about to mutate annotations (push undo)
    changed = Signal()               # annotations mutated
    selectionChanged = Signal(object)
    cursorMoved = Signal(float, float)
    zoomChanged = Signal(float)
    smartBox = Signal(float, float, float, float)
    samPoints = Signal(object)         # список (x, y, метка) для SAM
    hint = Signal(str)                 # подсказка для строки состояния (следующий шаг инструмента)

    def __init__(self, project_getter, parent=None):
        super().__init__(parent)
        self.get_project = project_getter
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMinimumSize(300, 300)
        self.image: QImage | None = None
        self.entry: ImageEntry | None = None
        self.tool = "select"                 # select | box | poly | smart
        self.cur_class = 0
        self.scale = 1.0
        self.off = QPointF(0, 0)
        self.selected: str | None = None
        self.show_labels = True
        self.show_fill = True
        self._mouse = QPointF()
        self._pan = None
        self._space = False
        self._drag = None                    # dict describing active drag
        self._poly: list[list[float]] = []   # in-progress polygon (image coords)
        self._pending_undo = False
        self._sam_pts: list = []
        self._sam_poly: list | None = None
        self._sam_extra: list = []         # дополнительные части маски (отдельные полигоны)
        self._obb: dict | None = None        # повёрнутая рамка в процессе: stage 1 - ось, stage 2 - ширина
        self._pose_box: tuple | None = None  # поза в процессе: рамка нарисована, ставим точки
        self._pose_kps: list = []
        self._fitted = True
        self._co = None                      # метка «последнее действие - сдвиг/поворот клавишей»: серия автоповтора = один шаг отмены
        self.beforeChange.connect(self._reset_co)

    def _reset_co(self):
        self._co = None

    # ------------------------------------------------------------------ public
    def set_entry(self, entry: ImageEntry | None, image: QImage | None):
        if self._drag and self._drag.get("dirty"):          # перетаскивание оборвано сменой кадра: изменение уже в данных
            try:
                self.get_project().dirty = True
            except Exception:  # noqa
                pass
        self._co = None
        self.entry, self.image = entry, image
        self.selected = None
        self._poly = []
        self._drag = None
        self._obb = None
        self._pose_box, self._pose_kps = None, []
        self.cancel_sam()
        self.fit()
        self.selectionChanged.emit(None)

    def fit(self):
        if not self.image:
            self.update()
            return
        self._fitted = True
        iw, ih = self.image.width(), self.image.height()
        self.scale = max(0.01, min(self.width() / iw, self.height() / ih) * 0.97)
        self.off = QPointF((self.width() - iw * self.scale) / 2, (self.height() - ih * self.scale) / 2)
        self.zoomChanged.emit(self.scale)
        self.update()

    def zoom_to(self, s, anchor=None):
        anchor = anchor or QPointF(self.width() / 2, self.height() / 2)
        s = min(max(s, 0.02), 64)
        self._fitted = False
        ip = self.to_img(anchor)
        self.scale = s
        self.off = QPointF(anchor.x() - ip.x() * s, anchor.y() - ip.y() * s)
        self.zoomChanged.emit(self.scale)
        self.update()

    def select(self, ann_id):
        if self.selected != ann_id:
            self.selected = ann_id
            self.selectionChanged.emit(ann_id)
        self.update()

    def selected_ann(self) -> Annotation | None:
        if not self.entry or not self.selected:
            return None
        return next((a for a in self.entry.anns if a.id == self.selected), None)

    def delete_selected(self):
        a = self.selected_ann()
        if a:
            self.beforeChange.emit()
            self.entry.anns.remove(a)
            self.select(None)
            self.changed.emit()
        elif self.entry is not None and self.entry.tag is not None:      # класс кадра (классификация) тоже можно убрать
            self.beforeChange.emit()
            self.entry.tag = None
            self.changed.emit()

    def cancel_poly(self):
        self._poly = []
        self._obb = None
        self._pose_box, self._pose_kps = None, []
        self.cancel_sam()
        self.update()

    def cancel_sam(self):
        self._sam_pts = []
        self._sam_poly = None
        self._sam_extra = []
        self.update()

    def set_sam_preview(self, poly, extra=None):
        self._sam_poly = poly
        self._sam_extra = list(extra or []) if poly else []
        self.update()

    def accept_sam(self, as_box=False):
        if not self._sam_poly or not self.entry:
            return False
        if as_box:
            allp = list(self._sam_poly) + [q for ex in self._sam_extra for q in ex]
            xs = [p[0] for p in allp]
            ys = [p[1] for p in allp]
            ann = Annotation(self.cur_class, "box", [[min(xs), min(ys)], [max(xs), max(ys)]])
        else:
            ann = Annotation(self.cur_class, "poly", [list(p) for p in self._sam_poly])
        self.beforeChange.emit()
        self.entry.anns.append(ann)
        if not as_box:                                    # остальные крупные части объекта - отдельными полигонами
            for ex in self._sam_extra:
                self.entry.anns.append(Annotation(self.cur_class, "poly", [list(p) for p in ex]))
        self.selected = ann.id
        self.selectionChanged.emit(ann.id)
        self._sam_pts, self._sam_poly, self._sam_extra = [], None, []
        self.changed.emit()
        self.update()
        return True

    # ------------------------------------------------------------------ coords
    def to_img(self, p: QPointF) -> QPointF:
        return QPointF((p.x() - self.off.x()) / self.scale, (p.y() - self.off.y()) / self.scale)

    def to_view(self, x, y) -> QPointF:
        return QPointF(x * self.scale + self.off.x(), y * self.scale + self.off.y())

    def _clamp(self, p: QPointF) -> QPointF:
        return QPointF(min(max(p.x(), 0), self.image.width()), min(max(p.y(), 0), self.image.height()))

    @staticmethod
    def _ann_points(a: Annotation):
        """Все точки объекта, которые должны лежать в кадре: вершины и видимые ключевые точки."""
        pts = list(a.pts)
        pts += [k for k in (a.kps or []) if k[2] > 0]
        return pts

    def _clamp_shift(self, a: Annotation, dx, dy):
        """Сдвиг (dx, dy), урезанный так, чтобы все точки объекта (включая ключевые) остались в [0,W]x[0,H]."""
        pts = self._ann_points(a)
        W, H = self.image.width(), self.image.height()
        xs = [q[0] for q in pts]
        ys = [q[1] for q in pts]
        lo_x, hi_x = -min(xs), W - max(xs)
        lo_y, hi_y = -min(ys), H - max(ys)
        if lo_x > hi_x:                       # объект уже шире кадра: не двигаем по этой оси
            lo_x = hi_x = 0.0
        if lo_y > hi_y:
            lo_y = hi_y = 0.0
        return max(lo_x, min(hi_x, dx)), max(lo_y, min(hi_y, dy))

    def _fits(self, pts, eps=1e-6) -> bool:
        W, H = self.image.width(), self.image.height()
        return all(-eps <= q[0] <= W + eps and -eps <= q[1] <= H + eps for q in pts)

    def _min_px(self, floor=2.0):
        """Минимальный размер нового объекта в пикселях изображения: ~4 экранных px, но не меньше floor."""
        return max(floor, 4.0 / max(self.scale, 1e-6))

    def _color(self, cls) -> QColor:
        pr = self.get_project()
        if 0 <= cls < len(pr.classes):
            return QColor(pr.classes[cls]["color"])
        return QColor("#aaaaaa")

    def _cname(self, cls) -> str:
        pr = self.get_project()
        return pr.classes[cls]["name"] if 0 <= cls < len(pr.classes) else f"#{cls}"

    # ------------------------------------------------------------------ painting
    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(style.CANVAS))
        if not self.image or not self.entry:
            p.setPen(QColor(style.MUTED))
            p.setFont(QFont("Segoe UI", 12))
            p.drawText(self.rect(), Qt.AlignCenter, "Импортируйте изображения, чтобы начать\n(Файл > Импорт изображений… или перетащите файлы сюда)")
            return
        p.setRenderHint(QPainter.SmoothPixmapTransform, self.scale < 1)
        p.save()
        p.translate(self.off)
        p.scale(self.scale, self.scale)
        p.drawImage(0, 0, self.image)
        p.restore()
        p.setRenderHint(QPainter.Antialiasing, True)

        vis = QRectF(self.rect()).adjusted(-60, -60, 60, 60)
        for a in self.entry.anns:
            if a.id != self.selected:                       # 20 тысяч объектов на кадре: вне окна и меньше пикселя не рисуем
                bx1, by1, bx2, by2 = a.bbox()
                r = QRectF(self.to_view(bx1, by1), self.to_view(bx2, by2)).normalized()
                if not r.intersects(vis) or (r.width() < 1 and r.height() < 1):
                    continue
            self._paint_ann(p, a)

        # in-progress polygon
        if self._poly:
            pts = [self.to_view(*q) for q in self._poly]
            col = self._color(self.cur_class)
            p.setPen(QPen(col, 2))
            p.drawPolyline(QPolygonF(pts))
            p.drawLine(pts[-1], self._mouse)
            p.setBrush(QBrush(col))
            for i, q in enumerate(pts):
                p.drawEllipse(q, 6 if i == 0 else 3.5, 6 if i == 0 else 3.5)

        # превью SAM: маска и точки
        if self._sam_poly:
            col = self._color(self.cur_class)
            p.setPen(QPen(col, 2))
            p.setBrush(QColor(col.red(), col.green(), col.blue(), 90))
            p.drawPolygon(QPolygonF([self.to_view(x, y) for x, y in self._sam_poly]))
            for ex in self._sam_extra:
                p.drawPolygon(QPolygonF([self.to_view(x, y) for x, y in ex]))
        for (x, y, lb) in self._sam_pts:
            q = self.to_view(x, y)
            p.setPen(QPen(QColor(255, 255, 255), 2))
            p.setBrush(QColor(60, 220, 110) if lb else QColor(240, 70, 70))
            p.drawEllipse(q, 6, 6)
        # повёрнутая рамка в процессе
        if self._obb:
            col = self._color(self.cur_class)
            a, b = self._obb["a"], self._obb["b"]
            p.setPen(QPen(col, 2, Qt.DashLine))
            if self._obb["stage"] == 1:
                p.drawLine(self.to_view(a.x(), a.y()), self.to_view(b.x(), b.y()))
            else:
                cs = self._obb_corners(a, b, self._obb.get("m", b))
                if cs:
                    p.setBrush(QColor(col.red(), col.green(), col.blue(), 40))
                    p.drawPolygon(QPolygonF([self.to_view(*c) for c in cs]))
        # поза в процессе: рамка и уже поставленные точки
        if self._pose_box:
            col = self._color(self.cur_class)
            x1, y1, x2, y2 = self._pose_box
            p.setPen(QPen(col, 2, Qt.DashLine))
            p.setBrush(QColor(col.red(), col.green(), col.blue(), 30))
            p.drawRect(QRectF(self.to_view(x1, y1), self.to_view(x2, y2)))
            self._paint_kps(p, self._pose_kps, col, True)
        # rubber band for box/smart
        if self._drag and self._drag["mode"] == "draw":
            a, b = self._drag["start"], self._drag["cur"]
            r = QRectF(self.to_view(a.x(), a.y()), self.to_view(b.x(), b.y())).normalized()
            col = self._color(self.cur_class)
            p.setPen(QPen(col, 2, Qt.DashLine))
            p.setBrush(QColor(col.red(), col.green(), col.blue(), 40))
            p.drawRect(r)

        # класс кадра (классификация)
        if self.entry is not None and (self.tool == "tag" or self.entry.tag is not None):
            pr = self.get_project()
            t = self.entry.tag
            known = t is not None and 0 <= t < len(pr.classes)
            txt = f"Класс кадра: {pr.classes[t]['name']}" if known else "Класс кадра: не задан (клавиши 1-9 или щелчок по классу справа)"
            col = self._color(t) if known else QColor(style.MUTED)
            p.setFont(QFont("Segoe UI", 11, QFont.Bold))
            tw = p.fontMetrics().horizontalAdvance(txt) + 24
            rect = QRectF(12, 12, tw, 32)
            p.setPen(Qt.NoPen)
            p.setBrush(col)
            p.drawRoundedRect(rect, 8, 8)
            p.setPen(QColor(0, 0, 0) if col.lightness() > 150 else QColor(255, 255, 255))
            p.drawText(rect, Qt.AlignCenter, txt)
        # crosshair
        if self.tool in ("box", "smart", "poly", "sam", "obb", "pose") and self.underMouse() and not self._pan:
            p.setPen(QPen(QColor(255, 255, 255, 90), 1, Qt.DotLine))
            p.drawLine(0, int(self._mouse.y()), self.width(), int(self._mouse.y()))
            p.drawLine(int(self._mouse.x()), 0, int(self._mouse.x()), self.height())

    def _paint_ann(self, p: QPainter, a: Annotation):
        col = self._color(a.cls)
        sel = a.id == self.selected
        pen = QPen(col, 3 if sel else 2)
        if a.suggested:
            pen.setStyle(Qt.DashLine)
        p.setPen(pen)
        fill_a = 70 if sel else (45 if self.show_fill else 0)
        p.setBrush(QColor(col.red(), col.green(), col.blue(), fill_a))
        vpts = [self.to_view(x, y) for x, y in a.polygon()]
        if a.kind in ("box", "pose"):
            x1, y1, x2, y2 = a.bbox()
            r = QRectF(self.to_view(x1, y1), self.to_view(x2, y2))
            p.drawRect(r)
            anchor = r.topLeft()
            if a.kind == "pose" and a.kps:
                self._paint_kps(p, a.kps, col, sel)
        else:
            p.drawPolygon(QPolygonF(vpts))
            anchor = min(vpts, key=lambda q: (q.y(), q.x()))
            if a.kind == "obb" and len(vpts) == 4:             # короткая черта от центра к середине первого ребра: куда «смотрит» рамка
                cx = sum(q.x() for q in vpts) / 4
                cy = sum(q.y() for q in vpts) / 4
                mid = QPointF((vpts[0].x() + vpts[1].x()) / 2, (vpts[0].y() + vpts[1].y()) / 2)
                p.drawLine(QPointF(cx, cy), mid)
        if self.show_labels:
            txt = self._cname(a.cls) + (f" {a.conf:.2f}" if a.conf is not None else "") + (" ?" if a.suggested else "")
            p.setFont(QFont("Segoe UI", 9))
            fm = p.fontMetrics()
            tw, th = fm.horizontalAdvance(txt) + 8, fm.height() + 2
            bg = QRectF(anchor.x(), anchor.y() - th, tw, th)
            p.fillRect(bg, col)
            p.setPen(QColor(0, 0, 0) if col.lightness() > 140 else QColor(255, 255, 255))
            p.drawText(bg, Qt.AlignCenter, txt)
        if sel:
            p.setPen(QPen(QColor(255, 255, 255), 1.5))
            p.setBrush(col)
            for q in self._handles(a):
                p.drawRect(QRectF(q.x() - HANDLE, q.y() - HANDLE, HANDLE * 2, HANDLE * 2))

    def _paint_kps(self, p: QPainter, kps, col: QColor, show_index: bool):
        """Ключевые точки: линии скелета и точки (видимая - залитая, закрытая - пустая)."""
        pr = self.get_project()
        p.save()
        p.setPen(QPen(col, 2))
        for i, j in pr.skeleton:
            if i < len(kps) and j < len(kps) and kps[i][2] > 0 and kps[j][2] > 0:
                p.drawLine(self.to_view(kps[i][0], kps[i][1]), self.to_view(kps[j][0], kps[j][1]))
        p.setFont(QFont("Segoe UI", 8))
        for i, (x, y, v) in enumerate(kps):
            if v <= 0:
                continue
            q = self.to_view(x, y)
            p.setPen(QPen(QColor(255, 255, 255), 1.5))
            p.setBrush(col if v == 2 else Qt.NoBrush)
            p.drawEllipse(q, 5, 5)
            if show_index:
                p.setPen(QColor(255, 255, 255))
                p.drawText(QPointF(q.x() + 7, q.y() - 5), str(i + 1))
        p.restore()

    def _obb_corners(self, a, b, m):
        """Углы прямоугольника: ось a->b - его средняя линия, расстояние от оси до точки m - половина ширины."""
        dx, dy = b.x() - a.x(), b.y() - a.y()
        L = math.hypot(dx, dy)
        if L < 1e-6:
            return None
        nx, ny = -dy / L, dx / L
        hw = abs((m.x() - a.x()) * nx + (m.y() - a.y()) * ny)
        if self.image is not None:              # половина ширины не должна выводить углы за кадр
            W, H = self.image.width(), self.image.height()
            for px, py in ((a.x(), a.y()), (b.x(), b.y())):
                for comp, pos, lim in ((nx, px, W), (ny, py, H)):
                    if abs(comp) > 1e-9:
                        hw = min(hw, max(0.0, min(pos, lim - pos)) / abs(comp))
        return [[a.x() + nx * hw, a.y() + ny * hw], [b.x() + nx * hw, b.y() + ny * hw],
                [b.x() - nx * hw, b.y() - ny * hw], [a.x() - nx * hw, a.y() - ny * hw]]

    # ------------------------------------------------------------------ geometry / hit testing
    def _handles(self, a: Annotation):
        if a.kind in ("box", "pose"):
            x1, y1, x2, y2 = a.bbox()
            mx, my = (x1 + x2) / 2, (y1 + y2) / 2
            order = [(x1, y1), (mx, y1), (x2, y1), (x2, my), (x2, y2), (mx, y2), (x1, y2), (x1, my)]
            hs = [self.to_view(x, y) for x, y in order]
            if a.kind == "pose" and a.kps:
                self._hmap = [i for i, k in enumerate(a.kps) if k[2] > 0]
                hs += [self.to_view(a.kps[i][0], a.kps[i][1]) for i in self._hmap]
            return hs
        return [self.to_view(x, y) for x, y in a.pts]

    def _hit_handle(self, a, pos: QPointF):
        for i, q in enumerate(self._handles(a)):
            if abs(q.x() - pos.x()) <= HANDLE + 3 and abs(q.y() - pos.y()) <= HANDLE + 3:
                return i
        return None

    def _contains(self, a: Annotation, ip: QPointF) -> bool:
        if a.kind in ("box", "pose"):
            x1, y1, x2, y2 = a.bbox()
            return x1 <= ip.x() <= x2 and y1 <= ip.y() <= y2
        px, py = ip.x(), ip.y()
        x1 = y1 = float("inf")
        x2 = y2 = float("-inf")
        for x, y in a.pts:                                  # быстрый отсев по габариту: QPolygonF строим только для попавших
            if x < x1:
                x1 = x
            if x > x2:
                x2 = x
            if y < y1:
                y1 = y
            if y > y2:
                y2 = y
        if px < x1 or px > x2 or py < y1 or py > y2:
            return False
        return QPolygonF([QPointF(x, y) for x, y in a.pts]).containsPoint(ip, Qt.OddEvenFill)

    def _area(self, a):
        x1, y1, x2, y2 = a.bbox()
        return (x2 - x1) * (y2 - y1)

    def _pick(self, ip: QPointF):
        hits = [a for a in self.entry.anns if self._contains(a, ip)]
        return min(hits, key=self._area) if hits else None

    def _edge_hit(self, a, ip):
        """index i of polygon edge (i -> i+1) near point ip, else None"""
        pts = a.pts
        tol = 6 / self.scale
        for i in range(len(pts)):
            x1, y1 = pts[i]
            x2, y2 = pts[(i + 1) % len(pts)]
            dx, dy = x2 - x1, y2 - y1
            L = dx * dx + dy * dy or 1e-9
            t = max(0, min(1, ((ip.x() - x1) * dx + (ip.y() - y1) * dy) / L))
            if math.hypot(ip.x() - (x1 + t * dx), ip.y() - (y1 + t * dy)) <= tol:
                return i, QPointF(x1 + t * dx, y1 + t * dy)
        return None

    # ------------------------------------------------------------------ mouse
    def mousePressEvent(self, e):
        self.setFocus()
        pos = e.position()
        if e.button() in (Qt.MiddleButton, Qt.RightButton) or (e.button() == Qt.LeftButton and self._space):
            self._pan = (pos, QPointF(self.off))
            self.setCursor(Qt.ClosedHandCursor)
            return
        if e.button() != Qt.LeftButton or not self.image:
            return
        ip = self._clamp(self.to_img(pos))
        if self.tool == "sam":
            lb = 0 if (e.modifiers() & Qt.ControlModifier) else 1
            self._sam_pts.append((ip.x(), ip.y(), lb))
            self.update()
            self.samPoints.emit(list(self._sam_pts))
            return
        if self.tool == "obb":
            if self._obb and self._obb["stage"] == 2:
                self._finish_obb(ip)
                return
            self._obb = {"stage": 1, "a": ip, "b": ip}
            self._drag = {"mode": "obb_axis"}
            self.hint.emit("Повёрнутая рамка: протяните линию вдоль объекта (через его середину от края до края)")
            return
        if self.tool == "pose" and self._pose_box is not None:
            self._place_kp(ip, e.modifiers())
            return
        if self.tool in ("box", "smart", "pose"):
            self._drag = {"mode": "draw", "start": ip, "cur": ip}
        elif self.tool == "poly":
            if len(self._poly) >= 3:
                f = self.to_view(*self._poly[0])
                if math.hypot(f.x() - pos.x(), f.y() - pos.y()) < 10:
                    self._finish_poly()
                    return
            self._poly.append([ip.x(), ip.y()])
            self.update()
        else:
            self._press_select(pos, ip, e.modifiers())

    def _press_select(self, pos, ip, mods):
        a = self.selected_ann()
        if a:
            h = self._hit_handle(a, pos)
            if h is not None:
                if a.kind == "poly" and (mods & Qt.AltModifier) and len(a.pts) > 3:
                    self.beforeChange.emit()
                    a.pts.pop(h)
                    self.changed.emit()
                    return
                if a.kind == "pose" and h >= 8 and (mods & Qt.AltModifier):          # Alt+щелчок по точке: видна <-> закрыта
                    self.beforeChange.emit()
                    k = a.kps[self._hmap[h - 8]]
                    k[2] = 1 if k[2] == 2 else 2
                    self.changed.emit()
                    return
                self._drag = {"mode": "handle", "idx": h, "undo": True}
                if a.kind in ("box", "pose") and h < 8:       # рамка на момент нажатия: противоположный край не «прыгает» при развороте
                    self._drag["box0"] = a.bbox()
                return
        hit = self._pick(ip)
        self.select(hit.id if hit else None)
        if hit:
            self._drag = {"mode": "move", "last": ip, "undo": True}
        self.update()

    def mouseDoubleClickEvent(self, e):
        if e.button() != Qt.LeftButton or not self.image:
            return
        if self.tool == "poly" and len(self._poly) >= 3:
            self._finish_poly()                   # Qt шлёт DoubleClick вместо 2-го нажатия: первый щелчок уже добавил вершину
        elif self.tool == "select":
            a = self.selected_ann()
            if a and a.kind == "poly":
                hit = self._edge_hit(a, self.to_img(e.position()))
                if hit:
                    self.beforeChange.emit()
                    a.pts.insert(hit[0] + 1, [hit[1].x(), hit[1].y()])
                    self.changed.emit()

    def mouseMoveEvent(self, e):
        pos = e.position()
        self._mouse = pos
        if self._pan:
            start, off0 = self._pan
            self.off = off0 + (pos - start)
            self.update()
            return
        if not self.image:
            return
        ip = self.to_img(pos)
        self.cursorMoved.emit(ip.x(), ip.y())
        if self._obb and self._obb["stage"] == 2:
            self._obb["m"] = ip
        d = self._drag
        if d:
            c = self._clamp(ip)
            if d["mode"] == "draw":
                d["cur"] = c
            elif d["mode"] == "obb_axis":
                self._obb["b"] = c
            elif d["mode"] == "move":
                a = self.selected_ann()
                if a:
                    dx, dy = c.x() - d["last"].x(), c.y() - d["last"].y()
                    dx, dy = self._clamp_shift(a, dx, dy)
                    if dx or dy:
                        self._push_undo_once(d)
                        d["dirty"] = True
                        for q in a.pts:
                            q[0] += dx
                            q[1] += dy
                        for k in (a.kps or []):
                            if k[2] > 0:
                                k[0] += dx
                                k[1] += dy
                        d["last"] = QPointF(d["last"].x() + dx, d["last"].y() + dy)
            elif d["mode"] == "handle":
                a = self.selected_ann()
                if a:
                    self._push_undo_once(d)
                    d["dirty"] = True
                    self._move_handle(a, d["idx"], c, d.get("box0"))
                    # changed не шлём на каждое движение (перестройка списков и значков): один раз при отпускании
        elif self.tool == "select":
            a = self.selected_ann()
            if a and self._hit_handle(a, pos) is not None:
                self.setCursor(Qt.CrossCursor)
            else:
                self.setCursor(Qt.SizeAllCursor if self._pick(ip) else Qt.ArrowCursor)
        elif self.tool in ("box", "smart", "poly", "sam", "obb", "pose"):
            self.setCursor(Qt.CrossCursor)
        self.update()

    def _before_key(self, token, auto_repeat):
        """Undo для клавиатурных сдвигов/поворотов: автоповтор удержанной клавиши той же природы - один шаг отмены."""
        if auto_repeat and self._co == token:
            return
        self.beforeChange.emit()
        self._co = token                      # после emit: слот _reset_co уже сработал

    def _push_undo_once(self, d):
        if d.get("undo"):
            d["undo"] = False
            self.beforeChange.emit()

    def _move_handle(self, a: Annotation, idx, c: QPointF, box0=None):
        if a.kind == "poly":
            a.pts[idx] = [c.x(), c.y()]
            return
        if a.kind == "obb":
            self._move_obb_corner(a, idx, c)
            return
        if a.kind == "pose" and idx >= 8:
            k = a.kps[self._hmap[idx - 8]]
            k[0], k[1] = c.x(), c.y()
            return
        x1, y1, x2, y2 = box0 or a.bbox()               # box0: рамка в момент нажатия - противоположные края остаются на месте
        if idx in (0, 6, 7):
            x1 = c.x()
        if idx in (2, 3, 4):
            x2 = c.x()
        if idx in (0, 1, 2):
            y1 = c.y()
        if idx in (4, 5, 6):
            y2 = c.y()
        nx1, ny1, nx2, ny2 = min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)
        if a.kind == "pose" and a.kps:
            eps = 1e-6                                   # рамка позы не должна «отрезать» видимые ключевые точки: такой шаг отклоняем
            if any(k[2] > 0 and not (nx1 - eps <= k[0] <= nx2 + eps and ny1 - eps <= k[1] <= ny2 + eps) for k in a.kps):
                self.hint.emit("Рамку позы нельзя сделать меньше её ключевых точек - сначала переместите точки")
                return
        a.pts = [[nx1, ny1], [nx2, ny2]]

    def _move_obb_corner(self, a: Annotation, idx, c: QPointF):
        """Тянем угол повёрнутой рамки: противоположный угол неподвижен, наклон сохраняется (остаётся прямоугольником)."""
        P = [list(q) for q in a.pts]
        o = P[(idx + 2) % 4]
        ux, uy = P[1][0] - P[0][0], P[1][1] - P[0][1]
        L = math.hypot(ux, uy) or 1e-9
        ux, uy = ux / L, uy / L
        vx, vy = -uy, ux
        d = (c.x() - o[0], c.y() - o[1])
        au, av = d[0] * ux + d[1] * uy, d[0] * vx + d[1] * vy
        # в осях (u, v) с началом в o: тянущийся угол = (au, av), его соседи = (au, 0) и (0, av)
        for k in range(4):
            if k == (idx + 2) % 4:
                continue
            if k == idx:
                na, nb = au, av
            else:
                rel = (P[k][0] - o[0], P[k][1] - o[1])
                a_k, b_k = rel[0] * ux + rel[1] * uy, rel[0] * vx + rel[1] * vy
                na, nb = (au, 0.0) if abs(b_k) < abs(a_k) else (0.0, av)
            P[k] = [o[0] + na * ux + nb * vx, o[1] + na * uy + nb * vy]
        if not self._fits(P):                         # соседние углы вышли за кадр: сжимаем шаг к неподвижному углу (выпуклость: подбор делением)
            if not self._fits([o]):
                return
            lo, hi = 0.0, 1.0
            for _ in range(14):
                t = (lo + hi) / 2
                Q = [[o[0] + (p[0] - o[0]) * t, o[1] + (p[1] - o[1]) * t] for p in P]
                if self._fits(Q):
                    lo = t
                else:
                    hi = t
            if lo < 1e-3:
                return
            P = [[o[0] + (p[0] - o[0]) * lo, o[1] + (p[1] - o[1]) * lo] for p in P]
        a.pts = P

    def mouseReleaseEvent(self, e):
        if self._pan:
            self._pan = None
            self.setCursor(Qt.ArrowCursor if self.tool == "select" else Qt.CrossCursor)
            return
        if e.button() != Qt.LeftButton:                    # отпускание средней/правой кнопки не должно обрывать перетаскивание левой
            return
        d, self._drag = self._drag, None
        if not d:
            return
        if d.get("dirty"):                                 # движение объекта закончено: один сигнал вместо сигнала на каждое движение мыши
            self.changed.emit()
        if d["mode"] == "obb_axis":
            a, b = self._obb["a"], self._obb["b"]
            if math.hypot(b.x() - a.x(), b.y() - a.y()) >= max(3.0, 6.0 / max(self.scale, 1e-6)):
                self._obb.update(stage=2, m=b)
                self.hint.emit("Повёрнутая рамка: подвиньте мышь, чтобы задать ширину, и щёлкните. Esc - отмена")
            else:
                self._obb = None
        elif d["mode"] == "draw":
            a, b = d["start"], d["cur"]
            x1, y1, x2, y2 = min(a.x(), b.x()), min(a.y(), b.y()), max(a.x(), b.x()), max(a.y(), b.y())
            mn = self._min_px()
            if (x2 - x1) >= mn and (y2 - y1) >= mn:
                if self.tool == "pose":
                    if not self.get_project().keypoints:
                        self.hint.emit("Сначала задайте ключевые точки: Правка -> Настроить ключевые точки…")
                        return
                    self._pose_box = (x1, y1, x2, y2)
                    self._pose_hint()
                elif self.tool == "smart":
                    self.smartBox.emit(x1, y1, x2, y2)
                else:
                    self.beforeChange.emit()
                    ann = Annotation(self.cur_class, "box", [[x1, y1], [x2, y2]])
                    self.entry.anns.append(ann)
                    self.selected = ann.id
                    self.selectionChanged.emit(ann.id)
                    self.changed.emit()
        self.update()

    @staticmethod
    def _poly_area(pts) -> float:
        return abs(sum(pts[i][0] * pts[(i + 1) % len(pts)][1] - pts[(i + 1) % len(pts)][0] * pts[i][1] for i in range(len(pts)))) / 2

    @staticmethod
    def _self_intersects(pts) -> bool:
        """Есть ли у замкнутого полигона пересекающиеся несоседние рёбра (O(n^2), поэтому только для небольших)."""
        n = len(pts)

        def ccw(a, b, c):
            return (c[1] - a[1]) * (b[0] - a[0]) - (b[1] - a[1]) * (c[0] - a[0])
        for i in range(n):
            a, b = pts[i], pts[(i + 1) % n]
            for j in range(i + 2, n):
                if i == 0 and j == n - 1:
                    continue
                c, d = pts[j], pts[(j + 1) % n]
                if ccw(a, b, c) * ccw(a, b, d) < 0 and ccw(c, d, a) * ccw(c, d, b) < 0:
                    return True
        return False

    def _finish_poly(self):
        if len(self._poly) >= 3 and self._poly_area(self._poly) < 1.0:          # три точки на одной линии: площади нет, объект бесполезен
            self.hint.emit("Полигон не создан: точки лежат на одной линии (нулевая площадь)")
            self._poly = []
            self.update()
            return
        if len(self._poly) >= 3:
            if len(self._poly) <= 300 and self._self_intersects(self._poly):
                self.hint.emit("Внимание: контур полигона пересекает сам себя - проверьте порядок точек")
            self.beforeChange.emit()
            ann = Annotation(self.cur_class, "poly", [list(q) for q in self._poly])
            self.entry.anns.append(ann)
            self.selected = ann.id
            self.selectionChanged.emit(ann.id)
            self.changed.emit()
        self._poly = []
        self.update()

    def _finish_obb(self, m):
        cs = self._obb_corners(self._obb["a"], self._obb["b"], m)
        self._obb = None
        if cs and math.hypot(cs[0][0] - cs[3][0], cs[0][1] - cs[3][1]) >= self._min_px():
            self.beforeChange.emit()
            ann = Annotation(self.cur_class, "obb", cs)
            self.entry.anns.append(ann)
            self.selected = ann.id
            self.selectionChanged.emit(ann.id)
            self.changed.emit()
        self.update()

    # ---- поза (ключевые точки)
    def _pose_hint(self):
        names = self.get_project().keypoints
        n = len(self._pose_kps)
        if n < len(names):
            self.hint.emit(f"Точка {n + 1} из {len(names)}: {names[n]} - щелчок: видна, Ctrl+щелчок: закрыта, N: пропустить, "
                           "Backspace: назад, Enter: закончить, Esc: отмена")

    def _place_kp(self, ip, mods, skip=False):
        names = self.get_project().keypoints
        self._pose_kps.append([0.0, 0.0, 0] if skip else [ip.x(), ip.y(), 1 if (mods & Qt.ControlModifier) else 2])
        if len(self._pose_kps) >= len(names):
            self._finish_pose()
        else:
            self._pose_hint()
        self.update()

    def _finish_pose(self):
        names = self.get_project().keypoints
        if self._pose_box is None:
            return
        kps = [list(k) for k in self._pose_kps][:len(names)] + [[0.0, 0.0, 0] for _ in range(max(0, len(names) - len(self._pose_kps)))]
        x1, y1, x2, y2 = self._pose_box
        for x, y, v in kps:                      # рамка должна охватывать все видимые точки
            if v > 0:
                x1, y1, x2, y2 = min(x1, x), min(y1, y), max(x2, x), max(y2, y)
        self.beforeChange.emit()
        ann = Annotation(self.cur_class, "pose", [[x1, y1], [x2, y2]], kps=kps)
        self.entry.anns.append(ann)
        self.selected = ann.id
        self.selectionChanged.emit(ann.id)
        self._pose_box, self._pose_kps = None, []
        self.changed.emit()
        self.update()

    def add_polygon(self, pts, cls=None):
        """Used by smart tool."""
        self.beforeChange.emit()
        ann = Annotation(self.cur_class if cls is None else cls, "poly", pts)
        self.entry.anns.append(ann)
        self.selected = ann.id
        self.selectionChanged.emit(ann.id)
        self.changed.emit()

    def wheelEvent(self, e):
        if not self.image:
            return
        f = 1.18 ** (e.angleDelta().y() / 120)
        self.zoom_to(self.scale * f, e.position())

    def resizeEvent(self, e):
        if self.image and self._fitted:
            self.fit()

    def keyPressEvent(self, e):
        k = e.key()
        if k == Qt.Key_Space:
            self._space = True
            self.setCursor(Qt.OpenHandCursor)
        elif k in (Qt.Key_Return, Qt.Key_Enter) and self._poly:
            self._finish_poly()
        elif k in (Qt.Key_Return, Qt.Key_Enter) and self.tool == "sam" and self._sam_poly:
            self.accept_sam(as_box=bool(e.modifiers() & Qt.ShiftModifier))
        elif k in (Qt.Key_Return, Qt.Key_Enter) and self.tool == "pose" and self._pose_box is not None:
            self._finish_pose()
        elif k == Qt.Key_N and self.tool == "pose" and self._pose_box is not None:
            self._place_kp(QPointF(), Qt.NoModifier, skip=True)
        elif k == Qt.Key_Backspace and self.tool == "pose" and self._pose_box is not None:
            if self._pose_kps:
                self._pose_kps.pop()
                self._pose_hint()
            else:
                self._pose_box = None
            self.update()
        elif k in (Qt.Key_BracketLeft, Qt.Key_BracketRight) and self.selected_ann() and self.selected_ann().kind == "obb":
            a = self.selected_ann()                 # [ и ]: повернуть выбранную рамку на 1 градус (Shift - на 5)
            ang = math.radians((5 if e.modifiers() & Qt.ShiftModifier else 1) * (-1 if k == Qt.Key_BracketLeft else 1))
            cx = sum(q[0] for q in a.pts) / 4
            cy = sum(q[1] for q in a.pts) / 4
            ca, sa = math.cos(ang), math.sin(ang)
            new = [[cx + (x - cx) * ca - (y - cy) * sa, cy + (x - cx) * sa + (y - cy) * ca] for x, y in a.pts]
            W, H = self.image.width(), self.image.height()
            sx = max(0.0, -min(q[0] for q in new)) - max(0.0, max(q[0] for q in new) - W)      # сдвиг, возвращающий углы в кадр
            sy = max(0.0, -min(q[1] for q in new)) - max(0.0, max(q[1] for q in new) - H)
            new = [[q[0] + sx, q[1] + sy] for q in new]
            if not self._fits(new):
                self.hint.emit("Рамку нельзя повернуть: она вышла бы за границы изображения")
                return
            self._before_key(("rot", a.id), e.isAutoRepeat())
            a.pts = new
            self.changed.emit()
        elif k == Qt.Key_Escape:
            self.cancel_sam()
            self._poly = []
            self._obb = None
            self._pose_box, self._pose_kps = None, []
            self._end_drag()
            self.select(None)
            self.update()
        elif k == Qt.Key_Backspace and self._poly:
            self._poly.pop()
            self.update()
        elif k == Qt.Key_Backspace and self.tool == "sam" and self._sam_pts:
            self._sam_pts.pop()
            if self._sam_pts:
                self.samPoints.emit(list(self._sam_pts))
            else:
                self._sam_poly = None
            self.update()
        elif k in (Qt.Key_Left, Qt.Key_Right, Qt.Key_Up, Qt.Key_Down) and self.selected_ann() and not e.modifiers():
            a = self.selected_ann()
            dx = {Qt.Key_Left: -1, Qt.Key_Right: 1}.get(k, 0)
            dy = {Qt.Key_Up: -1, Qt.Key_Down: 1}.get(k, 0)
            dx, dy = self._clamp_shift(a, dx, dy)                 # не выводим объект за границы кадра
            if not (dx or dy):
                return
            self._before_key(("nudge", a.id), e.isAutoRepeat())
            for q in a.pts:
                q[0] += dx
                q[1] += dy
            for kp in (a.kps or []):
                if kp[2] > 0:
                    kp[0] += dx
                    kp[1] += dy
            self.changed.emit()
        else:
            super().keyPressEvent(e)

    def _end_drag(self):
        d, self._drag = self._drag, None
        if d and d.get("dirty"):                            # объект уже изменён во время перетаскивания: сообщаем об этом один раз
            self.changed.emit()

    def _reset_input_state(self):
        self._space = False
        self._pan = None
        self._end_drag()
        self.setCursor(Qt.ArrowCursor if self.tool == "select" else Qt.CrossCursor)

    def focusOutEvent(self, e):                             # Alt-Tab посреди нажатия: не оставляем режим «рука» включённым
        self._reset_input_state()
        super().focusOutEvent(e)

    def hideEvent(self, e):
        self._reset_input_state()
        super().hideEvent(e)

    def keyReleaseEvent(self, e):
        if e.key() == Qt.Key_Space:
            self._space = False
            self.setCursor(Qt.ArrowCursor if self.tool == "select" else Qt.CrossCursor)
        super().keyReleaseEvent(e)
