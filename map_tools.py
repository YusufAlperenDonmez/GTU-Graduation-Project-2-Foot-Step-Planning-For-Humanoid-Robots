"""Labels and icons for the map editing toolbar."""

from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtGui import QIcon, QPainter, QPen, QPixmap, QPolygonF


MAP_TOOLS = (
    ("inspect", "Inspect", "Inspect the map"),
    ("wall", "Wall", "Click the map to place a wall"),
    ("low", "Low", "Click the map to place a low obstacle"),
    ("stone", "Stone", "Click the map to place a stepping stone in a gap map"),
    ("remove", "Erase", "Click an object to remove it"),
    ("start", "Start", "Click the map to set the start"),
    ("goal", "Goal", "Click the map to set the goal"),
)

ICON_LINES = {
    "inspect": (((4, 3), (4, 15), (8, 12), (11, 17), (13, 16), (10, 11), (15, 11), (4, 3)),),
    "wall": (((3, 4), (17, 4), (17, 16), (3, 16), (3, 4)),
             ((3, 10), (17, 10)), ((9, 4), (9, 10)), ((13, 10), (13, 16))),
    "low": (((3, 14), (3, 10), (17, 10), (17, 14), (3, 14)),),
    "stone": (((5, 5), (13, 4), (17, 8), (16, 14), (8, 16), (3, 12), (5, 5)),),
    "remove": (((5, 7), (6, 17), (14, 17), (15, 7)),
               ((3, 6), (17, 6)), ((8, 6), (8, 3), (12, 3), (12, 6))),
    "start": (((6, 4), (16, 10), (6, 16), (6, 4)),),
    "goal": (((4, 17), (4, 4), (16, 4), (16, 12), (4, 12)),
             ((4, 8), (16, 8)), ((8, 4), (8, 12)), ((12, 4), (12, 12))),
}


def map_tool_icon(action, color):
    pixmap = QPixmap(40, 40)
    pixmap.setDevicePixelRatio(2)
    pixmap.fill(Qt.GlobalColor.transparent)
    with QPainter(pixmap) as painter:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(color, 1.45, cap=Qt.PenCapStyle.RoundCap,
                            join=Qt.PenJoinStyle.RoundJoin))
        for line in ICON_LINES[action]:
            painter.drawPolyline(QPolygonF([QPointF(x, y) for x, y in line]))
    return QIcon(pixmap)
