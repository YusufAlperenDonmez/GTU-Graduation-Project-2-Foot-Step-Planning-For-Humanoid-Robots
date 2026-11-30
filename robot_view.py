"""Draw the robot's contact poses and torso in the top-down view."""

from math import cos, sin

from PyQt6.QtCore import QRectF, Qt
from PyQt6.QtGui import QColor, QPen, QPolygonF

from footstep import stance_pose
from world import Box


LEFT = QColor("#59e3db")
RIGHT = QColor("#ff9581")
OUTLINE = QColor("#eaf4f3")
DARK = QColor("#142930")


def draw_robot(painter, pixel, scale, robot, stance):
    def polygon(box, color, outline, style=Qt.PenStyle.SolidLine):
        painter.setPen(QPen(outline, 1.4, style))
        painter.setBrush(color)
        painter.drawPolygon(QPolygonF([pixel(*point) for point in box.corners()]))

    x, y, yaw = stance_pose(stance)
    length, width = robot.body_length, robot.body_width
    if robot.clearance > 0:
        envelope = Box(x, y, length + robot.clearance * 2, width + robot.clearance * 2, yaw)
        polygon(envelope, Qt.BrushStyle.NoBrush, OUTLINE, Qt.PenStyle.DotLine)
    polygon(Box(x, y, length, width, yaw), DARK, OUTLINE)

    head_offset = length * 0.24
    head = pixel(x + cos(yaw) * head_offset, y + sin(yaw) * head_offset)
    radius = max(1.4, min(length * 0.17, width * 0.22) * scale)
    painter.setPen(QPen(DARK, 1))
    painter.setBrush(OUTLINE)
    painter.drawEllipse(head, radius, radius)

    for foot, left, color, label in ((stance.left, True, LEFT, "L"),
                                     (stance.right, False, RIGHT, "R")):
        sole = Box(foot.x, foot.y, robot.foot_length, robot.foot_width, foot.yaw)
        polygon(sole, color, OUTLINE if left == stance.support_left else DARK)
        if robot.foot_width * scale >= 11:
            point = pixel(foot.x, foot.y)
            painter.setPen(QPen(DARK))
            painter.drawText(QRectF(point.x() - 8, point.y() - 8, 16, 16),
                             Qt.AlignmentFlag.AlignCenter, label)
