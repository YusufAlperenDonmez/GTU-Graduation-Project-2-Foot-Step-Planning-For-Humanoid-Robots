"""PyQt6 dashboard for the 2D footstep planner and Gazebo camera."""

import argparse
from collections import Counter
from dataclasses import replace
from math import cos, degrees, radians, sin
import os
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic
from uuid import uuid4

from gz.msgs10.image_pb2 import Image as GzImage
from gz.transport13 import Node, NodeOptions
from PyQt6.QtCore import QEvent, QObject, QPointF, QRectF, QSize, Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QImage, QPainter, QPalette, QPen, QPolygonF, QWheelEvent
from PyQt6.QtWidgets import (
    QAbstractSpinBox, QApplication, QButtonGroup, QCheckBox, QComboBox, QDoubleSpinBox,
    QFileDialog, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QPushButton, QScrollArea,
    QSpinBox, QToolButton, QVBoxLayout, QWidget,
)

from footstep import (
    GRID, PLANNERS, ROBOT_PROFILES, STANDARD_ROBOT, FootstepGraph, Robot, Status,
    angle_delta, plan, step_coordinates,
)
from map_tools import MAP_TOOLS, map_tool_icon
from robot_view import LEFT, RIGHT, draw_planned_footprints, draw_robot
from world import Box, CAMERA_TOPIC, COLORS, Terrain, presets, write_sdf


ROBOT_FIELDS = {
    "foot_length": "Foot length (m)", "foot_width": "Foot width (m)",
    "forward": "Forward reach (m)", "backward": "Backward reach (m)",
    "min_width": "Min step width (m)", "max_width": "Max step width (m)",
    "max_turn": "Max step turn (°)", "body_length": "Body length (m)",
    "body_width": "Body width (m)", "clearance": "Wall / landing clearance (m)",
}
FRONTIER = QColor("#efbd60")
EXPANDED = QColor("#78a5e0")
CURRENT = QColor("#fcf8e8")


class PlannerWorker(QThread):
    finished_plan = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, world, robot, start, goal, algorithm, budget):
        super().__init__()
        self.parameters = world, robot, start, goal, algorithm, budget
        self.stop = Event()

    def run(self):
        try:
            self.finished_plan.emit(plan(*self.parameters, cancelled=self.stop.is_set))
        except (ValueError, RuntimeError) as exc:
            self.failed.emit(str(exc))


class GazeboPreview(QObject):
    frame = pyqtSignal(str, QImage)
    status = pyqtSignal(str)
    unavailable = pyqtSignal()

    def __init__(self):
        super().__init__()
        self.temp = TemporaryDirectory(prefix="footstep-world-")
        self.log_path = Path(self.temp.name) / "gazebo-preview.log"
        self.process = None
        self.node = None
        self.partition = None
        self.pending = None
        self.frame_received = False
        self.camera_deadline = 0
        self.timer = QTimer(self, interval=250)
        self.timer.timeout.connect(self.refresh)

    def load(self, world):
        self.pending = world
        if not self.timer.isActive():
            self.timer.start()
        self.status.emit("Updating Gazebo…")

    def refresh(self):
        if self.pending is not None:
            self.stop()
            world, self.pending = self.pending, None
            try:
                world_file = Path(self.temp.name) / "preview.sdf"
                write_sdf(world, world_file)
                partition = f"footstep_{uuid4().hex}"
                options = NodeOptions()
                options.partition = partition
                self.node = Node(options)
                self.partition = partition
                self.frame_received = False
                if not self.node.subscribe(GzImage, CAMERA_TOPIC,
                                           lambda image: self.receive(partition, image)):
                    raise RuntimeError("Gazebo Transport could not subscribe to the camera")
                with self.log_path.open("wb") as log:
                    self.process = subprocess.Popen(
                        ["gz", "sim", "-s", "-r", str(world_file)],
                        env={**os.environ, "GZ_PARTITION": partition},
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                self.camera_deadline = monotonic() + 30
                self.status.emit("Waiting for the Gazebo camera…")
            except (OSError, RuntimeError) as exc:
                self.stop()
                self.unavailable.emit()
                self.status.emit(f"Gazebo preview unavailable: {exc}")
        elif self.process is not None and self.process.poll() is not None:
            exit_code = self.process.returncode
            self.stop()
            self.unavailable.emit()
            self.status.emit(f"Gazebo preview exited ({exit_code}). Showing map geometry.")
        elif not self.frame_received and self.process and monotonic() > self.camera_deadline:
            self.stop()
            self.unavailable.emit()
            self.status.emit("Gazebo camera did not respond. Showing map geometry.")
        if self.process is None:
            self.timer.stop()

    def receive(self, partition, message):
        if message.step < message.width * 3 or len(message.data) < message.step * message.height:
            return
        image = QImage(message.data, message.width, message.height, message.step,
                       QImage.Format.Format_RGB888)
        if not image.isNull():
            self.frame.emit(partition, image.copy())

    def disable(self):
        self.pending = None
        self.timer.stop()
        self.stop()

    def stop(self):
        if self.node is not None:
            self.node.unsubscribe(CAMERA_TOPIC)
            self.node = None
        process, self.process = self.process, None
        self.partition = None
        self.frame_received = False
        if process is not None and process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGINT)
                process.wait(timeout=0.35)
            except ProcessLookupError:
                process.wait()
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()


class MapView(QWidget):
    clicked = pyqtSignal(float, float, bool)

    def __init__(self):
        super().__init__()
        self.setMinimumSize(500, 500)
        self.camera = QImage()
        self.world = None
        self.robot = STANDARD_ROBOT
        self.show_robot = True
        self.show_footprints = False
        self.start = None
        self.start_stance = None
        self.goal = None
        self.frontier = set()
        self.frontier_cells = Counter()
        self.expanded_cells = set()
        self.current = None
        self.plan = ()
        self.shown = 0

    def square(self):
        edge = min(self.width(), self.height()) - 22
        return QRectF((self.width() - edge) / 2, (self.height() - edge) / 2, edge, edge)

    def mousePressEvent(self, event):
        rect = self.square()
        if self.world and rect.contains(event.position()):
            point = event.position()
            x = (point.x() - rect.left()) / rect.width() * self.world.size
            y = (rect.bottom() - point.y()) / rect.height() * self.world.size
            if event.button() in (Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton):
                self.clicked.emit(x, y, event.button() == Qt.MouseButton.RightButton)

    def reset_search(self):
        self.frontier.clear()
        self.frontier_cells.clear()
        self.expanded_cells.clear()
        self.current = None
        self.plan = ()
        self.shown = 0

    def show_expansion(self, expansion):
        state = expansion.stance
        cell = (state.support.i, state.support.j)
        if state in self.frontier:
            self.frontier.remove(state)
            self.frontier_cells[cell] -= 1
            if not self.frontier_cells[cell]:
                del self.frontier_cells[cell]
        self.expanded_cells.add(cell)
        for child in expansion.discovered:
            self.frontier.add(child)
            self.frontier_cells[(child.support.i, child.support.j)] += 1
        self.current = state.support

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#142325"))
        if not self.world:
            return
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = self.square()
        painter.setClipRect(rect)
        scale = rect.width() / self.world.size

        def pixel(x, y):
            return QPointF(rect.left() + x * scale, rect.bottom() - y * scale)

        def draw_box(box, color):
            painter.setPen(QPen(color.lighter(125), 1))
            painter.setBrush(color)
            painter.drawPolygon(QPolygonF([pixel(*point) for point in box.corners()]))

        if self.camera.isNull():
            painter.fillRect(rect, QColor("#26383a" if self.world.gaps else "#718481"))
            for terrain in self.world.objects:
                b, g, r = COLORS[terrain.kind][1]
                draw_box(terrain.box, QColor(r, g, b))
        else:
            painter.drawImage(rect, self.camera)

        grid_step = GRID if self.world.size <= 5 else 2
        for i in range(1, int(self.world.size / grid_step) + 1):
            coordinate = i * grid_step
            alpha = 50 if self.world.size > 5 or i % 5 == 0 else 18
            painter.setPen(QPen(QColor(224, 240, 239, alpha), 1))
            painter.drawLine(pixel(coordinate, 0), pixel(coordinate, self.world.size))
            painter.drawLine(pixel(0, coordinate), pixel(self.world.size, coordinate))

        for cells, color in ((self.expanded_cells, EXPANDED), (self.frontier_cells, FRONTIER)):
            painter.setPen(QPen(color, 2, cap=Qt.PenCapStyle.RoundCap))
            if cells:
                painter.drawPoints(QPolygonF([pixel(i * GRID, j * GRID) for i, j in cells]))
        if self.current:
            painter.setPen(QPen(CURRENT, 2))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(pixel(self.current.x, self.current.y), 5, 5)

        stance = self.plan[self.shown - 1] if self.shown else None
        if self.show_footprints and self.plan:
            active = stance if self.shown > 1 else None
            draw_planned_footprints(painter, pixel, scale, self.robot, self.plan, active)

        for pose, color, label in ((self.start, LEFT, "S"), (self.goal, RIGHT, "G")):
            if pose is not None:
                x, y, yaw = pose
                p = pixel(x, y)
                painter.setPen(QPen(color, 2))
                painter.drawLine(p, p + QPointF(16 * cos(yaw), -16 * sin(yaw)))
                painter.setBrush(QColor("#142325"))
                painter.drawEllipse(p, 7, 7)
                painter.drawText(QRectF(p.x() - 7, p.y() - 7, 14, 14),
                                 Qt.AlignmentFlag.AlignCenter, label)

        if self.show_robot:
            stance = stance or self.start_stance
            if stance is not None:
                draw_robot(painter, pixel, scale, self.robot, stance)


class Dashboard(QWidget):
    def __init__(self, worlds):
        super().__init__()
        self.worlds = worlds
        self.edited = {world.key: world for world in worlds}
        self.world = worlds[0]
        self.worker = None
        self.result = None
        self.index = 0
        self.timer = QTimer(self, interval=75)
        self.timer.timeout.connect(self.advance_auto)
        self.preview = GazeboPreview()
        self.preview.setParent(self)
        self.view = MapView()
        self.view.clicked.connect(self.place)
        self.preview.frame.connect(self.update_camera)
        self.preview.unavailable.connect(self.clear_camera)

        self.setWindowTitle("Footstep Planner · 2D")
        self.resize(1100, 790)
        layout = QHBoxLayout(self)
        controls = QWidget()
        side = QVBoxLayout(controls)
        scroll = self.controls_scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(controls)
        scroll.setMinimumWidth(350)
        layout.addWidget(scroll, 2)
        map_column = QVBoxLayout()
        layout.addLayout(map_column, 5)
        map_column.addLayout(self.make_map_toolbar())
        map_column.addWidget(self.view, 1)

        group = QGroupBox("World")
        side.addWidget(group)
        world_form = QFormLayout(group)
        self.scenario = QComboBox()
        for world in worlds:
            self.scenario.addItem(world.name, world.key)
        self.scenario.currentIndexChanged.connect(self.select_world)
        world_form.addRow("Map", self.scenario)
        self.map_display = QComboBox()
        self.map_display.addItem("2D map", False)
        self.map_display.addItem("Gazebo camera", True)
        self.map_display.currentIndexChanged.connect(self.change_map_display)
        world_form.addRow("View", self.map_display)
        self.robot_visibility = QCheckBox("Show robot")
        self.robot_visibility.setChecked(True)
        self.robot_visibility.toggled.connect(self.toggle_robot_visibility)
        world_form.addRow(self.robot_visibility)
        self.footprint_visibility = QCheckBox("Show planned footprints")
        self.footprint_visibility.toggled.connect(self.toggle_footprint_visibility)
        world_form.addRow(self.footprint_visibility)
        self.length = self.number(0.30, 0.05, 20, decimals=2)
        self.width = self.number(0.25, 0.05, 20, decimals=2)
        self.yaw = self.number(0, -180, 180, decimals=0)
        world_form.addRow("Object length (m)", self.length)
        world_form.addRow("Object width (m)", self.width)
        world_form.addRow("Object angle (°)", self.yaw)
        reset = self.button("Reset map", self.reset_world)
        export = self.button("Export Gazebo SDF…", self.export)
        world_form.addRow(reset, export)

        group = QGroupBox("Robot geometry")
        side.addWidget(group)
        inputs = QFormLayout(group)
        self.robot_inputs = {}
        for key, title in ROBOT_FIELDS.items():
            limit = 90 if key == "max_turn" else 20
            value = self.number(getattr(STANDARD_ROBOT, key), 0, limit, decimals=0 if key == "max_turn" else 3)
            value.valueChanged.connect(self.change_robot)
            if key == "max_turn":
                value.setToolTip("Heading choices are spaced 30° apart.")
            self.robot_inputs[key] = value
            inputs.addRow(title, value)
        inputs.addRow(self.button("Reset robot geometry", self.reset_robot))

        group = QGroupBox("Search")
        side.insertWidget(1, group)
        search = QFormLayout(group)
        self.robot_profile = QComboBox()
        for name, profile in ROBOT_PROFILES.items():
            self.robot_profile.addItem(name, profile)
        self.robot_profile.addItem("Custom")
        self.robot_profile.currentIndexChanged.connect(self.load_robot_profile)
        search.addRow("Robot profile", self.robot_profile)
        self.algorithm = QComboBox()
        self.algorithm.addItems(PLANNERS)
        self.algorithm.currentIndexChanged.connect(self.discard_result)
        search.addRow("Algorithm", self.algorithm)
        self.budget = QSpinBox()
        self.budget.setRange(1, 500000)
        self.budget.setValue(120000)
        self.budget.valueChanged.connect(self.discard_result)
        search.addRow("Expansion budget", self.budget)
        self.run_button = self.button("Plan footsteps", self.run_plan)
        self.cancel = self.button("Cancel", self.cancel_plan)
        self.cancel.setEnabled(False)
        search.addRow(self.run_button, self.cancel)
        self.mode = QComboBox()
        self.mode.addItems(("Search expansions", "Footstep plan"))
        self.mode.currentIndexChanged.connect(self.rewind)
        search.addRow("Playback", self.mode)
        self.play = self.button("Play", self.toggle_play)
        self.step = self.button("Step", self.advance)
        self.restart = self.button("Restart", self.rewind)
        search.addRow(self.play, self.step)
        search.addRow(self.restart)
        self.cursor = QLabel()
        self.cursor.setWordWrap(True)
        self.cursor.setMinimumHeight(self.cursor.fontMetrics().lineSpacing() * 3 + 3)
        search.addRow(self.cursor)
        self.legend = QLabel('● <font color="#bf8126">Frontier</font> · '
                             '<font color="#477bb6">Expanded</font> · Current ring<br>'
                             '<font color="#147f7a">Left foot</font> · '
                             '<font color="#b94035">Right foot</font>')
        search.addRow(self.legend)
        self.status = QLabel("Ready")
        self.status.setWordWrap(True)
        self.status.setStyleSheet("font-weight: 600")
        self.camera_status = QLabel()
        self.camera_status.setWordWrap(True)
        self.camera_status.setToolTip(f"Gazebo preview log\n{self.preview.log_path}")
        self.camera_status.hide()
        self.preview.status.connect(self.camera_status.setText)
        map_column.addWidget(self.status)
        map_column.addWidget(self.camera_status)
        side.addStretch()
        for widget in controls.findChildren(QWidget):
            if isinstance(widget, (QComboBox, QAbstractSpinBox)):
                widget.installEventFilter(self)
        self.select_world()

    def make_map_toolbar(self):
        toolbar = QHBoxLayout()
        toolbar.setSpacing(6)
        self.map_tools = QButtonGroup(self)
        color = self.palette().color(QPalette.ColorRole.ButtonText)
        for index, (action, label, tip) in enumerate(MAP_TOOLS):
            button = QToolButton()
            button.setCheckable(True)
            button.setText(label)
            button.setToolTip(tip)
            button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
            button.setIcon(map_tool_icon(action, color))
            button.setIconSize(QSize(18, 18))
            self.map_tools.addButton(button, index)
            toolbar.addWidget(button)
        self.map_tools.button(0).setChecked(True)
        self.map_tools.idClicked.connect(self.select_map_tool)
        toolbar.addStretch()
        return toolbar

    def select_map_tool(self, index):
        inspect = MAP_TOOLS[index][0] == "inspect"
        self.view.setCursor(Qt.CursorShape.ArrowCursor if inspect else Qt.CursorShape.CrossCursor)

    def eventFilter(self, widget, event):
        if event.type() == QEvent.Type.Wheel:
            scroll = self.controls_scroll
            pixels = event.pixelDelta()
            if pixels.isNull():
                viewport = scroll.viewport()
                position = event.globalPosition()
                scroll_event = QWheelEvent(
                    viewport.mapFromGlobal(position), position, pixels, event.angleDelta(),
                    event.buttons(), event.modifiers(), event.phase(), event.inverted(),
                    device=event.pointingDevice(),
                )
                QApplication.sendEvent(viewport, scroll_event)
            else:
                vertical, horizontal = scroll.verticalScrollBar(), scroll.horizontalScrollBar()
                vertical.setValue(vertical.value() - pixels.y())
                horizontal.setValue(horizontal.value() - pixels.x())
            event.accept()
            return True
        return super().eventFilter(widget, event)

    @staticmethod
    def number(value, lower, upper, decimals):
        widget = QDoubleSpinBox()
        widget.setDecimals(decimals)
        widget.setRange(lower, upper)
        widget.setSingleStep(1 if decimals == 0 else 0.01)
        widget.setValue(value)
        return widget

    @staticmethod
    def button(text, handler):
        button = QPushButton(text)
        button.clicked.connect(handler)
        return button

    def select_world(self):
        self.show_world(self.edited[self.scenario.currentData()])

    def reset_world(self):
        self.show_world(self.worlds[self.scenario.currentIndex()])

    def show_world(self, world, reload_camera=True):
        self.edited[world.key] = self.world = world
        self.view.world = world
        self.view.start, self.view.goal = world.start, world.goal
        if reload_camera:
            self.clear_camera()
            if self.map_display.currentData():
                self.preview.load(world)
        self.discard_result()
        self.update_initial_stance()

    def change_map_display(self):
        show_camera = self.map_display.currentData()
        self.camera_status.setVisible(show_camera)
        if show_camera:
            self.preview.load(self.world)
        else:
            self.preview.disable()
            self.clear_camera()

    def clear_camera(self):
        self.view.camera = QImage()
        self.view.update()

    def place(self, x, y, right_click):
        action = "remove" if right_click else MAP_TOOLS[self.map_tools.checkedId()][0]
        if action == "inspect":
            return
        if action == "stone" and not self.world.gaps:
            self.status.setText("Use stones in a map with gaps.")
            return
        if action != "remove":
            x = round(x / GRID) * GRID
            y = round(y / GRID) * GRID
        yaw = radians(self.yaw.value())
        if action in ("start", "goal"):
            self.show_world(replace(self.world, **{action: (x, y, yaw)}), reload_camera=False)
            return
        try:
            updated = self.world.without_object_at(x, y) if action == "remove" else (
                self.world.with_object(Terrain(action, Box(x, y, self.length.value(),
                                                           self.width.value(), yaw)))
            )
        except ValueError as exc:
            self.status.setText(str(exc))
            return
        if updated != self.world:
            self.show_world(updated)

    def export(self):
        path, _ = QFileDialog.getSaveFileName(self, "Export Gazebo world", f"{self.world.key}.sdf",
                                              "Gazebo world (*.sdf)")
        if path:
            output = Path(path)
            if output.suffix.lower() != ".sdf":
                output = output.with_name(output.name + ".sdf")
            try:
                write_sdf(self.world, output)
            except OSError as exc:
                self.status.setText(f"Export failed: {exc}")
            else:
                self.status.setText(f"Exported {output.name}")

    def update_camera(self, partition, image):
        if (self.map_display.currentData() and partition == self.preview.partition
                and self.preview.pending is None):
            if not self.preview.frame_received:
                self.preview.frame_received = True
                self.camera_status.setText("Gazebo camera connected")
            self.view.camera = image
            self.view.update()

    def toggle_robot_visibility(self, visible):
        self.view.show_robot = visible
        self.view.update()

    def toggle_footprint_visibility(self, visible):
        self.view.show_footprints = visible
        self.view.update()

    def read_robot(self):
        return Robot(**{key: widget.value() for key, widget in self.robot_inputs.items()})

    def update_initial_stance(self):
        try:
            self.view.robot = self.read_robot()
        except ValueError as exc:
            self.view.start_stance = None
            self.status.setText(str(exc))
        else:
            graph = FootstepGraph(self.world, self.view.robot, self.world.goal)
            starts = graph.initial(*self.world.start)
            self.view.start_stance = starts[0] if starts else None
        self.view.update()

    def change_robot(self):
        self.robot_profile.setCurrentIndex(self.robot_profile.count() - 1)
        self.discard_result()
        self.update_initial_stance()

    def load_robot_profile(self):
        profile = self.robot_profile.currentData()
        if profile is None:
            return
        for key, widget in self.robot_inputs.items():
            previous = widget.blockSignals(True)
            widget.setValue(getattr(profile, key))
            widget.blockSignals(previous)
        self.discard_result()
        self.update_initial_stance()

    def reset_robot(self):
        if self.robot_profile.currentIndex() == 0:
            self.load_robot_profile()
        else:
            self.robot_profile.setCurrentIndex(0)

    def discard_result(self):
        self.cancel_plan()
        self.result = None
        self.status.setText("Ready")
        self.rewind()

    def run_plan(self):
        if self.worker is not None:
            return
        try:
            robot = self.read_robot()
        except ValueError as exc:
            self.status.setText(str(exc))
            return
        self.result = None
        self.rewind()
        self.view.robot = robot
        self.status.setText("Planning footstep sequence…")
        self.worker = PlannerWorker(self.world, robot, self.world.start, self.world.goal,
                                   self.algorithm.currentText(), self.budget.value())
        self.worker.finished_plan.connect(self.receive_plan)
        self.worker.failed.connect(self.plan_failed)
        self.worker.finished.connect(self.worker_finished)
        self.run_button.setEnabled(False)
        self.cancel.setEnabled(True)
        self.worker.start()

    def cancel_plan(self):
        if self.worker is not None:
            self.worker.stop.set()

    def worker_finished(self):
        self.worker.deleteLater()
        self.worker = None
        self.run_button.setEnabled(True)
        self.cancel.setEnabled(False)

    def plan_failed(self, message):
        if not self.worker.stop.is_set():
            self.status.setText(message)

    def receive_plan(self, result):
        if self.worker.stop.is_set() and result.status is not Status.CANCELLED:
            return
        if result.status is Status.CANCELLED:
            if self.status.text().startswith("Planning"):
                self.status.setText(result.status.value)
            return
        self.result = result
        summary = f"{result.status.value} · {result.milliseconds:.1f} ms · {result.expanded:,} expanded"
        if result.cost is not None:
            summary += f" · {len(result.path) - 1} steps · cost {result.cost:.3f}"
        if result.status is Status.NO_PATH and self.world.gaps:
            summary += " · Check foot size, forward reach and step width."
        self.status.setText(summary)
        if not result.trace and result.path:
            self.mode.setCurrentIndex(1)
        self.rewind()

    def total(self):
        if self.result is None:
            return 0
        return len(self.result.trace) if self.mode.currentIndex() == 0 else len(self.result.path)

    def rewind(self):
        self.timer.stop()
        self.index = 0
        self.view.reset_search()
        if self.result is not None:
            self.view.plan = self.result.path
            if self.mode.currentIndex() == 1:
                self.view.shown = min(1, len(self.view.plan))
                self.index = self.view.shown
            else:
                self.view.frontier.update(self.result.starts)
                self.view.frontier_cells.update((state.support.i, state.support.j)
                                                for state in self.result.starts)
        self.refresh_playback()

    def refresh_playback(self):
        has_more = self.index < self.total()
        self.play.setEnabled(has_more)
        self.step.setEnabled(has_more)
        self.restart.setEnabled(bool(self.total()))
        if self.mode.currentIndex() == 0:
            self.cursor.setText(f"Expansion {self.index:,} / {self.total():,}")
        else:
            text = f"Step {max(0, self.index - 1):,} / {max(0, self.total() - 1):,}"
            if self.index > 1:
                previous, current = self.result.path[self.index - 2:self.index]
                support, landing = previous.support, current.support
                forward, width = step_coordinates(landing.x - support.x, landing.y - support.y,
                                                  support.heading)
                turn = degrees(angle_delta(support.yaw, landing.yaw))
                side = "Left" if current.support_left else "Right"
                text += f" · {side} foot\nForward {forward:+.2f} m · Width {abs(width):.2f} m · Turn {turn:+.0f}°"
            self.cursor.setText(text)
        self.play.setText("Pause" if self.timer.isActive() else "Play")
        self.view.update()

    def toggle_play(self):
        if self.timer.isActive():
            self.timer.stop()
        elif self.index < self.total():
            self.timer.start(420 if self.mode.currentIndex() == 1 else 75)
        self.refresh_playback()

    def advance(self):
        self.timer.stop()
        self.advance_by(1)

    def advance_auto(self):
        count = max(1, self.total() // 160) if self.mode.currentIndex() == 0 else 1
        self.advance_by(count)

    def advance_by(self, count):
        end = min(self.index + count, self.total())
        if self.result is not None:
            if self.mode.currentIndex() == 0:
                for expansion in self.result.trace[self.index:end]:
                    self.view.show_expansion(expansion)
                if end == self.total() and self.result.path:
                    self.view.current = None
                    self.view.shown = len(self.view.plan)
            else:
                self.view.shown = end
        self.index = end
        if self.index >= self.total():
            self.timer.stop()
        self.refresh_playback()

    def closeEvent(self, event):
        self.timer.stop()
        self.preview.disable()
        self.cancel_plan()
        if self.worker is not None:
            self.worker.wait()
        self.preview.temp.cleanup()
        super().closeEvent(event)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-presets", type=Path, metavar="DIRECTORY",
                        help="write the preset worlds as standalone Gazebo SDF files")
    args = parser.parse_args()
    worlds = presets()
    if args.export_presets is not None:
        args.export_presets.mkdir(parents=True, exist_ok=True)
        for world in worlds:
            write_sdf(world, args.export_presets / f"{world.key}.sdf")
        return 0
    app = QApplication(sys.argv)
    dashboard = Dashboard(worlds)
    dashboard.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
