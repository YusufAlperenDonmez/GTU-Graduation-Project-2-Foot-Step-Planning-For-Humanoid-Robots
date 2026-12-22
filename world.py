"""Shared planar geometry for the planner, editor and Gazebo worlds."""

from dataclasses import dataclass, replace
from math import atan, cos, isfinite, pi, sin
from pathlib import Path
from xml.etree import ElementTree as ET


CAMERA_TOPIC = "/simulator/camera/image"
EPSILON = 1e-9
COLORS = {
    "wall": ("0.72 0.30 0.24 1", (64, 103, 205)),
    "low": ("0.78 0.55 0.28 1", (75, 154, 211)),
    "stone": ("0.26 0.61 0.51 1", (127, 166, 65)),
}


@dataclass(frozen=True, slots=True)
class Box:
    x: float
    y: float
    length: float
    width: float
    yaw: float = 0.0

    def corners(self, padding=0.0):
        c, s = cos(self.yaw), sin(self.yaw)
        a, b = self.length / 2 + padding, self.width / 2 + padding
        return tuple(
            (self.x + dx * c - dy * s, self.y + dx * s + dy * c)
            for dx, dy in ((-a, -b), (a, -b), (a, b), (-a, b))
        )

    def contains(self, x, y, padding=0.0):
        dx, dy = x - self.x, y - self.y
        c, s = cos(self.yaw), sin(self.yaw)
        return (
            abs(dx * c + dy * s) <= self.length / 2 + padding + EPSILON
            and abs(dy * c - dx * s) <= self.width / 2 + padding + EPSILON
        )

    def overlaps(self, other, padding=0.0):
        """Separating-axis test for two oriented rectangles."""
        dx, dy = other.x - self.x, other.y - self.y
        a = self.length / 2 + padding
        b = self.width / 2 + padding
        u, v = other.length / 2, other.width / 2
        bound = a + b + u + v
        if abs(dx) > bound or abs(dy) > bound:
            return False
        c, s = cos(self.yaw), sin(self.yaw)
        co, so = cos(other.yaw), sin(other.yaw)
        r, t = abs(c * co + s * so), abs(s * co - c * so)
        return (
            abs(dx * c + dy * s) <= a + u * r + v * t + EPSILON
            and abs(dy * c - dx * s) <= b + u * t + v * r + EPSILON
            and abs(dx * co + dy * so) <= u + a * r + b * t + EPSILON
            and abs(dy * co - dx * so) <= v + a * t + b * r + EPSILON
        )


@dataclass(frozen=True, slots=True)
class Terrain:
    kind: str
    box: Box

    def __post_init__(self):
        values = (self.box.x, self.box.y, self.box.length, self.box.width, self.box.yaw)
        if self.kind not in COLORS or not all(map(isfinite, values)):
            raise ValueError("Invalid terrain object")
        if min(self.box.length, self.box.width) <= 0:
            raise ValueError("Terrain dimensions must be positive")


@dataclass(frozen=True, slots=True)
class World:
    key: str
    name: str
    size: float
    start: tuple[float, float, float]
    goal: tuple[float, float, float]
    objects: tuple[Terrain, ...]
    gaps: bool = False

    @property
    def bounds(self):
        return Box(self.size / 2, self.size / 2, self.size, self.size)

    def with_object(self, terrain):
        if not all(self.bounds.contains(*p) for p in terrain.box.corners()):
            raise ValueError("The whole object must fit inside the map")
        return replace(self, objects=(*self.objects, terrain))

    def without_object_at(self, x, y):
        for index in range(len(self.objects) - 1, -1, -1):
            if self.objects[index].box.contains(x, y):
                return replace(self, objects=self.objects[:index] + self.objects[index + 1:])
        return self


def make_objects(kind, rows):
    return tuple(Terrain(kind, Box(*row)) for row in rows)


def legacy_world():
    lines = Path(__file__).with_name("obstacles.txt").read_text().splitlines()
    rows = [
        tuple(float(value) for value in line.split(",")[1:])
        for line in lines if line.strip() and not line.lstrip().startswith("#")
    ]
    # Preserve the source layout while fitting its 20 m coordinates into a 10 m preset.
    scaled = [(x / 2, y / 2, length / 2, width / 2, yaw)
              for x, y, length, width, yaw in rows]
    return World("original", "Scaled original benchmark", 10.0, (1.0, 1.2, 0),
                 (9.0, 4.2, 0), make_objects("wall", scaled))


def presets():
    # A narrow first bridge, two turns on larger platforms, then another bridge.
    stones = make_objects("stone", (
        (0.75, 1.50, 1.50, 1.60), (3.15, 1.50, 1.10, 1.60),
        (3.15, 5.00, 1.10, 1.10), (8.50, 5.00, 1.60, 1.10),
        (8.50, 8.35, 1.80, 1.80),
        *((1.60 + 0.30 * i, 1.40 + 0.20 * (i % 2), 0.26, 0.26) for i in range(5)),
        *((3.10 + 0.20 * (i % 2), 2.40 + 0.30 * i, 0.26, 0.26) for i in range(8)),
        *((3.90 + 0.30 * i, 4.90 + 0.20 * (i % 2), 0.26, 0.26) for i in range(13)),
        *((8.40 + 0.20 * (i % 2), 5.70 + 0.30 * i, 0.26, 0.26) for i in range(7)),
    )) + make_objects("wall", (
        (0.75, 0.84, 0.65, 0.18), (8.05, 8.00, 0.18, 0.65),
    )) + make_objects("low", (
        (0.65, 1.98, 0.35, 0.16), (8.88, 8.05, 0.38, 0.18),
    ))

    # Two approach baffles and one full-height divider with a 0.50 m gate.
    narrow = make_objects("wall", (
        (5.00, 2.375, 0.24, 4.75), (5.00, 7.625, 0.24, 4.75),
        (2.35, 3.35, 0.22, 4.20), (3.25, 6.65, 1.90, 0.22),
        (6.85, 3.35, 1.85, 0.22), (7.55, 6.70, 0.22, 4.00),
    )) + make_objects("low", (
        (1.35, 5.45, 0.45, 0.24), (8.65, 4.45, 0.55, 0.24),
    ))

    # Isolated obstacles leave several routes, but interrupt the diagonal shortcut.
    sparse = make_objects("wall", (
        (1.70, 2.10, 0.45, 0.70, 0.22), (2.45, 3.55, 0.95, 0.22, -0.35),
        (3.75, 2.00, 0.42, 0.75, -0.30), (3.65, 4.35, 0.70, 0.50, 0.30),
        (5.05, 3.15, 0.28, 1.15, 0.24), (5.55, 5.35, 0.85, 0.35, -0.38),
        (4.05, 6.50, 0.35, 0.95, 0.20), (6.80, 4.20, 0.55, 0.55, 0.40),
        (7.25, 6.55, 0.30, 1.10, -0.20), (6.00, 8.05, 1.10, 0.25, 0.35),
        (8.35, 7.95, 0.50, 0.75, 0.25), (2.10, 7.75, 0.65, 0.45, -0.25),
    )) + make_objects("low", (
        (2.95, 1.25, 0.50, 0.30), (4.70, 7.85, 0.55, 0.35),
        (7.80, 2.70, 0.65, 0.25), (8.55, 5.30, 0.35, 0.55),
    ))

    # The central U opens toward the start but is closed on the goal side.
    dead_end = make_objects("wall", (
        (5.00, 5.00, 0.22, 2.00),
        (4.25, 4.00, 1.72, 0.22), (4.25, 6.00, 1.72, 0.22),
        (2.10, 2.65, 0.22, 3.70), (2.10, 7.45, 0.22, 2.70),
        (7.95, 2.70, 2.10, 0.22), (7.95, 7.25, 2.10, 0.22),
        (8.15, 4.25, 0.22, 1.25),
    ))
    # 10 × 10 m maze on a 1.25 m cell grid, with some walls removed to open alternative corridors.
    maze = make_objects("wall", (
        (1.25, 1.875, 0.2, 1.45), (1.25, 5.625, 0.2, 3.95), (2.5, 0.675, 0.2, 1.35),
        (2.5, 6.875, 0.2, 1.45), (2.5, 9.325, 0.2, 1.35), (3.75, 1.875, 0.2, 1.45),
        (3.75, 5.625, 0.2, 1.45), (3.75, 8.125, 0.2, 1.45), (5, 9.325, 0.2, 1.35),
        (6.25, 5, 0.2, 2.7), (6.25, 8.125, 0.2, 1.45), (8.75, 6.875, 0.2, 1.45),
        (0.625, 1.25, 1.25, 0.2), (6.25, 1.25, 2.5, 0.2), (2.5, 2.5, 2.5, 0.2),
        (6.875, 2.5, 3.75, 0.2), (2.5, 3.75, 2.5, 0.2), (7.5, 3.75, 2.5, 0.2),
        (3.75, 5, 2.5, 0.2), (8.75, 5, 2.5, 0.2), (4.375, 6.25, 1.25, 0.2),
        (7.5, 6.25, 2.5, 0.2), (6.25, 7.5, 2.5, 0.2), (4.375, 8.75, 1.25, 0.2),
        (8.75, 8.75, 2.5, 0.2),
    ))
    clutter = make_objects("wall", (
        (0.55, 1.35, 0.31, 0.23, 0.42), (0.38, 2.32, 0.22, 0.19, -0.24),
        (1.01, 0.31, 0.22, 0.19, 0.42), (0.86, 1.85, 0.22, 0.19, 0.24),
        (1.48, 0.80, 0.35, 0.18, 0.24), (1.48, 2.33, 0.31, 0.23, 0.24),
        (1.86, 0.91, 0.22, 0.19, 0.42), (2.01, 2.24, 0.22, 0.34),
    )) + make_objects("low", (
        (0.40, 1.79, 0.31, 0.23, 0.42), (1.00, 1.36, 0.32, 0.31),
        (0.93, 2.30, 0.22, 0.34, 0.24), (1.40, 0.32, 0.35, 0.18, -0.24),
    ))
    return (
        World("stones", "Stepping stones", 10.0, (0.55, 1.50, 0), (8.50, 8.60, 0), stones, True),
        World("narrow", "Narrow passage", 10.0, (0.75, 5.00, 0), (9.20, 5.00, 0), narrow),
        World("sparse", "Sparse obstacles", 10.0, (0.70, 0.80, 0), (9.10, 9.10, 0), sparse),
        World("dead_end", "U-shaped dead end", 10.0, (0.70, 5.00, 0), (9.15, 5.00, 0), dead_end),
        World("maze", "Multi-corridor maze", 10.0, (0.6, 1.9, 0), (5.6, 6.9, 0), maze),
        legacy_world(),
        World("cluttered_comparison", "Cluttered comparison", 2.5, (0.3, 0.6, 0),
              (2.2, 1.7, 0), clutter),
    )


def element(parent, tag, value=None, **attributes):
    child = ET.SubElement(parent, tag, attributes)
    if value is not None:
        child.text = str(value)
    return child


def add_box(root, name, box, z, height, color, collision=True):
    model = element(root, "model", name=name)
    element(model, "static", "true")
    element(model, "pose", f"{box.x} {box.y} {z} 0 0 {box.yaw}")
    link = element(model, "link", name="link")
    size = f"{box.length} {box.width} {height}"
    if collision:
        shape = element(element(link, "collision", name="collision"), "geometry")
        element(element(shape, "box"), "size", size)
    visual = element(link, "visual", name="visual")
    element(element(element(visual, "geometry"), "box"), "size", size)
    material = element(visual, "material")
    element(material, "ambient", color)
    element(material, "diffuse", color)


def write_sdf(world, path):
    """Export a self-contained Gazebo Sim world with no external models."""
    sdf = ET.Element("sdf", version="1.9")
    root = element(sdf, "world", name=world.key)
    for filename, system in (
        ("physics", "Physics"), ("user-commands", "UserCommands"),
        ("scene-broadcaster", "SceneBroadcaster"), ("sensors", "Sensors"),
    ):
        plugin = element(root, "plugin", filename=f"gz-sim-{filename}-system",
                         name=f"gz::sim::systems::{system}")
        if system == "Sensors":
            element(plugin, "render_engine", "ogre2")

    scene = element(root, "scene")
    element(scene, "ambient", "0.65 0.65 0.65 1")
    element(scene, "background", "0.12 0.16 0.17 1")
    light = element(root, "light", name="sun", type="directional")
    element(light, "direction", "-0.35 0.15 -0.9")
    element(light, "diffuse", "0.82 0.82 0.82 1")

    if world.gaps:
        add_box(root, "gap_background", world.bounds, -0.15, 0.04, "0.12 0.17 0.18 1", False)
    else:
        add_box(root, "ground", world.bounds, -0.02, 0.04, "0.64 0.69 0.68 1")

    for index, model in enumerate(world.objects):
        color, _ = COLORS[model.kind]
        if model.kind == "stone":
            z, height = -0.04, 0.08
        elif model.kind == "low":
            z, height = 0.025, 0.05
        else:
            z, height = 0.15, 0.30
        add_box(root, f"{model.kind}_{index}", model.box, z, height, color)

    center = world.size / 2
    altitude = max(15.0, world.size * 2.0)
    gui = element(root, "gui", fullscreen="false")
    view = element(gui, "plugin", filename="MinimalScene", name="3D View")
    element(view, "engine", "ogre2")
    element(view, "scene", "scene")
    element(view, "camera_pose", f"{center} {center} {altitude} 0 {pi / 2} {pi / 2}")
    element(gui, "plugin", filename="GzSceneManager", name="Scene Manager")
    element(gui, "plugin", filename="InteractiveViewControl", name="Interactive View Control")

    camera = element(root, "model", name="overhead_camera")
    element(camera, "static", "true")
    element(camera, "pose", f"{center} {center} {altitude} 0 {pi / 2} {pi / 2}")
    sensor = element(element(camera, "link", name="link"), "sensor",
                     name="camera", type="camera")
    element(sensor, "topic", CAMERA_TOPIC)
    element(sensor, "always_on", "true")
    element(sensor, "update_rate", 15)
    optics = element(sensor, "camera")
    element(optics, "horizontal_fov", 2 * atan(center / altitude))
    picture = element(optics, "image")
    for tag in ("width", "height"):
        element(picture, tag, 640)
    element(picture, "format", "R8G8B8")
    clip = element(optics, "clip")
    element(clip, "near", 0.05)
    element(clip, "far", altitude + 10)
    ET.indent(sdf)
    ET.ElementTree(sdf).write(path, encoding="utf-8", xml_declaration=True)
