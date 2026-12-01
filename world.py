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
    return World("original", "Original benchmark", 20.0, (2, 2.2, 0), (4.2, 2.2, 0),
                 make_objects("wall", rows))


def presets():
    stones = make_objects("stone", (
        (0.48, 1.60, 0.96, 1.18), (2.74, 1.60, 0.92, 1.18),
        (1.09, 1.49, 0.24, 0.23), (1.39, 1.72, 0.24, 0.23),
        (1.69, 1.49, 0.24, 0.23), (1.99, 1.72, 0.24, 0.23),
        (2.23, 1.49, 0.22, 0.23),
    ))
    narrow = make_objects("wall", (
        (1.5, 0.64, 0.44, 1.28), (1.5, 2.36, 0.44, 1.28),
    ))
    sparse = make_objects("wall", (
        (0.55, 1.82, 0.30, 0.32, 0.20), (1.25, 0.71, 0.30, 0.28, -0.25),
        (1.73, 1.64, 0.32, 0.27, 0.28),
    ))
    dead_end = make_objects("wall", (
        (1.27, 1.10, 0.15, 0.87), (0.95, 0.71, 0.76, 0.15),
        (0.95, 1.49, 0.76, 0.15),
    ))
    maze = make_objects("wall", (
        (0.88, 0.65, 0.14, 1.30), (0.88, 2.32, 0.14, 0.16),
        (1.56, 1.69, 0.14, 1.42), (1.56, 0.15, 0.14, 0.30),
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
        World("stones", "Stepping stones", 3.2, (0.65, 1.6, 0), (2.65, 1.6, 0), stones, True),
        World("narrow", "Narrow passage", 3.0, (0.58, 1.5, 0), (2.48, 1.5, 0), narrow),
        World("sparse", "Sparse obstacles", 2.2, (0.36, 1.18, 0), (1.92, 1.18, 0), sparse),
        World("dead_end", "U-shaped dead end", 2.2, (0.32, 1.10, 0), (1.9, 1.10, 0), dead_end),
        World("maze", "Multi-corridor maze", 2.4, (0.38, 1.17, 0), (2.05, 1.36, 0), maze),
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
