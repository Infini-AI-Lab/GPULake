"""blockout - simple real-scale set building for Blender (imported by a set's scene.py; runs inside a gpurun job).

A blockout is the geometry of a place (walls, floor, ceiling, big props, light sources, stand-in people) at real scale,
in metres, with one named camera per plate angle. It is rendered from every camera, then each render is turned
photographic with its layout kept (`studio set restyle`). Every angle then shows the same room.

    from blockout import *
    clear()
    box("floor", size=(4.0, 3.5, 0.05), loc=(0, 0, 0), color="steel_grey")
    box("wall_left", size=(0.05, 3.5, 2.6), loc=(-2.0, 0, 1.3), color="pale_grey")
    cylinder("table", r=0.5, depth=0.75, loc=(0, 0, 0.375), color="steel_grey")
    lamp("desk_lamp", loc=(-1.6, 0.3, 1.0), color=(1.0, 0.55, 0.2), watts=25)   # a small warm point light
    person("mara", loc=(0.9, -0.4, 0), pose="sitting", facing=180, height=1.68)
    camera("wide", loc=(0, 1.6, 1.5), look_at=(0, -0.6, 0.8), lens=24)
    camera("mara_close", loc=(-0.2, -0.2, 1.1), look_at=(0.9, -0.4, 1.1), lens=50)

Units: metres; x right, y forward (into the scene), z up. facing: degrees the person faces (0 = +y, 90 = +x).
Colours: a name from COLORS or an (r, g, b) tuple 0-1. Keep it simple: shapes and light, not detail; the restyle adds
materials and detail, but it keeps every edge where the render has it, so get the layout and proportions right.
"""
import math

import bpy
from mathutils import Vector

COLORS = {
    "pale_grey": (0.62, 0.62, 0.58), "steel_grey": (0.30, 0.31, 0.30), "dark_steel": (0.12, 0.12, 0.12),
    "olive": (0.25, 0.28, 0.16), "khaki": (0.42, 0.38, 0.25), "brass": (0.65, 0.48, 0.18), "wood": (0.45, 0.32, 0.18),
    "leather_brown": (0.28, 0.17, 0.10), "black": (0.03, 0.03, 0.03), "snow": (0.85, 0.87, 0.90),
    "stone": (0.45, 0.42, 0.38), "brick": (0.42, 0.22, 0.16), "skin": (0.75, 0.55, 0.45), "cloth_grey": (0.35, 0.35, 0.36),
    "green_paint": (0.20, 0.27, 0.18), "white": (0.9, 0.9, 0.9),
}
_MATS = {}


def clear():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.unit_settings.system = "METRIC"
    w = bpy.data.worlds.new("world")
    sc.world = w
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs[1].default_value = 0.02
    return sc


def world(color=(0.02, 0.02, 0.03), strength=1.0):
    """the ambient light from everywhere (night: very low; day exterior: sky colour, 1-3)"""
    bg = bpy.context.scene.world.node_tree.nodes["Background"]
    bg.inputs[0].default_value = (*color, 1)
    bg.inputs[1].default_value = strength


def mat(color, rough=0.7, metal=0.0, emit=0.0):
    key = (tuple(color) if not isinstance(color, str) else color, rough, metal, emit)
    if key in _MATS:
        return _MATS[key]
    rgb = COLORS[color] if isinstance(color, str) else color
    m = bpy.data.materials.new(f"m{len(_MATS)}")
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*rgb, 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    if emit:
        b.inputs["Emission Color"].default_value = (*rgb, 1)
        b.inputs["Emission Strength"].default_value = emit
    _MATS[key] = m
    return m


def _place(o, name, loc, rot, color, rough, metal):
    o.name = name
    o.location = loc
    o.rotation_euler = [math.radians(a) for a in rot]
    o.data.materials.append(mat(color, rough, metal))
    return o


def box(name, size, loc, rot=(0, 0, 0), color="pale_grey", rough=0.7, metal=0.0, bevel=0.0):
    """a box of size (x, y, z) metres centred at loc"""
    bpy.ops.mesh.primitive_cube_add(size=1)
    o = bpy.context.object
    o.scale = size
    bpy.ops.object.transform_apply(scale=True)
    if bevel:
        md = o.modifiers.new("bevel", "BEVEL")
        md.width = bevel
        md.segments = 2
    return _place(o, name, loc, rot, color, rough, metal)


def cylinder(name, r, depth, loc, rot=(0, 0, 0), color="steel_grey", rough=0.6, metal=0.0, verts=48):
    bpy.ops.mesh.primitive_cylinder_add(radius=r, depth=depth, vertices=verts)
    return _place(bpy.context.object, name, loc, rot, color, rough, metal)


def sphere(name, r, loc, color="pale_grey", rough=0.7, scale=(1, 1, 1), metal=0.0):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=r, segments=32, ring_count=16)
    o = bpy.context.object
    o.scale = scale
    return _place(o, name, loc, (0, 0, 0), color, rough, metal)


def tube(name, r_out, r_in, depth, loc, rot=(0, 0, 0), color="steel_grey", rough=0.6, metal=0.0):
    """a ring / pipe (e.g. a pipe, a round window rim)"""
    o = cylinder(name, r_out, depth, loc, rot, color, rough, metal)
    bpy.ops.mesh.primitive_cylinder_add(radius=r_in, depth=depth * 1.5, vertices=48, location=loc,
                                        rotation=[math.radians(a) for a in rot])
    cut = bpy.context.object
    md = o.modifiers.new("hole", "BOOLEAN")
    md.object = cut
    md.operation = "DIFFERENCE"
    bpy.context.view_layer.objects.active = o
    bpy.ops.object.modifier_apply(modifier="hole")
    bpy.data.objects.remove(cut)
    return o


def lamp(name, loc, color=(1.0, 0.6, 0.25), watts=30, radius=0.03, visible_flame=True):
    """a small practical light (oil lamp, candle, bulb): a point light plus a small glowing flame"""
    d = bpy.data.lights.new(name, "POINT")
    d.energy = watts
    d.color = color
    d.shadow_soft_size = radius
    o = bpy.data.objects.new(name, d)
    bpy.context.collection.objects.link(o)
    o.location = loc
    if visible_flame:
        f = sphere(name + "_flame", 0.012, loc, scale=(1, 1, 2))
        f.data.materials.clear()
        f.data.materials.append(mat(color, emit=8.0))
    return o


def area_light(name, loc, look_at, size=1.0, watts=200, color=(1, 1, 1)):
    """a soft light (window, sky through a hatch, moonlight)"""
    d = bpy.data.lights.new(name, "AREA")
    d.energy = watts
    d.size = size
    d.color = color
    o = bpy.data.objects.new(name, d)
    bpy.context.collection.objects.link(o)
    o.location = loc
    _aim(o, look_at)
    return o


def sun(name, direction=(0.3, 0.2, -1), strength=2.0, color=(1, 1, 1)):
    d = bpy.data.lights.new(name, "SUN")
    d.energy = strength
    d.color = color
    o = bpy.data.objects.new(name, d)
    bpy.context.collection.objects.link(o)
    o.rotation_euler = Vector(direction).to_track_quat("-Z", "Y").to_euler()
    return o


def _aim(o, look_at):
    dvec = Vector(look_at) - Vector(o.location)
    o.rotation_euler = dvec.to_track_quat("-Z", "Y").to_euler()


def camera(name, loc, look_at, lens=28, sensor=36):
    """a named camera = one plate angle (rendered to render/<name>.png). lens in mm (full-frame): 18-24 wide,
    28-35 normal, 50-85 close"""
    d = bpy.data.cameras.new("cam_" + name)
    d.lens = lens
    d.sensor_width = sensor
    d.clip_start = 0.02
    o = bpy.data.objects.new("cam_" + name, d)
    bpy.context.collection.objects.link(o)
    o.location = loc
    _aim(o, look_at)
    return o


def person(name, loc, pose="standing", facing=0, height=1.75, color="khaki", head_color="skin"):
    """a stand-in person (mannequin) at real size: pose standing | sitting | kneeling; facing in degrees"""
    h = height
    parts = []
    z0 = loc[2]
    if pose == "sitting":
        hip = z0 + 0.45 * h / 1.75
        parts.append(box(name + "_thighs", (0.34, 0.45, 0.14), (0, 0.18, hip), color=color))
        parts.append(box(name + "_shins", (0.30, 0.12, 0.45), (0, 0.42, hip - 0.24), color=color))
        torso_z = hip + 0.32
    elif pose == "kneeling":
        hip = z0 + 0.5
        parts.append(box(name + "_shins", (0.30, 0.45, 0.12), (0, -0.15, z0 + 0.06), color=color))
        torso_z = hip + 0.32
    else:
        parts.append(box(name + "_legs", (0.32, 0.18, 0.85 * h / 1.75), (0, 0, z0 + 0.43 * h / 1.75), color=color))
        torso_z = z0 + 0.85 * h / 1.75 + 0.32
    parts.append(box(name + "_torso", (0.42, 0.24, 0.62), (0, 0, torso_z), color=color, bevel=0.05))
    parts.append(sphere(name + "_head", 0.11, (0, 0.0, torso_z + 0.45), color=head_color, scale=(0.9, 1, 1.15)))
    parts.append(box(name + "_arms", (0.56, 0.14, 0.12), (0, 0.15, torso_z + 0.05), color=color))
    rot = math.radians(-facing)
    for p in parts:
        p["standin"] = True      # blender_set renders plates without stand-ins (<angle>.png) and with them (<angle>_people.png)
        x, y, z = p.location
        p.location = (loc[0] + x * math.cos(rot) - y * math.sin(rot), loc[1] + x * math.sin(rot) + y * math.cos(rot), z)
        p.rotation_euler[2] = rot
    return parts
