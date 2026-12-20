"""Render a set blockout from every camera (runs in Blender, inside a gpurun job on a GPU):

    blender -b --factory-startup -P /harness/studio/blender_set.py -- SCENE.py OUTDIR [--samples 48] [--size 1344x768]

SCENE.py builds the set with /harness/studio/blockout.py. Writes OUTDIR/<angle>.png for every camera named cam_<angle>,
OUTDIR/plan.png (orthographic, from above: the layout at a glance) and OUTDIR/render.json (cameras, objects, times).
"""
import json
import math
import os
import sys
import time

import bpy

argv = sys.argv[sys.argv.index("--") + 1:]
scene_py, outdir = argv[0], argv[1]
samples = int(argv[argv.index("--samples") + 1]) if "--samples" in argv else 48
W, H = (int(x) for x in (argv[argv.index("--size") + 1] if "--size" in argv else "1344x768").split("x"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.makedirs(outdir, exist_ok=True)
t0 = time.time()
code = open(scene_py).read()
try:
    exec(compile(code, scene_py, "exec"), {"__name__": "__main__", "__file__": scene_py})
except Exception:
    import traceback
    err = traceback.format_exc()
    open(os.path.join(outdir, "error.txt"), "w").write(err)   # `studio set render` shows it, whatever ran the job
    print(err, file=sys.stderr)
    sys.exit(1)

sc = bpy.context.scene
sc.render.engine = "CYCLES"
dev = "CPU"
try:
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = kind
            prefs.get_devices()
            gpus = [d for d in prefs.devices if d.type == kind]
            if gpus:
                for d in prefs.devices:
                    d.use = d.type == kind
                dev = kind
                break
        except TypeError:
            continue
except Exception as e:
    print("no GPU device:", e)
if dev == "CPU" and os.environ.get("STUDIO_ALLOW_CPU") != "1":
    sys.exit("no GPU for Cycles: run this in a gpurun job")
sc.cycles.device = "GPU" if dev != "CPU" else "CPU"
sc.cycles.samples = samples
sc.cycles.use_denoising = True
if dev == "OPTIX":       # denoise on the GPU: the default (OpenImageDenoise on the CPU) took minutes per image on a
    sc.cycles.denoiser = "OPTIX"   # busy 2-CPU host (stfull1) and is CPU work we do not allow there
    if hasattr(sc.cycles, "denoising_use_gpu"):
        sc.cycles.denoising_use_gpu = True
sc.render.threads_mode = "FIXED"
sc.render.threads = 2
sc.render.resolution_x, sc.render.resolution_y = W, H
sc.render.image_settings.file_format = "PNG"
sc.view_settings.view_transform = "AgX"

cams = sorted((o for o in bpy.data.objects if o.type == "CAMERA" and o.name.startswith("cam_")), key=lambda o: o.name)
rendered = []
standins = [o for o in bpy.data.objects if o.get("standin")]
# <angle>_people.png: with the stand-in people, for staging (who is where); <angle>.png: the empty set, the plate source
# (a restyle keeps the room but would keep mannequins as mannequins, and passing the cast makes FLUX redraw the room)
if standins:
    for c in cams:
        sc.camera = c
        sc.render.filepath = os.path.join(outdir, f"{c.name[4:]}_people.png")
        bpy.ops.render.render(write_still=True)
    for o in standins:
        o.hide_render = True
for c in cams:
    sc.camera = c
    angle = c.name[4:]
    sc.render.filepath = os.path.join(outdir, f"{angle}.png")
    bpy.ops.render.render(write_still=True)
    rendered.append({"angle": angle, "lens": c.data.lens, "loc": list(c.location)})

for o in standins:
    o.hide_render = False
# plan view: orthographic from above, every object, cameras marked by small cones
mins = [min((o.matrix_world @ v.co)[i] for o in bpy.data.objects if o.type == "MESH" for v in o.data.vertices) for i in range(3)]
maxs = [max((o.matrix_world @ v.co)[i] for o in bpy.data.objects if o.type == "MESH" for v in o.data.vertices) for i in range(3)]
for c in cams:
    bpy.ops.mesh.primitive_cone_add(radius1=0.06, depth=0.15, location=c.location)
    m = bpy.context.object
    m.rotation_euler = c.rotation_euler
    mt = bpy.data.materials.new("camcol")
    mt.use_nodes = True
    mt.node_tree.nodes["Principled BSDF"].inputs["Emission Color"].default_value = (1, 0.1, 0.1, 1)
    mt.node_tree.nodes["Principled BSDF"].inputs["Emission Strength"].default_value = 5
    m.data.materials.append(mt)
for o in list(bpy.data.objects):        # hide ceilings/roofs (anything named ceiling/roof) in the plan
    if o.type == "MESH" and any(k in o.name.lower() for k in ("ceiling", "roof", "top")):
        o.hide_render = True
cd = bpy.data.cameras.new("plan")
cd.type = "ORTHO"
cd.ortho_scale = max(maxs[0] - mins[0], (maxs[1] - mins[1]) * W / H) * 1.1
co = bpy.data.objects.new("plan", cd)
bpy.context.collection.objects.link(co)
co.location = ((mins[0] + maxs[0]) / 2, (mins[1] + maxs[1]) / 2, maxs[2] + 5)
sun = bpy.data.lights.new("plan_sun", "SUN")
sun.energy = 3
so = bpy.data.objects.new("plan_sun", sun)
bpy.context.collection.objects.link(so)
sc.camera = co
sc.cycles.samples = 16
sc.render.filepath = os.path.join(outdir, "plan.png")
bpy.ops.render.render(write_still=True)
json.dump({"device": dev, "seconds": round(time.time() - t0, 1), "cameras": rendered,
           "objects": sorted(o.name for o in bpy.data.objects if o.type == "MESH"),
           "bounds_m": [mins, maxs]}, open(os.path.join(outdir, "render.json"), "w"), indent=1)
print("rendered", [r["angle"] for r in rendered], "on", dev, "in", round(time.time() - t0, 1), "s")
