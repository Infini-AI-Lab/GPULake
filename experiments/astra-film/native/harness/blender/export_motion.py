"""Export the motion of a Blender scene for `film joints`: world positions, per frame, of every bone of every armature
and of every animated object (meshes, empties, cameras, props).

blender -b scene.blend --python /harness/blender/export_motion.py -- --out /work/review/motion.json
        [--start N --end M] [--armatures NAME,...] [--objects NAME,...]
-> {"fps": 24, "start": N, "end": M, "unit": "m", "up": "z", "tracks": {"Armature:foot.L": [[x, y, z], ...], ...},
    "kinds": {"Armature:foot.L": "bone" | "object"}}
"""
import argparse
import json
import sys

import bpy

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--start", type=int)
ap.add_argument("--end", type=int)
ap.add_argument("--armatures", default="")
ap.add_argument("--objects", default="")
a = ap.parse_args(argv)

sc = bpy.context.scene
start = a.start if a.start is not None else sc.frame_start
end = a.end if a.end is not None else sc.frame_end
want_arm = {x for x in a.armatures.split(",") if x}
want_obj = {x for x in a.objects.split(",") if x}


def animated(ob):
    if ob.animation_data and (ob.animation_data.action or ob.animation_data.nla_tracks or ob.animation_data.drivers):
        return True
    return bool(ob.constraints) or (ob.parent is not None and animated(ob.parent))


arms = [ob for ob in sc.objects if ob.type == "ARMATURE" and (not want_arm or ob.name in want_arm)]
objs = [ob for ob in sc.objects if ob.type != "ARMATURE" and ((ob.name in want_obj) if want_obj else animated(ob))]
tracks, kinds = {}, {}
for f in range(start, end + 1):
    sc.frame_set(f)
    dg = bpy.context.evaluated_depsgraph_get()
    for ob in arms:
        ev = ob.evaluated_get(dg)
        for pb in ev.pose.bones:
            k = f"{ob.name}:{pb.name}"
            p = ev.matrix_world @ pb.head
            tracks.setdefault(k, []).append([round(p.x, 5), round(p.y, 5), round(p.z, 5)])
            kinds[k] = "bone"
    for ob in objs:
        ev = ob.evaluated_get(dg)
        p = ev.matrix_world.translation
        tracks.setdefault(ob.name, []).append([round(p.x, 5), round(p.y, 5), round(p.z, 5)])
        kinds[ob.name] = "object"

fps = sc.render.fps / sc.render.fps_base
json.dump({"fps": fps, "start": start, "end": end, "unit": "m", "up": "z", "tracks": tracks, "kinds": kinds},
          open(a.out, "w"))
print(f"export_motion: {len(tracks)} tracks ({len(arms)} armatures, {len(objs)} objects), frames {start}-{end} -> {a.out}")
