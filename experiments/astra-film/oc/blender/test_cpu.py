import bpy, time
sc = bpy.context.scene
sc.render.engine = "CYCLES"; sc.cycles.device = "CPU"; sc.cycles.samples = 64
sc.render.resolution_x, sc.render.resolution_y = 640, 360
sc.render.filepath = "/tmp/t.png"
t = time.time(); bpy.ops.render.render(write_still=True)
p = bpy.context.preferences.addons["cycles"].preferences
print("RESULT device", sc.cycles.device, p.compute_device_type, [d.name for d in p.devices if d.use], "render_s", round(time.time() - t, 2))
