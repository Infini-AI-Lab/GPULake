---
name: render
description: Rendering on the pool's GPUs (L40 or H200) through gpulake - previews, final renders in frame chunks, OptiX, samples, motion blur, output layout and assembly with ffmpeg. Use whenever you render.
---

# Rendering on the pool's GPUs

The sandbox has no GPU, and Blender never runs on CPUs (they are shared by the whole cluster): `blender` refuses to
start in the sandbox, so every Blender run (renders, simulations, bakes, scene-building scripts) is a gpulake job (read
the `gpulake` skill first), where Cycles always renders on the GPU. `gpurun gpus` names the card: on an L40 use
`--cycles-device OPTIX`; an H200 has no ray-tracing cores, so it renders with CUDA (asked-for OptiX is switched to CUDA
there) and takes more frames per job: it has 141 GB. Jobs get 4 CPU cores. The first H200 job of a run may spend a few
minutes building Blender's CUDA kernel (kept in a shared cache afterwards).

```bash
J=$(gpurun submit -q -g 1 -t 20m -p "shot 3 preview" -- blender -b /work/scene.blend -E CYCLES \
      -o /work/renders/s03/f_#### -s 120 -e 180 -a -- --cycles-device OPTIX)
gpurun job $J --wait 600; gpurun logs $J | tail
```

- `-t` is an honest limit; split long renders into frame chunks (one job per chunk) so each fits and a failure
  costs little. Keep everything the job needs under /work (the job sees /work).
- Previews: 960x540, 16-32 samples, denoise, a few frames around what you need to judge. Finals: 1920x1080, samples
  as faces and hair need (128-256), OpenImageDenoise, motion blur on, AgX view transform.
- Write frames as PNG (or EXR for grading) into /work/renders/SHOT/; assemble with ffmpeg
  (`-framerate 24 -i f_%04d.png -c:v libx264 -pix_fmt yuv420p -crf 16`). Add sound with `-c:a aac -b:a 192k`.
- Check job logs for errors and timing; estimate the full render from preview times before submitting it.
- While the GPU renders, do light work in the sandbox (writing scripts, checking frames, notes). Scene building and
  exports run Blender, so they are gpulake jobs too (short ones: `-t 10m`).

## Wide shots that do not look like a miniature

Reviews of earlier films found the Blender wides (streets, quays, skylines) reading as a model: the eye judges scale
from a few cues, so get them right before adding detail.
- **Camera height and lens**: put the camera where a person or a camera crew could stand (1.5-2 m, a window, a
  roof), not a drone's view of a toy; long lenses compress a real city, wide lenses close to the ground make a model.
- **Depth of field**: real wides are sharp from near to far at f/5.6-f/11; a shallow focus on a wide shot is the
  tilt-shift look of a miniature. Keep the f-stop physical for the sensor (36 mm gate).
- **Atmosphere**: aerial perspective (haze that grows with distance and lifts the blacks), volumetric smoke and dust
  with real scale (a chimney plume is tens of metres), light shafts. Distance must desaturate and lighten.
- **Motion at true speed**: vehicles, people, smoke and water move at real-world speeds for their size; slow, smooth,
  evenly spaced motion reads as a model. Add motion blur (shutter 180 degrees), camera shake or drift for handheld
  or vehicle shots, and rolling, uneven crowds.
- **Surface variety**: no repeated modules, clean edges or uniform tiling; dirt, wear, damp, snow lying where it
  would, uneven brick and windows (some lit, curtains, broken panes).
- **Population and life**: small moving things at their real scale (figures, birds, flags, laundry, sparks).
- **A photographic plate** (needs the h3 add-on): `film h3 restyle FRAME.png --out PLATE.png --seeds 3` turns a
  rendered frame photographic while keeping its layout (it scores how much of the layout survived: prefer the
  highest edge_f1 and check by eye). Use the result as a matte painting for the static distance: project it from
  the shot camera onto the far geometry or a background card in Blender (camera projection), so foreground action
  and parallax stay 3D. See the h3 skill for moving wides made with H3.
