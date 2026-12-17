---
name: motion
description: Making bodies move smoothly and physically - motion capture sources, retargeting and cleaning, resampling to 24 fps, blending clips, foot locks and hand contacts, secondary motion, motion blur, camera moves, fights, and checking motion (film motion, film joints, film critic --focus motion). Use when animating or fixing any movement.
---

# Smooth, physical motion

Most stiffness and jerkiness that viewers notice comes from a handful of causes:
- hand keyframes without weight;
- mocap resampled by dropping frames;
- poses that snap between clips;
- feet that slide;
- rendered frames that were retimed;
- renders without motion blur.

Avoid all of them by construction, then measure.

## Sources of motion (download without an account; check and record each license)
- **LAFAN1** (Ubisoft La Forge, github.com/ubisoft/ubisoft-laforge-animation-dataset): long, clean takes at 30 fps.
  Includes walk, run, sprint, aiming, obstacles, ground, fight, push, pushAndStumble, pushAndFall, fallAndGetUp and
  multipleActions.
- **Bandai Namco Research Motiondataset** (github.com/BandaiNamcoResearchInc/Bandai-Namco-Research-Motiondataset):
  everyday and action motions in several styles.
- **100STYLE** (Zenodo): locomotion in 100 styles (cautious, crouched, sneaking, and others).
- **CMU Graphics Lab Motion Capture Database** (mocap.cs.cmu.edu, and BVH conversions of it): very broad, including
  two-person takes. Noisier; it needs cleaning.

Pick the take whose *intent* matches the beat (a cautious walk, not a walk slowed down). Use hand keys only to adjust
it: aim the head, change where a hand lands, add a reaction.

## Retarget onto the shared skeleton
Match rest poses (A or T) before mapping bones. Fix the scale from the source's units, set the root height so the feet
touch the floor, and set the heading. Keep the source's root motion: it carries the weight shifts. Check the
retargeted result at the extremes of each take (full reach, deep crouch, fall). Mesh collisions show up there first:
a hand inside the thigh, the chin in the chest.

## Resample to 24 fps by time, never by dropping frames
Mocap comes at 30, 60 or 120 fps. Taking every Nth frame, or the nearest source frame, gives uneven spacing that reads
as stutter. Set the scene to 24 fps first. Then sample the source at t = frame / 24 and interpolate rotations
(quaternion slerp) and positions linearly, baking one key per frame. Afterwards, `film motion` per-shot jerkiness
should not jump between shots of similar action.

## Clean
- Rotation continuity: make quaternion signs consistent and run an Euler filter. A 360 degree flip reads as a
  one-frame pop.
- Noise: low-pass the body channels lightly (about 6-8 Hz) with a zero-phase filter. Do not filter across impact
  frames: blur the hit and it loses its force.
- Never use constant (stepped) interpolation in a final shot. Check the F-curves for spikes and discontinuities.

## Blend clips without snapping
- Line up the clips before blending. Align the next clip's root position and heading to where the previous clip
  ends, and choose transition frames where the poses and foot phase match (the same foot planted).
- Crossfade over 6-12 frames (NLA strips with blend in/out, or your own slerp blend). A longer blend floats; a
  shorter one snaps.
- Keep the planted foot locked through the blend.

## Contacts
- **Feet.** Find contacts from the motion itself: the foot near its lowest height and nearly still. Pin the foot in
  world space with IK while planted, and ramp the IK influence over 2-4 frames at plant and lift. Then
  `film joints` must report no foot slides. Stairs: put each plant exactly on a step (rise and run from your set) and
  pin it there.
- **Hands on props.** Use a Child Of or Copy Transforms constraint whose influence switches at the grab frame, with
  the fingers closed on the prop's real surface. A hand never passes through a prop, a wall or another body.
- **Two people.** Animate the pair together at the contact, frame by frame. The hit body moves only after the force
  arrives, in its direction, and keeps its momentum. Falls accelerate with gravity, land with an impact, bounce or
  slide a little, and settle. Check every contact frame in a full-rate strip.

## Secondary motion
- Cloth (coat skirts, sleeves, straps): cloth simulation with enough substeps, at least 24 frames of preroll before
  the shot, and pinned or attached at the shoulders and belt. Check the start of each shot for a settling jump.
  Simulations and bakes run in Blender, so in a gpulake job, never on the sandbox CPUs.
- Hair (braids, loose strands): physics on a bone chain, or spring-damped tails that lag and overshoot slightly.
- Gear, helmets and weapons are parented to the right bone and never float or swim.

## Faces in motion
- The eyes lead head turns by 2-4 frames.
- Blinks often accompany large head turns.
- Breathing continues in every hold.
- A body that stops still keeps small weight shifts. A frozen person reads as a mannequin.

## Camera
Animate the camera with smooth curves and ease in and out. Handheld feel is low-frequency noise (under 2 Hz, a few
millimetres to centimetres), not per-frame jitter. Do not let the camera stop and start with the action, and avoid
whip pans that strobe at 24 fps. Shake belongs only on an impact, a few frames after it, and decays.

## Render and edit
- **Motion blur on** in every final render (Cycles motion blur, shutter about 0.5, i.e. 180 degrees). At 24 fps,
  motion without blur strobes and reads as jerky.
- Render exactly one frame per output frame at 24 fps. Never retime rendered frames (frame blending, frame dropping
  or optical-flow slow motion); they stutter or smear. Change the timing in the animation and render again.
- Cut on action. When an action spans a cut, keep the positions continuous across it.

## Check motion
1. `film motion VIDEO`: pops, jitter, repeats and frozen stretches in the picture, and per-shot jerkiness. Compare
   jerkiness across shots: an outlier means stepped motion or a retime.
2. Export, then check the rig:
   - `blender -b scene.blend --python /harness/blender/export_motion.py -- --out /work/review/motion.json`
   - `film joints /work/review/motion.json [--save OUT]`: pops, teleports and foot slides.
   - Fix every flag, or explain it if it is intended (a hit, a cut inside the export).
3. Watch consecutive frames at every contact and flagged moment: `film strip VIDEO --at T --n 16`.
4. `film critic VIDEO --focus motion`: a blind animation supervisor. It judges motion, weight, contacts, timing and
   readability from dense full-rate strips.
