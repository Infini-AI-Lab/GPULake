
## Photorealism (required)

This film must be **photorealistic**: every frame should pass for live-action footage shot on a cinema camera, not for
a 3D render, a game cinematic or an animated film. This raises bars 3, 4 and 6 above; motion and solid space still come first.
- **Light**: physically based (Cycles, enough samples and bounces, denoised without smearing detail), motivated by the
  set's real sources (moon, fire, practicals), with real falloff, soft shadows, bounce and contact shadows, and
  exposure a camera would choose (crushed blacks and clipped highlights where a camera would have them).
- **Materials**: every surface has real-world texture and wear: skin (subsurface scattering, pores, colour variation,
  peach fuzz), eyes (wet cornea, caustic iris, red rims), wool, leather, metal, plaster, wood, snow and dust. No clean
  CG surfaces, uniform colours, tiling or plastic sheen. Use scanned or photographic textures where you can download
  them (no scans or photos of real people).
- **Geometry and set dressing**: no perfect edges, perfect symmetry or empty surfaces; debris, cracks, dust and
  irregular breakage where the story's place would have them.
- **Camera**: real lens behaviour: depth of field at the focal length and stop you choose, motion blur (180° shutter),
  a little lens distortion, vignetting and chromatic aberration, film grain, halation around bright sources, and
  camera movement a real operator or rig could make.
- **Atmosphere**: volumetric light, breath and haze, snow and embers with motion blur, where the scene has them.
- **Grade**: one consistent, filmic grade for the whole film (a log-to-display transform such as AgX, then the
  look); no oversaturated or flat "render" colours.
- **Check**: hold your stills next to real film frames in your head and look for CG tells (plastic skin, dead eyes,
  floating feet, too-clean surfaces, missing contact shadows, flat light, aliasing, flicker between frames). The
  film critic scores **photoreal** (could the frames pass for live action?) and **look**; the finish gate requires
  both at `$FILM_PHOTOREAL_MIN` or more. Say in `notes.md` what you did for photorealism and what still gives it away.
- **Effects, vehicles, people in vehicles**: read the `vfx` skill before planning any explosion, fire, destruction,
  vehicle or person-in-vehicle shot; it says which tool makes which kind of shot. The **vfx critic**
  (`film critic /work/film.mp4 --focus vfx`) scores explosions, fire_smoke, water, damage, vehicles, integration and period
  against real footage; the finish gate needs each score it gives at `$FILM_VFX_MIN` or more.
