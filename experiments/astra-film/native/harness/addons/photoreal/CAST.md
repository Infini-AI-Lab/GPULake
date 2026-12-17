
## Photorealism (required)

Every character must be **photorealistic**: the character reel should pass for a camera test of a real actor in
costume, shot on a cinema camera, not for a 3D render, a game character or an animated film. This sharpens bar 1.
- **Light**: physically based (Cycles, enough samples and bounces, denoised without smearing pores or strands), with
  real falloff, soft shadows, bounce and contact shadows, and exposure a camera would choose.
- **Skin**: subsurface scattering with real depth, pores and fine wrinkles at full resolution, colour variation
  (redness around nose, eyes and ears, veins, freckles or blemishes), peach fuzz, varied roughness and oiliness; no
  airbrushed, waxy or plastic skin. **Eyes**: wet cornea and tear line, caustic iris, sclera with faint veins and red
  rims, both eyes converging on one point. **Hair**: thousands of strands with flyaways and a real hairline.
- **Costume**: wool, leather and metal with real-world texture, wear, creases and dust, folding like heavy cloth.
- **Camera**: real lens behaviour: depth of field, motion blur, slight lens imperfections, film grain; one filmic
  transform (such as AgX) and grade.
- Motion reels use the same characters and materials, lit plainly but photographically.
- The faces critic scores **photoreal** (could the reel pass for footage of a real actor?); the gate requires it at
  `$FILM_PHOTOREAL_MIN` or more for every character, on top of the bar above. Say in `README.md` (`## Limits`) what
  still gives each character away as CG.
