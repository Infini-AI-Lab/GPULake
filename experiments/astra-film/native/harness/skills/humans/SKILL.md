---
name: humans
description: Building lifelike people in Blender - where to get a good body and head, skin, eyes, hair and facial animation, lighting and lenses for faces, and how to test a face before it goes in the film. Use when creating or fixing any character.
---

# Lifelike people

If this run has a cast library in `/library`, its characters are already built and reviewed. Append them with the
library's tools and keep their faces. This skill is for building new characters (and for the casting run).

A face reads as real when shape, skin, eyes, hair and motion are all right; one weak part makes the whole look like a
mannequin. Build each character alone first and judge lit close-ups at full resolution before staging anything.

## Start from a real human shape
Procedural heads lofted from cross-sections look like dolls. Start from an anatomically built model and shape it:
- base meshes and face models you can download without an account, for example Blender's Human Base Meshes bundle
  (CC0), MakeHuman / MPFB assets (CC0 assets), the ICT FaceKit face model with expression blendshapes (research use),
  or other research face and body models; check the license and record it in notes.md;
- shape with the model's own morphs or sculpt: asymmetry, real proportions (eye spacing, nose, philtrum, jaw), the
  age and build the story gives. Use good topology around eyes and mouth so expressions deform cleanly.

## Skin
Principled BSDF with subsurface (Random Walk; radius about (1.0, 0.2, 0.1) in scene units scaled to the head; weight
around 1 with a skin-tone subsurface colour), roughness varying by region (oilier T-zone, drier cheeks), a pore-level
normal or bump map, and colour variation (redder nose, cheeks and ears, cooler under-eye). Generated textures must be
unlit albedo (no baked highlights or shadows) and mapped in UV space without stretching; check the sides of the head.

## Eyes
Separate parts: sclera with faint veins, an iris with depth (a concave iris under a refractive cornea, or parallax),
a glossy wet cornea or tear film, the caruncle and a thin tear line on the lower lid. Catchlights come from the key
light. Lids cover the top of the iris slightly. Eyes converge on what the person looks at.

## Hair, brows, lashes
Hair as many fine curves (Blender hair curves with the Essentials hair node groups: clump, curl, frizz, noise), not
shells or tubes: thousands of strands, varied thickness, flyaways, a hair BSDF with melanin. A braid is built from
strands following braid guides. Brows and lashes are strands too.

## Faces that live
Shape keys or a face rig (blendshapes): blinks every 2-6 s (100-150 ms, slower close than open), saccades with
fixations, breathing in chest, nostrils and shoulders, small brow and mouth changes, eye-led head turns. Nothing is
perfectly still.

## Light and lens
Close-ups: 50-85 mm, shallow depth of field focused on the near eye, soft motivated key, fill, rim to separate hair.
Enough samples for subsurface and hair (preview low, finals 128-256 with denoising and motion blur).

## Avoid the usual tells
- Symmetry: real faces are asymmetric (eyes, brows, mouth corners, nose).
- Uniform skin: there is no single roughness or colour anywhere. Add redness around the nose, cheeks and ears, and
  a cooler colour under the eyes and in stubble areas. Add fine vellus hair on the cheeks under the rim light.
- Dry eyes: add a tear line, a wet lower lid edge, and catchlights that move with the light.
- A hairline drawn on: hair must root into the skin with density falloff and baby hairs.
- Teeth and the inside of the mouth: they need subsurface and must not be pure white.
- Dead stillness: no frame without some breathing, eye movement or a weight shift.

## Test before use
Render each face: front, three-quarter and profile, lit as in the film, at 1920x1080, and look at 100% crops
(`film faces`). Fix anything that reads as CG: plastic skin, dead eyes, helmet-hair, stretched textures, symmetry.
In a casting run, render the character reel (see the playbook) and run
`film critic REEL --focus faces --brief BRIEF`: a blind casting director scores faces, hair, body,
life and consistency from full-resolution face crops every quarter second.
