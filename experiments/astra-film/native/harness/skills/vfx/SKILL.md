---
name: vfx
description: Explosions, fire, smoke, destruction, vehicles and people in or on vehicles - which tool makes each kind of shot (Blender, H3, FLUX), what real damage looks like, and the vfx critic. Use before planning or making any shot with an effect, a vehicle, or a person in a vehicle.
---

# Effects, vehicles and people in vehicles

`film critic /work/film.mp4 --focus vfx` scores explosions, fire_smoke, water, damage, vehicles, integration (people with
vehicles and sets) and period, against real footage of practical effects. With the photoreal add-on the finish gate
needs every score it gives at the photoreal bar. The film critic does not catch these: it passed films that this
critic scores 5-6.

## Which tool for which shot
Choose per shot; a film mixes them. What a tool does well, it does from the right input only.

| Shot | Make it with | Why |
|---|---|---|
| Staging, blocking, camera moves, exact spatial layout, who is where | Blender | exact geometry, scale, contact, continuity |
| Close and medium shots of people acting | H3 Ref2VA with `--cast` | living faces; Blender faces read as CG |
| Plates: a place, a vehicle, a wreck, a state before/after | FLUX (`film h3 image`, `film h3 restyle` of a Blender frame) | photographic look; restyle keeps your layout |
| Explosions, impacts, fire, smoke, destruction | H3 FL2VA from a photographic plate (`--first` only) | best of everything tested (below); real pyro look, light on the scene |
| A person in a hatch, cab, window or seat | one FLUX picture of person and vehicle together (restyle a Blender frame with a correctly sized stand-in, `--cast`), then H3 | composites of separately made people and vehicles never match in scale, light or contact |
| A vehicle driving, a long move through a set | Blender layout -> restyled first/last frames -> FL2VA, or Blender with photographic textures | keeps the geometry rigid |

## Explosions, fire and destruction: what was measured (vfx critic, 5 s shot of a Panzer IV knocked out)
| Method | explosions | fire_smoke | damage | overall |
|---|---|---|---|---|
| hand-built 2D composite: own smoke code, 2D panels, cut-out turret (t34duel15) | 6 | 6 | 5 | 5 |
| Mantaflow sim (Cycles) composited over FLUX plates | 2 | 2 | 2 | 2 |
| H3 FL2VA, first + last frame (intact plate -> wreck plate) | 5 | 5 | 3 | 4 |
| H3 FL2VA, turret blown off | 5 | 6 | 4 | 5 |
| **H3 FL2VA, first frame only, ammunition cook-off** | **6** | **7** | 5 | **6** |
None reached 8; the remaining gap is mostly the vehicle itself (all scored vehicles 5) and the damage. So:
- **Do not hand-build pyro**: no smoke or fire written in code, no flat orange sprites, no 2D panels or cut-out parts
  tipped over a plate. Generate the event in one H3 take from a photographic plate.
- **The plate decides the result.** H3 keeps whatever the first frame shows: a box-like Blender tank gives a cardboard
  explosion. Start from a photographic plate whose vehicle is right (see Vehicles).
- **First frame only** for effects. A last frame freezes everything in it (the critic caught a burning truck that
  stopped flickering) and imports any flaw of the wreck picture (skirts that curl like paper).
- **Ask for what the weapon really does.** An armour-piercing hit: a 2-4 frame flash at the entry point, sparks, the
  tank jolts; then an internal fire or ammunition cook-off: hatches bang open, flames jet from them like blowtorches,
  thick black smoke; skirt plates torn off; the hull stays on the ground and stays rigid. A turret blown off is real
  but video models render it as a toy (a tilted turret with the gun in the snow): avoid it or keep it off screen.
- Several seeds, `film h3 check` the take, and judge the flash length, the smoke turning dark, debris arcs and the
  light on the ground frame by frame (`film strip`).

## Prompting H3 for effects (measured 2026-12-15: 3 shots x ~20 variants x 2-3 seeds, vfx critic)
- Wording moves the score little: six prompt styles (official guide structure, added physics, a visible cause,
  two sentences, timed beats) all scored 4-6 overall; 50 sampling steps instead of the pool's 8 scored no better.
  Spend effort on the plate (vehicle, damage), the staging and on several seeds, not on longer prompts.
- **Real photos as references help the look**, above all water: use `film h3 ref2va --image PLATE.png --image REAL1.jpg
  --image REAL2.jpg` with the ref-guide format `[keyframe completion + reference generation]`: `<Picture 1> is the first
  frame of [Shot 1]` (fully_preserved), each real photo a `<Subject N>` "whose look and behaviour only are used, not its
  vehicles, people, place or black-and-white tone" (attribute_transfer). The shot opens exactly on the plate, and the
  water burst became ragged, silt-dark and torn into sheets like the photo (the prompt alone gives a smooth fountain).
  Find them with `film refs search "depth charge explosion"` (or "burning tank 1944", "artillery shell burst street")
  and file the ones you use with `film refs keep`; the gate checks that notes.md lists them.
- Never name what must not appear: "no visible projectile", "never blue flames" made H3 draw a fiery shell streak and
  kept blue flame roots. Do not mention the incoming shell at all: describe only the impact and what follows.
- A burst described or referenced symmetrically comes out as two matching fans; things in the plate (moored boats,
  figures) stay in the shot: fix the plate, not the prompt.

## Vehicles
- Every vehicle must be recognisable as its real type (silhouette, wheel count and size, turret, gun) at real scale.
  FLUX alone draws generic tanks (e.g. six large road wheels for a Panzer IV, which has eight pairs of small ones).
  Give it real reference photographs of the type (public-domain or research-usable photos you can download without a
  login; record them in notes.md under Sources) with `--ref`, check the result against the photos, and reuse the
  same references (or a sheet you make from them) for every shot of that vehicle. See bar 4 of the playbook.
- Blender vehicles must be modelled to real dimensions and detail before they are used as layout for H3/FLUX; a
  simplified box model becomes a box in the generated shot.
- Heavy: suspension, tracks gripping, snow and dust thrown, no gliding.

## People in and on vehicles
- Real sizes: a person is 1.7-1.8 m; a tank commander's hatch 0.6-0.7 m across; a tank 2.5-3 m tall; a bus window
  about 1 m wide. A commander standing in a hatch shows chest and arms above the rim, braced on it.
- Make person and vehicle in the same picture (restyle a Blender frame where a stand-in of the right size stands in
  the hatch, with `--cast`), then animate it with H3. Never paste a separately generated person into a vehicle plate.
- The hatch, rim and fittings keep the same size and look in every shot (one vehicle sheet).

## Period
Costume and equipment of the period and side: WW2 Soviet tank crews wear the padded leather tanker's helmet with
built-in earphones, not over-ear headphones. Name period items exactly in prompts; generators fill vague words
("headset") with modern things.
