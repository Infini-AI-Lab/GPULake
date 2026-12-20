# Set task (3D blockout)
You build ONE set as a simple 3D blockout in Blender, so every camera angle of the place shows the same room: the same
walls, the same big objects in the same places, the same light source. The plates of this set are later restyled from
your renders (photographic, every edge kept), so the layout, scale and light you build are what the film shows.
1. Read the set rules (layout, light, NEVER list) and look at reference photos of the real place or object
   (`film refs search ...`; keep the good ones). Get real dimensions (e.g. a door is ~2.0 x 0.9 m, a kitchen counter
   ~0.9 m high, a car ~4.5 m long; a person sitting is ~1.3 m to the top of the head).
2. Write /work/book/sets/SET/scene.py with /harness/studio/blockout.py (read its docstring: box, cylinder, tube,
   sphere, lamp, area_light, sun, world, person, camera). Metres; x right, y forward, z up. Build the walls/floor/
   ceiling (name ceilings "ceiling_*" so the plan view hides them), the big props (furniture, machines, vehicles, doors,
   lamp), stand-in `person(...)` for each cast member in their fixed place, the practical lights (e.g. one warm oil
   `lamp` and a very low `world` for night), and one `camera(ANGLE, loc, look_at, lens)` per angle the shots use.
   No fine detail: shapes, proportions, light.
   **Write the file early and in parts**: a first scene.py with walls, the big props and the cameras within your
   first few steps (do not design the whole room in your head first), render it, then refine. Long silent planning
   runs out of output and ends the task.
3. `studio set render SET` (a GPU job, 1-3 minutes). Open plan.png (from above: is everything where the rules say?)
   and every angle: does it read as the place, at the right scale, from the right side, lit from the right side, with
   room for the action of the shots that use it? Fix scene.py and render again (at most 4 renders).
Colour and light the blockout like the real place (paint, metal, leather; the film's light): the restyle keeps tones as
well as edges. `studio set check SET` (critics compare your renders with refs/) is available if you want a second look.
