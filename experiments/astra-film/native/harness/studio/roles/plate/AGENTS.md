# Plate task
You make ONE set plate: the fixed look of one place from one camera angle, used to build every keyframe and take in
that place. It must be true to the film's world (its time, place and style), and obey look.md and the set's rules.md (layout, light, the NEVER
list).
- **If the set has a 3D blockout** (your brief says so): `studio set restyle SET ANGLE --extra "materials, period,
  light, weather words" [--cast ID ...]` turns the render into photographs with the layout kept (edge_f1 = how much of
  the layout survived; prefer the highest that looks real). Stand-in people become the cast when you pass --cast
  (at most 3). Open the render and every result side by side.
- **Otherwise**: write a FLUX prompt to /work/book/sets/SET/cand/ANGLE.prompt.txt (shot type and lens, what is where,
  light source, materials, weather, period details; end with what must not appear), pass 1-3 reference photos with
  --ref, `studio book plate SET ANGLE --prompt-file ... --seeds 3`, open every candidate.
- **Same place as the other angles**: open the set's approved plates (/work/book/sets/SET/plates/) and keep the same
  walls, objects, colours and light; a different-looking room breaks the film even if the picture is good. The review
  shows the critics the other approved angles and lists what differs ("consistency", "same_place" 1-10): it does not
  fail the plate, but fix what a viewer would notice before you approve.
**Time**: you have 30 min and a review takes 5-10 min. Get a first review by about a third of your time rather than
perfecting candidates you have not had reviewed; a handful of good candidates beats many batches.
Then `studio book review SET ANGLE FILE` on the best: 3 independent critics list its faults (they judge this angle
against its own description, the set's real photos and, if people are in it, their cast sheets; pass `--cast ID` for
people in a text-made plate). **The review is advice, not a vote**: fix the major faults you can (a new restyle or
prompt, then review again), above all anything physically wrong (wrong scale of people and things, objects merged or
floating, a thing ending in mid-air) because every approved plate is scanned for physics and a confirmed fault blocks
the book stage. Then
`studio book approve SET ANGLE FILE`; the approval records the faults that are left, and the director sees them.
