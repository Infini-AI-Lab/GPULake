---
name: review
description: Reviewing your renders and the film - contact sheets, face crops, motion analysis, consecutive-frame strips, the independent critic, and what to do with what you find. Use after every render and before finishing.
---

# Reviewing

Look at every render; the film is judged on what is on screen. Open every image the tools print with `view_image`.

- `film sheets VIDEO`: the whole video at 2 frames per second with timecodes. Story, framing, continuity, light.
- `film faces VIDEO`: the faces found every half second, cropped at full resolution. Does each face read as a real
  person (skin, eyes, hair, expression)? Is it the same person in every shot?
- `film motion VIDEO`: frame-to-frame analysis of the picture: cuts, pops (sudden jumps), jitter, frozen stretches,
  and per-shot jerkiness (an outlier shot has stepped motion or a retime).
  Every flag needs a look with `film strip`.
- `film strip VIDEO --at T [--n 12]`: consecutive frames from time T at full rate. Use it on every contact, fall,
  grab, and every flagged moment: hands through props, feet sliding, bodies merging, limbs popping.
- Space faults (distortion and floating) do not show in the motion numbers: look for them on strips. Pick fixed lines
  (stair edges, door frames, the wall hole, the horizon) and contact points (soles on the floor, hands on props) and
  follow them frame to frame; a line that bends or breathes, a background that slides against the people, or a gap
  under a foot is a defect. Check every H3 take and every composite this way.
- Real things (playbook bar 4): put a still of every vehicle, weapon, machine or building next to its reference photo
  at the same angle and compare silhouette, proportions, part count and layout, and size against the people. The film
  critic scores `objects` and names each real thing it recognises and what is off; anything it cannot name is not
  recognisable. It also scores `scale`: the size of people against the things they stand by, sit in or hold (heads vs.
  hatches, doors, windows, wheels). Measure those ratios on your own stills in pixels and compare them with the real
  numbers in your notes.
- `film joints MOTION.json`: motion of the rig itself (see the `motion` skill).
- `film probe VIDEO`: duration, size, frame rate, audio.
- `film critic VIDEO`: an independent, blind review (a separate session that sees only the story and frames drawn
  from the video; about 5-10 minutes). It scores motion, faces, readability, story, look, objects, scale and an overall rating, and
  lists problems with timecodes. Run it on candidate cuts, fix what it finds that you agree with, and run it again.
  `film gate --check` shows what the finish gate still needs.
- `film critic VIDEO --focus motion`: the same, as an animation supervisor: dense 16-frame strips at full frame
  rate of every moving and flagged moment; scores motion, weight, contacts, timing, readability.
- `film critic VIDEO --focus faces [--brief WHO.md]`: as a casting director: face crops every quarter second and
  the largest faces at full resolution; scores faces, hair, body, life, consistency.

Write what you checked and what you changed in notes.md as you go.
