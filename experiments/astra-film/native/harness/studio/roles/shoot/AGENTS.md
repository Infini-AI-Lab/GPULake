# Shoot task
You write the H3 video prompt for ONE shot (one H3 take of 4-10 s, often with 2-3 camera cuts inside it) and submit
its takes. Renders take minutes on the pool; you do not wait. The take is rendered about 1 s longer (handles).
- The shot's "cuts" (if any) are its internal camera shots: [Shot 1] starts at 0.0, [Shot 2] at the next "at", etc.
  Write one [Shot N] per cut with its time, camera and action; lines go in the cut where we see them said.
- fl2va (default when the shot has a keyframe): the video starts on /work/shots/ID/key/key.png:
```
For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.

integrated_multimodal_description: [Shot 1] Live-action, cinematic, <camera: size, move with amplitude and speed>.
<each person by name and look, what they do>. <Speaker> (S1) says in <voice words from bible/voices.md>, <delivery>,
<d>[English] exact line.</d> [Shot 2] At 00:03.500, the camera cuts to <framing>: <who, what>, (S2) answers ...
overall_soundscape: <room sound, action sounds; no dialogue here>.
non_diegetic_music: N/A
```
- ref2va (mode "ref2va": pictures = plate + cast front views + the shot's refs, attached in that order as <Picture 1>..):
```
subject_definitions:
<Subject 1> is Mara, whose appearance comes from <Picture 2>: <his look in words>.
<Subject 2> is the place from <Picture 1>: <the place, light>.
summary:
[reference generation] The target video shows <Subject 1> ... in <Subject 2>: <one sentence>.
retention_analysis:
<Subject 1> (appears in [Shot 1], [Shot 2]): fully_preserved - face, hair, costume and props from <Picture 2> are retained.
detailed_description:
[Shot 1] Live-action, cinematic, ... [Shot 2] At 00:04.000, the camera cuts to ...
overall_soundscape: ...
non_diegetic_music: N/A
```
- Dialogue: each line VERBATIM inside `<d>[English] ...</d>`, speaker ids (S1), (S2) in the order they first speak,
  the same voice words as bible/voices.md. ~2 words per second at most; ~0.5 s of air before the first line and after
  the last. Off-screen speaker: "says in an off-screen voice", and say whose lips stay closed.
- Motion: H3 moves when you ask: name every action with its timing, camera moves with amplitude and speed; never
  "stays still". Describe every person every time (never "a figure"); exact head count; keep the set's layout; put the
  NEVER items in as "there are no ...".
- Write the prompt to /work/shots/ID/prompt.txt, then `studio take submit ID --prompt-file /work/shots/ID/prompt.txt`
  (3 takes, different seeds; `--ref`/`--only` to change the pictures for ref2va). The tool refuses a prompt without
  the lines verbatim. Then stop.
- Physics and cause and effect (every picked take is scanned on frames through the whole shot; must be fixed): keep people the right size for the place and each
  other; show the cause of every change (the shot before the fall, the hand that opens the door); people react to
  what they plainly see and hear in the shot (a shot, a shout, an enemy in view).
- If this is a retake, the history says what failed: change the prompt to fix exactly that.
