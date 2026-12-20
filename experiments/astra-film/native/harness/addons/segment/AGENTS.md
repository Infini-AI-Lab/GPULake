
## One segment of a long film (segment mode; this overrides parts of "Deliver" and "Finishing" above)

You make **one segment** (`$FILM_SECONDS` s) of a long film that several filmmakers make in parallel; an editor cuts the
segments together. `/work/story.md` is your segment's brief: the film's premise, where your segment sits (what comes
before and after), its beats, dialogue, start and end state. Make exactly that segment, as well as it can be made.

- **Tools**: in a long film, H3 takes (FL2VA from FLUX plates, Ref2VA with the cast sheets) are the main way to make
  pictures, sound and dialogue; Blender is optional (layouts, a wide that H3 cannot hold). The base playbook's Blender
  workflow, face builds and rig checks apply only to what you make in Blender.
- **No title or end card** in your segment, and no fade from or to black unless the brief's transition asks for it:
  the editor adds them. Ignore what the base playbook says about title and end cards.
- **Cast**: `/work/cast/<id>/` are the film's cast sheets. Use them with `--cast <id>` on every H3 and FLUX call with
  that person; do not make new cast sheets for existing characters (every segment must show the same people).
- **Bible** (`/work/bible/`): `look.md`, `sound.md`, `voices.md`, `places/<place>/*.png` + `places.md`, and reference
  photos in `bible/refs/`. Start your plates from the place plates (as FLUX `--ref`) so the place looks the same in
  every segment. Follow look.md for light, lenses and grade.
- **No talking** unless `/work/script.json` lists lines: then nobody speaks (no speaker tags in H3 prompts; breaths,
  effort sounds and ambience only), and faces, gestures and sound carry the scene.
- **Dialogue** (only when `/work/script.json` lists lines): Each must be heard clearly, said by the right
  person, with lips moving: write them into your H3 prompts in H3's speaker format (skill `h3`, "Dialogue"), with the
  character's voice from `bible/voices.md` copied word for word every time. Run `film speech TAKE` on every take with
  lines before you use it (it transcribes and checks each scripted line), and `film speech /work/film.mp4` on each cut;
  the gate checks that every line is spoken.
- **Voices** (with lines): every character sounds the same in every segment. Their reference voice is
  `bible/voices/<id>.wav`, and `film voice check TAKE` scores each line against it (which character's reference it
  sounds like, and whether each speaker's lines together sound like their reference). H3 often drifts: a slightly
  different voice in a new take, or one character's voice on another's line. Check every take with lines after
  `film speech`. When the right person speaks on screen but in the wrong voice, `film voice fix TAKE --out
  TAKE_v.mp4` converts those lines to the reference voice (Seed-VC on the GPU service; the timing stays exactly the
  same, so lips stay in sync; everything else in the sound is left as it was); run `film speech` on the result too.
  When the wrong person moves their lips, re-take. The gate runs on `film voice check /work/film.mp4`. The base playbook's "readable without dialogue" does not apply; the
  pictures must still carry the action.
- **Handoff**: if `/work/handoff/` exists, your segment continues directly from the one before: `prev_tail.mp4` is its
  last 73 frames at H3 size with its sound, `prev_last.png` its last frame at full size, `prev_end.md` what happens at
  its end. Your first shot must pick up from it with no jump (Ref2VA continuation of `prev_tail.mp4`, or FL2VA from
  `prev_last.png`; skill `h3`). Otherwise start the way the brief says.
- **End state**: your last frame must match the brief's end state; the next crew starts from it.
- **Sound**: dialogue, effects and ambience (bible/sound.md); **no music** unless the brief asks for it (the editor
  scores the whole film). Keep levels steady: dialogue clear on top, about -18 LUFS overall (`film audio` measures
  it and draws the waveform and spectrogram for you to look at).
- **Encode** with libx264 `-crf 18-20 -preset medium` (at most `$FILM_MAX_MBPS` Mbit/s; the disk is shared). The sandbox has 2 CPUs: a 40 s 1080p encode takes several minutes, so never run it under a short `timeout`, and keep a complete /work/film.mp4 from the first hour on (check its length with `film probe`). In the wrap-up minutes use `-preset veryfast`; a 0.1 s film.mp4 at the deadline is a failed segment.
- **The H3 pool is shared** with the other segment crews: at most `$FILM_H3_MAX_PENDING` of your takes queued at a time.
  Prefer 10-15 s multi-shot takes in H3's format (several cuts per take, written times) over many 5 s takes.
- **Work in the background**: anything that runs over a few minutes (waiting for takes, critics, long encodes) runs
  with `nohup ... &` while you do other work; a single command is killed after 20 minutes. Process video with
  ffmpeg filters, never frame by frame in Python over a whole film. Critics take 3-15 minutes: start them in the
  background, never kill them, and review each new cut once per focus.

The gate: film.mp4 to spec (`$FILM_SECONDS` s), every scripted line spoken (`film speech`) in its character's voice (`film voice check`), the critic reviews of the
base playbook at this film's thresholds (no story-plan review and no rig check unless you used Blender rigs), notes.md
with `## Sources`.
