---
name: h3
description: Using MiniMax-H3 (Ref2VA, FL2VA) and FLUX images from the GPU pool with film h3 - cast sheets, what each mode does, H3's prompt format, patterns for combining H3 with Blender renders, photographic plates and H3 wides, take checks, grade matching, the shot register, what fails, timing and review. Use when planning or making any shot with H3.
---

# H3 with Blender

## What you have (`film h3 --help`)
- `film h3 ref2va --prompt-file P --image A.png [--image B.png ...] [--video TAIL.mp4 --tail-frames 73] --seconds S --out OUT.mp4 [--wait 900]`
  Reference-to-video with sound: up to a few reference pictures (`<Picture 1>`, `<Picture 2>`, ... in the prompt: who and
  where, their look) and optionally a video (`<Video 1>`). With `--tail-frames N` the new video **continues from the end of
  that video** (same camera, people, light, motion, sound), using its last N frames (73 = 17*4+5 is what the VAE keeps).
- `film h3 tail VIDEO --at T --out TAIL.mp4`: cut the last 73 frames up to time T for `--video`, at exactly 1344x768,
  24 fps, with sound. The tail must be exactly 1344x768: H3 then starts its output at the join (its first frame follows
  the tail's last); a tail of another size is treated as a video to copy and the output replays it.
- `film h3 join OUT.mp4 --tail TAIL.mp4`: where the output really starts. The server only crops the reference to its last
  N frames; H3 decides from the prompt whether to continue from the end or to replay the reference first. Write the
  continuation wording below (the retention line and "[Shot 1] Continuing without a cut from the final frame of
  <Video 1>, ...") and check every continuation with `join`; if it replays the tail, cut the replayed frames (it
  prints where the join is) or render again.
  Measured on this pool (2026-12-12): continuing H3's own clips starts at the join, but continuing a **Blender-rendered**
  tail replayed the tail first even with the full continuation wording (5 s request, join at frame 96 of 124, about
  1 s new). So for a Blender start, ask for the tail's length plus the new seconds you need (e.g. `--seconds 8` for
  about 4 s new), cut at the join `join` reports, and check the seam with `film strip`.
- `film h3 fl2va --prompt-file P --first A.png [--last B.png] --seconds S --out OUT.mp4`: a video that starts on picture A
  (and lands on picture B).
- `film h3 image --prompt-file P --ref A.png [--ref B.png ...] --size 1344x768 --out X.png`: FLUX.2-klein image
  generation and editing with up to 4 references (e.g. restyle a Blender frame to photographic while keeping its layout,
  or put a character's face into a frame).
- Real photos as references: `film refs search "QUERY"` finds free-licensed photos of the real thing (a vehicle, a
  uniform, a fire, a splash); pass the ones you keep to `ref2va --image` or `image --ref` so H3 and FLUX copy the real
  look instead of a generic one (the `vfx` skill has the prompt format that keeps your plate as the first frame).
- `film h3 get JOB --out OUT.mp4 --wait 600`, `film h3 pool` (GPUs, queue). Every job is logged in /work/h3/jobs.jsonl.
- `film h3 cast NAME --from BLENDER_RENDER.png [--from COSTUME.png] --look "words" [--seed S]`: a **cast sheet**, the
  canonical references of one character made once with FLUX (front, three_quarter, profile, full_body in
  /work/cast/NAME/, plus sheet.jpg and cast.json). It reports whether the views are the same person by a face matcher
  (SFace cosine; 0.363 and up = same person). `--cast NAME` on `ref2va` adds the front and full_body views as the first
  pictures; on `image` and `restyle` it adds the front view.
- `film h3 restyle FRAME.png --out OUT.png [--cast NAME] [--extra "period, weather"] [--seeds 3]`: a rendered frame turned
  photographic with its layout kept (FLUX); each result gets `edge_f1` (how much of the frame's line layout survived,
  1 = all) so you can reject ones that moved geometry.
- `film h3 check TAKE.mp4 [--cast NAME ...] [--people N] [--first FIRST.png]`: automatic checks of a take: space (a rigid
  motion fitted to tracked points of the set, people masked out; a high residual means walls or floors bend or
  breathe), faces that match nobody in the cast (identity drift, extra people), more than N faces, and how much of the
  first picture's layout the first frame keeps. It saves `check_moments.jpg` around every flag and a record in
  /work/h3/checks/. Flags are leads, not verdicts: confirm each on the pictures.
- `film h3 match TAKE.mp4 --like NEIGHBOUR.mp4|png [--at T] [--exposure 0..1] --out SHOT.mp4`: upscale to 1920x1080 and
  match colour balance and contrast to the shot it cuts with (exposure only with `--exposure`, for shots lit alike).
- `film shots add ID --start F --end F --source blender|h3 --file SHOT.mp4 [--take TAKE.mp4]`, `film shots list --video
  /work/film.mp4` (gaps, overlaps, frames by source, H3 shots without a check), `film shots sheet --video
  /work/film.mp4` (one frame per shot, labelled: the continuity sheet). The register is /work/shots.json.
- Output: 1344x768 (16:9, short edge 768), 24 fps, with a sound track; 5-12 s per job; about 6-12 minutes per job on an
  L40 (all jobs of the pool share 5 L40s with other films). Submit several versions (seeds) at once and keep working.
  Upscale to 1920x1080 for the film (and match the grade of the Blender shots).

## What H3 is good and bad at (measured in earlier films)
- Good: lifelike faces, skin, eyes, hair and cloth; natural micro-motion (breath, blinks, weight shifts); light, smoke,
  snow and fire; sound that matches the picture; continuing a shot it is given.
- Bad: exact choreography and contact (grabs, hits, falls drift or merge), head counts (extra people appear), small
  props, staying in a fixed layout across shots, and very static or very fast action.
- A full video given without `--tail-frames` (asking H3 to edit or restyle it) is copied almost unchanged: H3 cannot
  re-render a Blender video photoreal. Restyle stills with `film h3 image`, not videos with ref2va.
- Writing "stay still" or "nothing moves" makes frozen shots; describe the motion you want.

## Prompt format (H3 was trained on it; plain prose works much worse)
Ref2VA (reference pictures, optional continuation):
```
subject_definitions:
<Subject 1> is Alice, whose appearance comes from <Picture 1>[ and whose position and motion at the start come from the end of <Video 1>]: <her look in words>.
<Subject 2> is the stairwell from <Picture 2>: <the place, light, weather>.
[<Video 1> is the source video; the target video continues directly from its final moment.
<Audio 1> is the synchronized audio track of <Video 1>, the reference for the continuing ambience.]

summary:
[video continuation + audio reference] The target video continues from the end of <Video 1> in <Subject 2>: <one sentence>.
   (without a video: [reference generation] The target video shows <Subject 1> in <Subject 2>: <one sentence>.)

retention_analysis:
<Subject 1> (appears in [Shot 1]): fully_preserved - face, hair, costume and props from <Picture 1> are retained.
[<Video 1> (continuation starting point): fully_preserved - [Shot 1] picks up the camera position, motion and lighting of the final frames of <Video 1> without a cut.
<Audio 1>: reference - the ambience continues without copying the original signal.]

detailed_description:
[The target video continues the live-action, cinematic look of <Video 1>, with the same camera, grade and film grain.]
[Shot 1] Live-action, cinematic, <who does what, camera type, amplitude and speed>.  (continuation: "[Shot 1] Continuing
without a cut from the final frame of <Video 1>, <who does what next> ...") [Shot 2] At 00:02.500, the camera cuts to <...>.
overall_soundscape: <sounds>.
non_diegetic_music: <none or music>.
```
FL2VA starts with `For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully
referenced.` then a blank line and `integrated_multimodal_description: [Shot 1] Live-action, cinematic, ...`. With a
last frame (`--last`) the first line is instead `How the reference pictures align with the target video — Picture 1 (from
Shot 1) aligns with the 0.00-second mark of the target video; Picture 2 (from Shot 1) aligns with the S.00-second mark of
the target video.` (`film h3 fl2va` writes or corrects this line for you).
Describe every person each time (never "a figure"); give counts ("exactly one soldier"); name camera moves with
amplitude and speed; times as 00:03.500.

## Dialogue (H3 speaks, with lip sync, from the prompt)
H3 makes speech in the same pass as picture and sound when the prompt uses its speaker format (from MiniMax's prompt
guide):
- Each speaking person gets a stable id in the order they first speak, `(S1)`, `(S2)`, kept in every shot of the take;
  people who never speak get none. Write the voice before the tag the first time (age, gender, pitch, timbre, pace,
  accent: copy it from `bible/voices.md` when the film has one) and the delivery around it; the words go inside
  `<d>[English] ...</d>`, verbatim, ending with . ? or !. With reference pictures, tie the id to the subject:
  `<Subject 1> (S1) leans on the track guard and says in a deep, gravelly bass, slowly, <d>[English] Pin's bent. Again.</d>`
  then `<Subject 2> (S2) answers in a low, clear, unhurried alto without looking up, <d>[English] Then straighten it.</d>`
- Turns follow the order of the text; give each speaker's line in the shot where we see them say it (a cut at
  `[Shot 2] At 00:04.000, the camera cuts to ...` to the listener or the next speaker). Short lines: about 2 words per
  second at most, with pauses; a 10 s take holds 2-4 short lines.
- Off-screen voice: `... (S1) says in an off-screen voice, <d>[English] ...</d>` and say whose lips stay closed on
  screen. A line that crosses a cut: say that the audio continues across the cut.
- Dialogue and lyrics never go into `overall_soundscape:` (ambience, action sounds, breaths) or `non_diegetic_music:`
  (write `N/A` when the editor will score the film).
- The same voice in every take: the same voice words every time; a Ref2VA continuation (`--video` tail with sound)
  carries the voice of its tail into the new take, the best way to keep a conversation going across takes.
- Check every take with lines: `film speech TAKE` (transcript, each scripted line found or not, with times), `film
  voice check TAKE` when the film has reference voices (`bible/voices/`: is each line in its character's voice?), and
  look at the mouths on a full-rate strip while they speak. A right line in a drifted voice: `film voice fix`. Re-take with another seed or a simpler line when a line is
  garbled, said by the wrong person, or the lips do not move.

## Routine for every H3 shot
1. **Once per character**: `film h3 cast NAME --from` your best Blender render of them (lit portrait; add a costume
   still) and `--look` in words; open sheet.jpg; remake with another seed until face, hair and costume are right. Use
   the same sheet for every shot: identity, costume and props then stay the same from take to take.
2. **The take**: `film h3 ref2va --cast NAME ...` (or fl2va from a restyled Blender frame, below); several seeds.
3. **Check**: `film h3 check TAKE --cast NAME [--people N] [--first FRAME]`, open its sheet, then review it like a render.
4. **Fit it into the cut**: `film h3 match TAKE --like NEIGHBOUR --at T --out SHOT.mp4` and register it with
   `film shots add`. Before each critic review, `film shots sheet --video /work/film.mp4` and look at every Blender/H3
   cut for costume, props, light, screen direction and geography.

## Patterns that combine the two (choose per shot, test, keep what is better)
- **H3 close-ups from Blender references**: render Alice (and the set) in Blender as she is in the film, at the angle and
  light of the shot; optionally restyle that frame to photographic with `film h3 image` (keep the layout; put her face
  from a portrait in); give it to ref2va or fl2va as the reference/first frame for a close-up where a living face matters.
- **Blender start, H3 continuation**: render the first seconds of a shot in Blender (exact staging and contact), cut the
  end with `film h3 tail`, and let ref2va continue it where natural motion, faces and atmosphere matter more than exact
  choreography. The join is invisible when the continuation starts from the tail.
- **H3 shot, Blender insert**: let H3 carry atmosphere and faces, and cut to Blender for the precise beat (the grab, the
  impact, the fall), matching screen direction, light and grade at each cut.
- **Moving wides with H3**: for a wide shot without exact choreography (a street with traffic, smoke over the city,
  a quay), render the Blender layout's first and last frames, restyle both with `film h3 restyle` (same seed), and make
  it with `film h3 fl2va --first A.png --last B.png`; check it with `film h3 check --first A.png`. Keep Blender (with a
  restyled matte painting for the distance, see the render skill) where the wide carries a precise action or count.
- Keep Blender for shots H3 fails at; keep H3 only where it beats Blender in your review (faces, hair, motion, look).

## Review
Every H3 output goes through `film h3 check`, then `film sheets`, `film faces`, `film motion` and `film strip` like a render: identity drift,
extra people, merging bodies, morphing props, frozen stretches, and space faults: warping or breathing walls and
stairs, bending lines, backgrounds sliding against the people, feet sliding or floating above the floor. Several seeds per shot; pick the best. Record in notes.md
the jobs (from /work/h3/jobs.jsonl) behind every H3 shot in the film.
