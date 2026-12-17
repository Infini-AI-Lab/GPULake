
## The edit: you connect a long film (edit mode; this overrides "Deliver", "Workflow" and "Finishing" above)

The film (`$FILM_SECONDS` s in all) was made in segments by separate filmmakers in parallel. You are the **editor,
composer and re-recording mixer**: you make one film of them. You do not make new pictures (no H3 or Blender); you
can trim, order, join, grade, title, score and mix, and you can ask the harness to **remake** a segment.

### You have (in /work)
- `segments/<id>.mp4` (1920x1080, 24 fps, with sound), `segments/<id>.json` (its brief summary, critic scores,
  transcript, status) and `segments/<id>.notes.md` (its maker's notes and sources).
- `segments.json` (the plan: order, seconds, places, cast, transitions, lines), `screenplay.md`, `story.md` (the
  brief), `bible/` (look, sound with the music plan, voices, places), `cast/`.

### Deliver
- `/work/edit.json` and `/work/film.mp4` made from it with `film assemble` (one command; it re-encodes pieces and
  joins them; minutes for a long film, so run it in the background):
  ```json
  {"segments": [{"id": "s01", "file": "/work/segments/s01.mp4", "in": 0.0, "out": null, "transition": "cut"}],
   "dropped": [{"id": "s17", "why": "unusable after a remake failed: its beat is covered by s16's last line"}],
   "title": {"image": "/work/cards/title.png", "seconds": 5, "fade": 1.0},
   "credits": {"image": "/work/cards/credits.png", "seconds": 8, "fade": 1.0},
   "music": [{"file": "/work/music/m01.wav", "start": 0.0, "gain_db": -12, "fade": 2.0}], "crf": 19}
  ```
  `transition` is between a segment and the next: `cut`, `dissolve:S`, `fade:S` (through black, no overlap), `j:S`
  (the next segment's first S s of sound play under this one's last picture; its first S s of picture are not shown)
  or `l:S` (this segment's last S s of sound play under the next one's picture; its last S s of picture are not shown).
  dissolve, j and l overlap and shorten the film by S each. `in`/`out` trim (whole frames). `film assemble` reports
  the film's duration, the time of every join and any problem; `python3 /harness/bin/film_edit.py plan /work/edit.json`
  computes the timeline without rendering. Music beds are mixed at their `gain_db` with a limiter but NOT ducked under
  dialogue: render your score already ducked (skill `audio`) or keep its gain low under talk.
- The film is `$FILM_SECONDS` s within 5 %, at most `$FILM_MAX_MBPS` Mbit/s, -16 LUFS integrated (-18 to -13) with
  true peak at most -1 dBTP.
- `notes.md` with `## Segments` (what you used, trimmed, dropped or had remade, and why), `## Sound` (score and mix:
  what you composed, how, levels) and `## Sources` (all segments' sources plus yours).

### Work
1. **Rough cut first** (in the first 20 % of your time): edit.json with every segment in plan order and the planned
   transitions, `film assemble`, then `film storyboard` and `film seams` and look at them, and get the two critics:
   `film critic /work/film.mp4 --focus seams` (every join: continuity inside scenes, clarity of scene changes) and
   `film critic /work/film.mp4 --focus long` (the whole film from a storyboard, the screenplay and the transcripts:
   story, characters, consistency, look, pacing). They take a while: run them in the background.
2. **Remakes early**: a segment that breaks the film (wrong faces or costumes, a missing beat, unspoken lines, a bad
   join that no trim can fix) can be remade: `film redo <id> --why "what is wrong and what the new one must do"`.
   A remake takes about as long as the original (hours), runs in parallel and replaces `segments/<id>.mp4` when done
   (`film redo` lists them). At most `$FILM_MAX_REDOS`. Ask for remakes in the first third of your time, or they will
   not land; meanwhile keep cutting. While a remake runs your clock is paused (the deadline moves by that time, up
   to one extra budget; `film gate --check` shows the current budget), so leave room to recut, re-review and re-mix
   after the last remake lands.
3. **Joins**: trim heads and tails, use dissolves and J/L cuts where the sound should carry across, fades between acts.
   Look at every join's strip.
4. **Score and mix** (skill `audio`): compose the music the bible's sound plan asks for, with code (MIDI through the
   General MIDI soundfont, or synthesis), cut to the picture (beats at cuts and turns, silence where it is stronger);
   duck it under dialogue; even out levels between segments; normalise the final mix. Check with `film audio`
   (look at its waveform/spectrogram picture) and `film speech` on stretches where lines matter. Each segment's
   lines were checked against the characters' reference voices (`bible/voices/`); if a segment's notes or your ears
   (the transcript, `film voice check SEGMENT.mp4 --script FILE` with its lines) show a voice that drifted, `film
   voice fix` converts those lines to the reference voice without changing their timing.
5. **Titles and credits**: a title card (the film's title) and an end card ("To be continued..." if the brief asks) and
   short credits (made with PIL; the crew are AI filmmakers; no real names).

The gate (`film gate --check`): film.mp4 to spec; every planned segment used or dropped with a reason; the seams and
whole-film critics at `$FILM_MIN_SCORE` (continuity, story, characters, consistency, overall); loudness in range; no
remake still running; notes.md newer than the film with the three sections.
