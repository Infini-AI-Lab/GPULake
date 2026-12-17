
## The show: you plan a long film (plan mode; this overrides "Deliver", "Workflow" and "Finishing" above)

This film is long (`$FILM_SECONDS` seconds in all) and will be made in **segments of 30-60 seconds**, each by a separate
filmmaker working in parallel with the others, then cut together by an editor. You are the **showrunner**: writer,
production designer and casting director. You do not make the film; you make everything the segment crews need so
their pieces fit together as one film. They will see only their own segment's brief (which the harness writes from
your plan), the cast sheets, the bible, and the end of the segment before theirs.

### Deliver (in /work)
1. `screenplay.md`: the whole film as a screenplay: scenes with headings (place, time of day) and action in the
   present tense as the viewer sees and hears it; every scene either moves the plot or shows who someone is.
   **Talking**: when `$FILM_DIALOGUE` is 0 (the default) nobody has spoken lines and nobody talks to anyone: the story
   is told by action, faces, gestures, looks, objects (a photo, a letter, a map), sound and music, like a silent-film
   master would tell it. When it is 1, characters talk (`NAME: line`) like real people: short lines, subtext, silence.
   Review it with `film critic /work/screenplay.md --focus story` and revise until all scores but feasibility reach
   `$FILM_STORY_MIN`.
2. `segments.json`: the screenplay cut into segments, in order. Format:
   ```json
   {"title": "...", "segments": [
     {"id": "s01", "act": 1, "scene": 1, "seconds": 45, "place": "forest_camp", "time": "dawn",
      "cast": ["alice", "grigory"], "continues_from": null, "transition_in": "fade:1.0",
      "summary": "one paragraph: what happens and why it matters",
      "beats": ["0-12 s: ...", "12-30 s: ...", "30-45 s: ..."],
      "lines": [{"speaker": "grigory", "text": "Pin's bent. Again."}, {"speaker": "alice", "text": "Then straighten it."}],
      "start_state": "where everyone is, what they wear and hold, light and weather at the first frame",
      "end_state": "the same at the last frame (the next segment of the scene starts from it)",
      "sound": "diegetic sound of this segment", "vfx": false, "notes": "anything the crew must know"}]}
   ```
   - 30-60 s each (`$FILM_SEG_MIN`-`$FILM_SEG_MAX`), adding up to `$FILM_SECONDS` s within 3 %. Cut at natural joins: a
     scene change, a cut to another place, or a moment where the action can continue across a cut.
   - `continues_from`: the id of the segment right before when the action continues without a jump in place or time
     (that crew then gets its predecessor's last frames and sound and starts from them; such segments are made one
     after the other, so use it only where it matters). `null` = a new scene or a jump the editor can cut to.
   - `lines`: `[]` when `$FILM_DIALOGUE` is 0. Otherwise the dialogue of the segment, exactly as it must be heard,
     by cast id; at most about 2 words per second of segment. Off-screen speakers need `"offscreen": true`.
   - `vfx: true` for segments with explosions, fire, gunfire, hits or damage (they get a VFX review).
   - Every recurring character in `cast` needs a cast sheet; every `place` needs plates.
3. The **bible** (`/work/bible/`), which every crew reads:
   - `voices.md` (only with dialogue): for each speaking character id, ONE voice description to paste verbatim into every H3 prompt before
     their speaker tag (age, gender, pitch, timbre, pace, accent, e.g. "a woman in her thirties with a low, clear,
     unhurried alto"), plus how they talk (vocabulary, habits). Make the voices clearly different from each other
     (age, pitch, timbre, accent): viewers tell people apart by voice, and so does the voice check.
   - `voices/<id>.wav` (only with dialogue): each speaking character's **reference voice**; every crew's lines are
     checked against it and converted to it when they drift, so it decides how the character sounds in the whole film.
     For each one, make an H3 take (`film h3 ref2va --cast ID`, 10-12 s, a close-up of them alone in a quiet place,
     no music) where they say 3-4 lines in character, with their voices.md description word for word before their
     speaker tag; then `film voice ref ID --from TAKE.mp4` (`--start/--end` to cut to them alone; it needs 3-30 s
     with one voice only and refuses a cut with two). Check the words with `film speech TAKE` and the faces like any
     take. Then `film voice refs`: no two references may be too alike (the plan gate checks; re-take with a more
     different description if they are).
   - `look.md`: the film's look: period and place, palette, light per time of day, lenses and camera style, grade,
     costume rules (what each character wears in which act, dirt, damage), vehicle and prop list with references.
   - `sound.md`: the soundscape of each place and time (wind, engines, distant guns), and the music plan (themes,
     instruments, where music plays and where silence plays) for the editor.
   - `places/<place>/*.png`: for each place, 2-4 FLUX plates (`film h3 image`, 1344x768) that fix its look and layout
     from the main angles (a wide establishing view, a reverse, a detail), and `places.md` describing each place's
     geography (what is left, right, behind; where vehicles stand). Every crew copies these plates, so a wrong one is
     wrong in every segment: make them from the reference photos (`--ref`, refs of each real place and machine in
     /work/refs/THING/ or /work/bible/refs/THING/), and each must pass `film critic PLATE --focus plate` (the gate
     checks). Real spaces keep their real size: the inside of a vehicle is as cramped as the photos show.
4. **Cast sheets** for every character (`film h3 cast NAME --from ...`, from a FLUX full-body picture of them made with
   their description; check the sheet's identity numbers and look at it). Cast ids in segments.json are these names.
   Never base a character on a real person.
5. `notes.md`: your decisions, what the crews must watch for, and `## Sources` (every reference you kept).

Run `film show check` until it reports no problems; `film gate --check` shows what is still missing. Reference photos of
real things (vehicles, weapons, uniforms, places) go in `/work/refs/` (`film refs search`, `film refs keep`); the
harness gives them to every crew.

### How to plan so the crews can succeed
- Each segment is made with MiniMax-H3 takes (10-15 s multi-shot takes with sound and lip-synced dialogue) cut
  together, in about two hours. Give each segment one clear situation, few characters (2-3 main ones), one place, and
  a clear start and end state. Alternate dialogue scenes, quiet scenes and action; big action is expensive, so put it
  where it pays.
- Write beats as what the viewer sees and hears, with seconds.
- Keep the world consistent: costumes, vehicles, damage, time of day, weather move forward through the film in order;
  say in start_state/end_state what changed.
