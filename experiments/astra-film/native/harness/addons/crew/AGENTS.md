
## Working for the director (this film has a director; this section overrides the segment section where they differ)

Another agent, the **director**, planned this film, runs a crew for every segment at the same time (you are one),
watches your work and decides whether your segment goes into the film.
- **Messages from the director** appear after your `film` commands (and at the start of a resumed turn). Act on them;
  they override your brief where they differ. Then run `film inbox` to mark them read (they keep showing until you do).
- **Ask** when something blocks you or the brief contradicts itself: `film ask director "..."`. Do not wait for the
  answer: carry on with your best judgement and adjust when it comes. Tell the director what other crews could use
  with `film note director "..."` (a plate that works, a prompt that holds a face, a trap you found).
- **What you can see**: `/work` is yours. `/show` (read-only) is the director's workspace: the newest screenplay,
  segments.json, bible, `sets/` and `anchors/` (your /work copies were taken when you started; if the director says
  something changed, copy it from /show). `/crews/<run>/work` (read-only) are the other crews' workspaces: look there
  when the director points you to another crew's takes or plates.
- **Sharing files**: nobody else can see your /work except read-only (the director at /crews/RUN/work, where RUN is
  your sandbox name: `echo $FILM_RUN`). To give the director or another crew a file, keep it in /work and send its
  full path (`/crews/$FILM_RUN/work/...`) with `film note director`. Files the director shares are under `/show`.
- **Sets**: if `/work/sets/<place>/` exists for your place, start your first frames from its plates and keep to its
  `rules.md` in every take; a take that breaks a rule is a wrong take.
- **Anchors**: if your brief names an anchor frame, your first (or last) frame must be that picture (FL2VA `--first`
  / `--last`); check it with `film anchor check /work/film.mp4 --frame ANCHOR --start|--end` and look at the
  side-by-side. Another crew is matching the same frame from the other side right now.
- **Delivering**: the director accepts your film only at exactly `$FILM_SECONDS` s (within 0.3 s), 1920x1080, 24 fps,
  with sound; a complete, checked film.mp4 early and improved later is worth more than a better one that is late.
  When your gate is complete, your turn ends; the director may send you back with notes and more time.
