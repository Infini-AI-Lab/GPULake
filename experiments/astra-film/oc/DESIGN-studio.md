# Studio harness (v2): reflection on v1 and the new design

2026-12-17. Replaces the segment-based harnesses (`long.py`, `director.py` phase 1). Same services (H3 router on
lovelace L40 6-9, astra-media), same agent runtime (OpenCode + DeepSeek V4.1 flash via OpenRouter), same `film` tools
underneath. Designed so the render queue can later move to gpulake rentals (users without GPUs).

---

## Part A. Reflection: why v1 plateaued

Evidence: iwdlg1 (long.py, 10.4 h) and iwdir1 (director + 5 crews, 6.0 h, ended on budget), same story and seed plan.

### A1. The unit of work was wrong
A *segment* (30-60 s) was a mini-film: its own plates, takes, voice fixing, edit, encode, gate and critics, run by an
agent that saw only its part. So:
- **Craft was duplicated five times**, and so were the lessons: every crew rediscovered that the plate critic fails
  whole-room wides (s02 spent 33 min in plate reviews; s02/s04/s05 had 0 takes after the first hour).
- **Continuity was fought at the boundaries** (anchors, seams critic, regrading) instead of designed in. Seams critic
  stayed at 3-5 even after the director's fixes; the left-hand man changed person across s01-s03.
- **Length was a negotiation**: each crew delivered "about" its length; the film came out 176 s for 180.
Real productions split work by *shot* and keep *one* script, one look book and one cut.

### A2. Consistency by rejection, not by construction
Cast sheets existed, but sets and wardrobe were never locked. Each crew made its own plates: **110 FLUX images vs 40
H3 videos** in iwdir1. Portholes the bible forbids appeared in s02 (after the redo), s03 and s05, because nothing
attached the same set picture and the same negative rules to every generation. Critics caught some of it, after the
fact, at high cost.

### A3. The LLM did the machine's work
Crews spent most of their tool time sleeping, polling the H3 queue and running ffmpeg. Per crew: wait/sleep 17-47 min,
H3 waits up to 33 min, 40-50 ffmpeg/build calls. The director made 128 edit/build calls. Median H3 submit-to-file time
was 16.5 min, and an agent sat (and re-read its context) through all of it.

### A4. Contexts grew without bound
Per step, the median context was **170-195k tokens** (first step ~20k); 207-428 steps per agent; 33-87 M tokens per
agent. DeepSeek flash is cheap, so $ stayed low, but the latency per step (10-15 s) and the quality of attention
suffer, and the director cost $0.93 mostly by re-reading.

### A5. Noisy judges as hard gates
The same film scored consistency 8 on one critic run and 5 on a near-identical cut. Single critic samples gated
progress and made agents thrash. Hard gates should be deterministic; LLM judgment should be comparative and repeated.

### A6. Coordination by messages between sandboxes
Separate sandboxes per crew forced file sharing through read-only mounts and paths (`/show`, `/crews/RUN/work`);
the director gave a wrong path within 10 minutes. Messaging worked, but it was solving a problem the layout created.

### A6b. Nothing guaranteed where a shot came from
The King Tiger binocular insert at 1:43-1:45 of iwdir1 is a hand-made 2D collage, not a render: s04's 12 FLUX
binocular plates all failed review, so the crew pasted a cut-out tank onto a FLUX background, and in the edit the
director rebuilt it with PIL (`build_edit/make_tank_sprite.py`, `make_ins.py`): a real Tiger II photo
(`bible/refs/tiger-ii/03.jpg`) cut out by a colour threshold, whitened, pasted flat with drawn infantry silhouettes,
a push-in and a round mask. No light, perspective or motion integration, so it reads as CG. Agents could splice any
file into the cut, and the critics only called the tank "small / not boxy". v2: the cut is built only from checked
takes of the render queue (enforced by the cut builder; a hand-changed `cut/film.mp4` is rebuilt at finish).

### A7. What v1 got right (keep)
- The director's judgment was good when it had the material: contact sheets + speech checks before accepting, precise
  reshoot notes, sharing passed plates, time management.
- Tools as hard rules (accept checks length/format/audio; plate gate) beat rules in prose.
- The `film` tool layer (H3 submit/get, FLUX, voice fix, speech, identity, critic, `film_edit` assembly) works.
- Supervisor outside the LLM (restarts, events, accounting).

---

## Part B. Design principles of v2

1. **One film, one timeline.** A shot list with exact durations (`timeline.json`) is the single source of truth from
   the first hour. Its length *is* the film's length. Everything hangs off shot ids.
2. **Consistency by construction.** A locked **look book** (cast, wardrobe, sets with approved plates, global rules and
   negatives). The tools attach the right book pictures and rules to every generation; agents cannot forget them.
3. **Agents decide, the machine does.** Rendering, waiting, downloading, voice fixing, line checks, identity checks,
   strips, assembly, mixing, loudness and encoding are deterministic and run by the studio daemon. Agents write shots
   and prompts, choose takes, judge, and give notes.
4. **Small, fresh contexts.** Every piece of agent work is a short task with a fresh session and only the inputs it
   needs (target < 40k tokens). The director's memory is files (timeline, board, decisions), not a transcript.
5. **Event-driven, never sleeping.** No agent runs while GPUs work. The daemon starts a task when its inputs are ready.
6. **Gates you can trust.** Deterministic hard checks (length, lines, voices, faces, format). LLM critics are
   comparative (take A vs B, keyframe vs book) or repeated (median of 3) and advise the director.
7. **Compute is scheduled, not grabbed.** One render queue with priorities and a GPU-seconds ledger; the director sets
   priorities and budgets. Backend: H3 router now, gpulake jobs later (same interface).

---

## Part C. Architecture

```
 host:  studio.py start|status|stop|resume  (launch, watch, copy final)  -> shows/NAME/
 one sandbox container per film (4 CPUs, no GPU):
   studiod  (python daemon, the scheduler; the container's main process)
     ├─ render queue  -> H3 router (/v1/videos, /generate)       [later: gpulake jobs]
     ├─ post-processor -> astra-media (voice fix, whisper, ecapa) + ffmpeg (2 threads)
     ├─ task runner   -> `opencode run` sessions: director turns, shot workers (fresh, own data dir)
     └─ board writer  -> /work/board.md, /work/state.json, cost/GPU ledger
   /work  (one workspace, shared by every agent; workers write only under their shot dir)
```

### C1. Workspace
```
/work/story.md, screenplay.md                  seeded or written in development
/work/timeline.json                            THE shot list (schema C2); edited only via `studio` commands
/work/book/look.md                             period, palette/grade, lens, global negatives ("no portholes")
/work/book/cast/<id>/{front,three_quarter,profile,full_body}.png, cast.json, wardrobe.md
/work/book/voices/<id>.wav                     reference voices
/work/book/sets/<set>/rules.md                 what the place is and is not (layout, light, props, negatives)
/work/book/sets/<set>/plates/<angle>.png       approved plates (e.g. wide, left_bench, right_bench, hatch_up)
/work/book/sets/<set>/refs/                    real-photo references
/work/shots/<id>/key/  k1.png k2.png ... key.png (approved), key.json
/work/shots/<id>/takes/ t1.mp4 t1.fixed.mp4 t1.json t1.strip.jpg ...
/work/shots/<id>/pick.json                      chosen take + in/out
/work/cut/film.mp4, edit.json, storyboard.jpg, review/
/work/board.md, state.json, decisions.md, events.jsonl
```

### C2. `timeline.json`
```json
{"target_s": 180, "fps": 24, "title_s": 4, "end_s": 6,
 "scenes": [{"id": "A", "set": "tank_interior", "time": "night", "summary": "..."}],
 "shots": [{"id": "A03", "scene": "A", "dur": 6.5,
            "set": "tank_interior", "plate": "left_bench",
            "cast": ["lev", "alice"],
            "lines": [{"speaker": "lev", "text": "One line is enough, Lev."}],
            "action": "Lev writes, Alice watches him over the lamp",
            "camera": "medium two-shot, slow push-in",
            "mode": "fl2va", "continues": null,
            "status": "planned", "priority": 2, "notes": []}]}
```
Shot length 2-10 s (H3 renders dur + 1 s handle). `continues: "A02"` = a continuous action across a cut-free join:
the worker gets A02's picked last frame as the keyframe.

`studio timeline check` (hard): durations + cards = target ± 0.25 s; every screenplay line in exactly one shot, in
order; speech rate ≤ 2.5 words/s per shot; every set/plate/cast id exists in the book; continuity chains valid.

### C3. Stages and their gates (the daemon moves on when a gate passes)
| Stage | Who | Output | Gate (hard) |
|---|---|---|---|
| 1 Development | director | timeline.json, look.md, set rules | `timeline check` passes |
| 2 Book | director + plate tasks | approved plates per set/angle; wardrobe.md | each set's plates approved (critic plate, median of 3, or director override with reason); voices pass |
| 3 Storyboard | keyframe tasks (parallel) | key.png per shot | every shot has a key (or is `ref2va`/`continues`); director approves the **storyboard sheet** (all keyframes in order, one image) |
| 4 Shoot | daemon + pick tasks | takes, auto checks, pick.json | each shot picked: lines found, voices ok, faces = cast, length ≥ dur; or director accepts with written flaws |
| 5 Cut | daemon | cut/film.mp4 (auto from timeline + picks), storyboard | length = target ± 0.25 s, all lines heard (≥ N-1), loudness |
| 6 Review loop | director | notes → shots back to stage 3/4 | until budget or director `studio finish` with critic median ≥ min |

Stages overlap where safe: shooting of a shot starts as soon as its keyframe is approved *and* the storyboard is
approved; the cut is rebuilt automatically whenever a pick changes.

### C4. Agents
- **Director** (event-driven turns; a fresh session per turn, resumed with a compact brief): reads `board.md`,
  `decisions.md` tail and the events; acts with `studio` commands; writes a decision line per decision; ends the turn.
  Woken by the daemon on: stage gates ready for approval, blocked tasks, cut ready, critic results, budget marks,
  and a 30-minute heartbeat. Playbook ≤ 6 KB.
- **Plate task** (book): one set angle: write the FLUX prompt from rules + refs, generate 3 seeds, look, pick, submit to
  review. Output `plates/<angle>.png` or "blocked: why".
- **Keyframe task**: one shot: compose from the set plate + cast front views (≤ 4 refs, attached by the tool), 2-3
  seeds, pick by looking, write `key.json` (prompt, seed, why).
- **Shoot task**: one shot: write the H3 prompt (speaker format, lines verbatim, camera, the book's negatives are added
  by the tool), choose seeds/count (default 3 takes), submit; ends immediately.
- **Pick task**: one shot, when its takes are post-processed: look at strips + check results, pick a take with in/out,
  or ask for a retake with a changed prompt (max 2 rounds before it goes to the director).
- All task sessions: fresh OpenCode session, own data dir, ~3 KB task playbook + the shot's inputs inlined, a wall
  timeout (10 min), at most `MAX_TASKS` (default 6) at once. Output is a JSON file the daemon validates.

### C5. Daemon (`studiod`)
- Loop every 5 s: harvest finished renders, run post-processing, start ready tasks within limits, rebuild the board,
  decide director wake-ups, write the ledger.
- **Render queue**: `submit(kind, body, shot, priority)` → H3 router; tracks job → output; at most `MAX_INFLIGHT`
  (default 2 × GPUs); priority = director's shot priority, retakes after first takes.
- **Post-processing per take** (no LLM): download → 1920x1080 proxy strip (8 frames) → if lines: `film voice fix`
  (astra-media) → `film speech` against the shot's lines → `film voice check` → `film identity --cast` → result json.
- **Cut builder**: timeline + picks → `edit.json` (cuts, title/end cards, music bed) → `film_edit.assemble` (2 threads)
  → `film speech` on the whole film → storyboard sheet.
- **Ledger**: per shot GPU-seconds (from job times), per agent tokens and $, stage times; written to the board.
- Crash safety: all state in `/work/state.json` + files; restart resumes.

### C6. The `studio` CLI (what agents call)
```
studio board                                 the compact state (also /work/board.md)
studio timeline check|show [ID]|set ID key=value ...|add ...|rm ID|split ID AT|lines
studio book plate SET ANGLE --prompt-file P [--seeds 3]   -> candidates; studio book approve SET ANGLE FILE
studio book sheet                            all approved plates + cast in one image
studio key make ID --prompt-file P [--seeds 3]  (refs attached from timeline + book)
studio key approve ID FILE | studio storyboard [--approve]
studio take submit ID --prompt-file P [--n 3]   studio take list ID   studio pick ID TAKE [--in S] [--out S]
studio retake ID --note "..."                studio accept ID --flaws "..."
studio note ID "..."  (director → shot; puts the shot back in the queue at the right stage)
studio cut [--build] | studio critic [--focus film|seams|story] [--n 3]
studio priority ID N | studio finish
```

### C7. Budgets (3-min film, today's 4 L40s)
| Stage | Wall budget | Work |
|---|---|---|
| Development | 0:30 (seeded plan: 0:15) | ~30 shots |
| Book | 0:45 | ~3 sets × 3 angles; 4 cast (seeded) |
| Storyboard | 0:30 | 30 keys × 3 seeds FLUX ≈ 90 images |
| Shoot | 2:00 | 30 shots × 3 takes ≈ 90 H3 jobs ≈ 0.5-1 GPU-h per 10 jobs → 4 GPUs fit in ~2 h |
| Cut + review | 1:00 | 1-2 retake rounds on the worst 5-8 shots |
| **Total** | **≤ 5 h** | |

### C8. How we judge v2 (same story, same seed plan)
Wall ≤ 5 h; length exactly 180 ± 0.25 s; lines ≥ 35/36; consistency (critic median of 3) ≥ 7; no portholes or
wardrobe changes on the storyboard sheet; LLM $ ≤ $3; median agent context < 40k tokens; operator interventions 0.

### C9. What is reused vs new
- Reused unchanged: `film` (h3 submit/get/image, voice, speech, identity, critic), `film_edit.py`, astra-media, H3
  router, the OpenCode image `astra-oc:latest`, `oc_config.py` pattern, cast sheets and voices from the seed.
- New: `studiod` + `studio` CLI (`harness/studio/`), task playbooks, host launcher `~/astra-oc/studio.py`.
- Retired for v2: segments, crews, anchors, seams critic as a gate, the 46 KB accreted playbook.

### C10. Risks
1. **Cuts between independently rendered shots** may jump in ambience and grade: the cut builder adds a scene room-tone
   bed under each scene and `film h3 match`-style grade matching to the scene's first pick.
2. **Fresh sessions lose nuance**: each task gets the shot's notes history; the director's decisions.md is the memory.
3. **H3 composition drift from keyframes** (fl2va): measured in the pilot; fallback `ref2va` with plate + cast.
4. **Daemon complexity**: keep it a single file, restartable, with a dry-run mode for tests (fake renderer).

---

## Part D. Pilot stpilot1 (2026-12-17): opening scenes, 40 s, 5 lines, 2.5 h budget

| | Result |
|---|---|
| Wall | 2.38 h (development 0:05, book 0:53, storyboard 0:25, shoot+review 1:00) |
| Length | 40.0 s exactly; 12 shots; every shot a checked pool take |
| Lines | 5/5 heard in the cut |
| LLM | $0.95, 47.7 M tokens, 103 tasks; median context per step 25.9k (p90 56k) vs 170-195k in v1 |
| Critic (film, 3 runs) | overall 3/5/6 (median 5), faces 5, look 7, motion 4, space 4, story 4 |
| Renders | 39 done, 105 failed (harness bug: takes under the pool's 5 s minimum) |

Mechanics worked: exact length, lines, one workspace, no lost shots, provenance, small contexts, the director
caught keyframe faults on the storyboard (double spectacles, sleeve patch, rivets) and fixed line windows in review.

What did not:
1. **Sets**: FLUX plates of the tank interior are a bright, roomy, riveted box (the wide) and a round dome (the
   two-shot): consistent within an angle, inconsistent across angles, and not a T-34. 183 candidates; the director
   overrode the plate reviews to approve them. Critics: "three alternating interiors", wrong breech, wrong exterior tank.
2. **Slideshow**: 2-5 s single-shot takes from still keyframes give little motion (critic motion 4). Known since
   2026-12-08: H3 makes 5-7x more motion in 10-15 s multi-shot takes ([Shot N] format).
3. **Harness bugs** (fixed after the pilot): take length under the pool minimum (silent failures, 5-6 rounds per
   shot), failed rounds not counted, "nothing to fix" counted as a voice problem, em dash crashing the storyboard
   sheet, plate reviews judged against the whole set's rules.

Next (v2.1):
- **Beats, not shots, as the render unit**: a beat = one H3 take of 8-11 s with 2-3 internal camera shots in H3's
  [Shot N] format; the timeline keeps shots for the edit, grouped into beats for rendering.
- **Sets from geometry**: a simple 3D blockout per set (Blender, on a GPU job), fixed cameras per angle, rendered and
  restyled photographic (`film h3 restyle`, layout kept, edge_f1 reported) -> plates that agree across angles.
  Earlier proxy3d experiment: 6/8 shots passed vs 0/8 with H3 alone.
- Real-photo references attached to plates of real things (T-34/85 interior, exterior).

## Part E. v2.1 (built 2026-12-17 night, after the pilot)

User decisions: reference photos may generally be searched for and used; Blender 3D may be used wherever
consistency matters.
- **Shots are H3 takes of 4-10 s** (rendered 5-11 s; the pool's minimum is 5 s), usually 6-10 s with 2-3 internal
  camera cuts (`cuts: [{at, camera, action}]`, written as [Shot N] At 00:0X in the prompt). The edit uses the whole
  take; the cuts happen inside it. Short inserts become cuts inside a take.
- **References everywhere**: `film refs search/keep` (Commons, Openverse), web search (OpenCode websearch/webfetch,
  Exa enabled) + `studio refs add URL --as THING/NAME --page ...` (downloads, records the source in
  /work/refs/sources.jsonl). `--ref` on plates, keyframes and ref2va takes, `refs` per shot, `--only` to choose
  exactly 4 pictures (the tools refuse more than 4 instead of dropping one).
- **3D blockouts**: `book/sets/<set>/set.json {"blockout": true}` -> a **set task** writes `scene.py` with
  `/harness/studio/blockout.py` (box, cylinder, tube, lamp, person stand-ins, named cameras, real scale) and runs
  `studio set render SET` (Blender Cycles in a gpulake job: every camera + a plan view from above; ~60 s on an L40
  for 3 angles). Plate tasks then make the plates with `studio set restyle SET ANGLE` (FLUX restyle, layout kept,
  edge_f1). Plates of a blockout set wait for its renders. The sandbox now has gpurun (gpulake docker-args).
- Fixes from the pilot: 5 s minimum take, render errors recorded and escalated, failed rounds counted, voice-fix
  "nothing to fix" not a problem, storyboard font, plate reviews judged against the angle's own description.

## Part F. Pilot stpilot2 (v2.1, 2026-12-17/18): same 40 s, 3 h budget

| | stpilot1 (v2) | stpilot2 (v2.1) |
|---|---|---|
| Wall | 2.38 h | 3.00 h (time up; film was final at 02:25, the rest was waiting for the CPU encode) |
| Shots | 12 single shots, 2-5 s | 6 takes of 5-7 s with internal cuts |
| Renders | 39 done / 105 failed | 21 done / 0 failed; 5 of 6 shots picked in round 1 |
| Lines | 5/5 | 5/5 |
| LLM | $0.95, 47.7 M tok, 103 tasks | $0.73, 38.4 M tok, 43 tasks; median context 36.9k (p90 82k) |
| GPU | - | 237 GPU-min (H3 pool + Blender + FLUX) |
| Critic median (3 runs) | overall 5, motion 4, faces 5, look 7, space 4, story 4 | overall 5, motion 6, faces 7, look 6, space 6, story 6, readability 6; objects 4, photoreal 4, scale 5 |

Stage times (EST): development 23:56-00:01, book 00:01-01:09 (68 min), storyboard 01:09-01:17, shoot 01:17-02:01
(44 min to the first full cut), review 02:01-02:56.

What worked:
- **One room across angles.** The Blender blockout (director-written, 170 objects, 4 cameras + plan, 96 s OPTIX
  render) restyled through FLUX gives the same turret in every interior shot: lamp left, shell rack behind,
  same breech. The stpilot1 "three alternating interiors" problem is gone (critic space 4 -> 6).
- **Longer takes**: motion 4 -> 6; faces 5 -> 7 (fewer, longer shots from approved keys).
- Render failures 105 -> 0 (5 s minimum).

What did not:
1. **The blockout locked in a wrong set.** All three critics: a white, fuselage-like curved hull, a twin-barrel gun,
   half-size shells, an armchair: not a T-34/85 fighting compartment (objects 4, photoreal 4, scale 5). The
   restyle kept the blockout's clean pale surfaces. Consistency is now solved; correctness of the set is the gap.
   Next: the set task must start from reference photos and dimensions of the real thing (turret ring ~1.6 m,
   single ZiS-S-53 breech, sling seats, dark worn paint) and the plate review must compare against those refs,
   not only the rules text. Restyle prompt should ask for dark, worn, lamp-lit metal.
2. **Book stage 68 min**: the first set tasks ran out of output (fixed: output cap 64k, variant medium); all 5 plate
   tasks hit the 2-try limit and the director made/approved the plates itself at 01:08.
3. **The cut encode starved on the CPU.** `film_edit.py assemble` (libx264, 2 jobs) under host memory pressure
   (105 GB free of 1.5 TB, swap full, 547 GB of other users' /dev/shm) spent >99% of its time in the kernel:
   200-400 threads per ffmpeg (sized from 96 host cores, not the 2-CPU quota), stime 1016 s vs utime 1.8 s for a
   6 s chunk; 3 s title card >6 min; the whole 40 s took ~50 min, and two critic runs timed out. The final
   pick (s06 t4) only reached the cut at 02:59, after the deadline.
   Fixed (2026-12-18):
   - `studio.py build_cut` now calls `film assemble`, which encodes on an L40 (NVENC, gpulake job on lovelace)
     and only falls back to 2 CPU threads when no L40 is free (an event says so). Same edit: 33 s end to end
     (15.7 s encode, job J481) vs ~50 min.
   - `studio/bin/ffmpeg` wrapper (first on PATH): `-threads N` on every input and the output when the caller set
     none, `-filter_threads`/`-filter_complex_threads N` (FFMPEG_THREADS, default 2). Test: 3 s 1080p encode
     84 s -> 2.5 s. It does not help against memory reclaim, hence the GPU encode.
4. Minor: takes are 1344x768 and the edit is 1920x1080, so every shot is padded (thin side bars).

Final: `shows/stpilot2/work/final/film.mp4` (40.0 s, s06 t4). Container `studio-stpilot2` stopped.

## Part G. v2.2 (2026-12-18): sets from real photos, plates that keep the blockout

Diagnosis of stpilot2's wrong set (looking at the files, not only the critics):
- The Blender blockout itself was a plausible flat-plated turret. The **approved plates were not restyles of it**:
  the director re-made them with plain FLUX (`studio book plate`, names `<angle>_<seed>.png`) and approved them with
  `--override`; FLUX drew an airliner-like curved hull with a twin gun. Layout score of the approved plates vs the
  render: edge_f1 0.12-0.42, tone_corr -0.05-0.44 (the restyles: 0.15-0.52 / 0.05-0.78).
- The restyles also drifted, because they were run with `--cast` (3 people + a long prompt): FLUX redraws the room
  when it must also draw people. Without --cast the same render restyles with edge_f1 0.68-0.73, tone_corr 0.86-0.94,
  the room kept exactly, but stand-in mannequins stay mannequins.
- Reference photos of the real T-34 interior were in bible/refs and book/sets/tank_interior/refs; the plate critics
  saw bible/refs but not the set's own refs folder, and nothing compared the blockout with the photos.

Changes:
1. **Set check and lock.** `studio set check SET`: 3 critics (2 at a time) get a contact sheet of the renders with
   stand-ins (scale) + plan, and the set's own photos (`FILM_GROUND_DIRS` -> ref_set_<SET>.jpg, shown first); they
   judge geometry only (walls/ceiling shape, each big object's kind, count, size, place). Needs 2-4 photos in
   book/sets/SET/refs/. `studio set lock SET --why` needs a passing check of the current scene.py (or `--override`
   of 40+ chars naming the accepted faults). The daemon runs set tasks until the set is locked; plate tasks wait for
   the lock. Set playbook: references first (refs/notes.md with the real parts and sizes), colour and light like the
   real place, distinctive silhouettes from several shapes.
2. **Plates of a blockout set come only from restyles of the current locked render.** `studio book plate` refuses
   for blockout sets; `studio book approve` checks the candidate against book/sets/SET/restyles.jsonl (same angle,
   same render sha), with no override. Plate reviews of blockout sets get the render as `layout.jpg` (`film critic
   --layout`): a changed wall/ceiling shape or object is a major fault.
3. **Empty plates.** blender_set renders every camera twice: `<angle>_people.png` with stand-ins (staging, scale)
   and `<angle>.png` without (the plate source). `studio set restyle` refuses --cast; the cast enters at the
   keyframe; key briefs list the staging render (described in words, not attached).
4. `film h3 restyle --ref PHOTO`: real photos for materials and fittings only (the prompt says: never their
   composition or shapes). Test: edge_f1 0.73/0.68 with a ref vs 0.72/0.68 without; tone kept 0.93/0.94.
5. Final cut: at time-up, if the picks changed since the last cut, the daemon finishes the building cut or builds
   one (L40, ~1 min) before copying to final/ (stpilot2 shipped a cut without the last pick).
6. Edit `"fit": "fill"`: 1344x768 takes are scaled up and cropped 1% instead of padded with side bars.
7. Cut encode on the L40 (`film assemble`), ffmpeg thread wrapper (Part F).
8. studio_run: `gpuctl docker-args` retried (first registration of a new agent can fail once).

### G.1 Live fixes during stfull1 (2026-12-18 04:30-04:45)
- **Root cause of the hopper CPU stalls: transparent huge pages.** hopper runs THP=always on fragmented memory
  (compact_stall 4.8 M). A 72-frame 1080p encode: >50 s, almost all sys time, with the default; 5.9 s (user 5.6 s,
  sys 0.4 s) with `prctl(PR_SET_THP_DISABLE)`. studio.py and film now disable THP for themselves at import; it is
  inherited by every ffmpeg, critic and OpenCode session they start. (Earlier thread-count theory: only part of it.)
- Task time limits per role: set 45 min (Blender GPU job + 3-critic checks), plate 30 min (3-critic reviews ~4 min);
  others 15. The first set/plate tasks of stfull1 were all killed at 15 min.
- A task's whole process group is SIGKILLed when it ends: reviews it started in the background ran 25 min after it.
- `film assemble` gives up on the L40 queue after FILM_ENCODE_QUEUE_MIN (6) minutes and encodes on 2 CPU threads.
- GPU availability: at 04:05 other users' RL training (Isaac Lab, a G1 tracking run) took both pool L40s
  (respect_foreign: we wait). The Blender job queued; hopper GPU 5 (our own astra-media) cannot be pooled because
  gpulake counts any process on a local GPU as foreign. Open: a pool option for our own services, or Blender on
  the CPU-free path elsewhere.
- 05:15: the L40s were still taken (an hour of queue). Stopgap for this run only: a host-side relay
  (scratchpad blender_relay.py) runs stfull1's Blender jobs that waited >3 min on hopper GPU 5 (our astra-media GPU,
  idle), same argv/workspace, 2 CPUs, THP off, then stops the gpulake copy; first relayed render took 146 s.
- The relayed render showed a scene.py error the agent could not see (`tube(..., rough=)`): blockout helpers now
  all take rough/metal; blender_set writes render/error.txt on a scene error and Blender runs with
  --python-exit-code 1; `studio set render` shows error.txt.
- 05:50-07:40: the relayed render ran ~1 h (1-11 min per image, GPU 0%, 1.7 CPUs): Cycles denoised with
  OpenImageDenoise on the CPU. blender_set now denoises with OptiX on the GPU and caps render threads at 2. Also
  `studio set render` crashed copying helpers over read-only copies (snapshot mode kept): chmod + copyfile.
- Stall watchdog (`_wait_agent`): a session with no tool running and no log growth for 6 min is stopped (event
  "stalled"). A director turn that looked hung was in fact inside a 20-min `studio set render` wait (has a child,
  so not stalled).
- 06:30-07:45 the host went to load ~980 (15-min avg; other users' VMs, vLLM, kube); docker and the gpulake
  coordinator (D state on a filesystem lock) stalled; one of my commands took 80 min. stfull1 reached 3.9 of 6 h
  still in the book stage: GPU and host availability, not the agents, set the pace of this run.

## Part H. Full run stfull1 (v2.2, 2026-12-18 03:53-10:01): 3 min, 26 shots, 6 h budget

Result: time up at 6.16 h with 6 of 26 shots shot and picked (s01, s03, s11, s14, s19, s24); the other 20 shots
are keyframe stills (12) or, before the fix below, black (8). Lines heard 9/35. LLM $1.33 (79.3 M tokens), 89 tasks
(27 shoot, 18 plate, 17 director, 16 key, 7 pick, 4 set), GPU 210 min, 22 renders done, 0 failed.

Stage clock (h from start): book 0.19 · exterior plates approved 0.71-1.98 · tank set locked 4.25 (override:
the 3-critic check kept failing on primitive shapes) · tank plates 4.48-5.01 · storyboard 5.01 · shooting 5.40 ·
time up 6.0. Five of six hours went to the book stage, and most of that was outside the agents: no free L40 for
~2 h, CPU-denoised relayed renders (~1 h), host load ~980 (~1 h), two daemon restarts.

What v2.2 fixed (vs stpilot2):
- One tank interior in every shot: all 6 tank plates are restyles of the locked Blender render (white worn steel,
  brass shell racks, leather seats, round hatch, oil lamp). No text-to-image plates, no airliner hull.
- Cast stays consistent across keyframes and takes (Alice's helmet/coat, Grigory's knit cap).
Still wrong: the breech is a plain block; the shells are too fat for 85 mm; the set check never passed (overrides).

Fixes after the run (studio.py):
- Time-up fill for an unpicked shot, best first: a machine-checked take (voice/identity ok first), its keyframe,
  its plate, black. stfull1's 8 black shots were ref2va shots (no keyframe); the cut was rebuilt with the new
  fill.
- Breadth-first render queue after 75% of the budget: one take of every shot before a second take of any.
  stfull1 queued 3 takes x 26 shots with 40 min left; 22 renders finished but covered only 6 shots.
- Keyframes start during the book stage on spare slots for shots whose plate is approved (exterior keys could
  have started at 2.0 h instead of 5.0 h). Shooting still waits for the storyboard approval.

Open (proposals, not built):
- Per-set storyboard approval so shots on a finished set can shoot while another set is still being built.
- A set check that judges scale (shell calibre vs a person) and the director's override rate on checks.
- Cap plate tasks' seed loops (some plate tasks ran ~200 seeds).
- Pool option for a GPU used only by our own service (needs a gpulake change).
- Tested: stfull1 recut (12 shots keyframe stills, 6 plate stills, 8 takes incl. 2 unpicked checked takes;
  lines heard 9 -> 12/35; no black). Fake run stfake10 (4 min, 35 shots): all 35 key tasks ran during the book stage,
  storyboard approved 2 min after the book; full pass in 15 min. Queue order checked offline on stfull1's job list
  at 5.5 h: first 8 submissions = t1 of 8 different shots.

## Part I. v2.3 (2026-12-18, user decision): no set gates; the director watches consistency
User: the v2.2 set enforcement was not helpful (stfull1 spent 5 of 6 h in the book stage); revert it and let the
director pay extra attention to consistency instead. Reverted to v2.1 behaviour:
- No `set check`/`set lock` requirement: set tasks end when every angle is rendered; plates wait only for the render.
- `studio book plate` works for blockout sets again; `book approve` takes any reviewed plate (or --override), no
  restyle registry or lock check; plate review no longer gets the --layout render.
- `set restyle --cast` allowed again (uses the `_people` render with stand-ins when it exists).
- Role files set/plate/director restored from v2.1 (stpilot2 snapshot); set brief no longer asks for check/lock.
Kept: `set check`/`set lock` as optional tools, refs grounding in reviews, empty + `_people` renders, restyle --ref,
fill fallback, breadth-first late queue, early keys, THP/timeouts/watchdog, L40 assemble.
Added: a "Consistency" section in director/AGENTS.md (book sheet: every angle the same place and the real photos'
shapes/scale; storyboard: same faces/costumes/props/layout/light; review: retake continuity breaks first), and a
"same place as the other angles" line in plate/AGENTS.md. v2.2 copies: scratchpad studio.py.v22, roles.v22/.
- Plate critics get the set's other approved plates (`film critic --focus plate --others ...`, other_angles.jpg):
  they return "consistency" differences and a "same_place" 1-10 score, outside the faults/verdict; `book review`
  stores the median, `book approve` passes the differences to the director as a plate event (advice only).
- director/AGENTS.md starts with an Index: who does what (tasks vs scheduler vs director), a file map, commands by
  purpose, what wakes the director, and consistency as its standing job (user, 2026-12-18).
- Tested (stfull1 plates, 1 critic each): stfull1 lev_side vs its 4 other tank angles same_place 5 (real
  differences: rack/clamps, a divider, a green twin-slab breech); stpilot2's airliner-like wide_compartment vs
  stfull1's tank angles same_place 3 with 6 precise differences (arched vault, no shell racks, towed-gun mount,
  armchair, doorway). Interior vs exterior plates scored 9 with no differences: the critic accepts "same place"
  when the views cannot overlap; irrelevant in use (other angles are always the same set).

## Part J. Pilot stv23a (v2.3, 2026-12-18 16:37-19:35): same 40 s from scratch, 3 h budget

| | stpilot1 (v2) | stpilot2 (v2.1) | stv23a (v2.3) |
|---|---|---|---|
| Wall | 2.38 h | 3.00 h | 2.96 h (time up) |
| Renders | 39 done / 105 failed | 21 / 0 | 33 / 0; 6/6 shots picked (4 with flaws) |
| Lines | 5/5 | 5/5 | 5/5 |
| LLM | $0.95 | $0.73 | $1.08, 47.6 M tok, 46 tasks |
| GPU | - | 237 GPU-min | 420 GPU-min |
| Critic median (3) | overall 5 | overall 5, motion 6, faces 7, look 6, space 6, story 6, readability 6; objects 4, photoreal 4, scale 5 | overall 6, motion 6, faces 6, look 6, space 5, story 6, readability 6; objects 5, photoreal 5, scale 5 |

Stages: development 16:37-16:40; book 16:40-18:15 (95 min); storyboard 18:15-18:20 (all 6 keys were already made
during book); shoot 18:20-19:35; no review stage (time up; the cut was built 19:34 with the final picks).

What worked:
- Early keyframes: storyboard approved 5 min after the book stage.
- The plate critic's `--others`: breech got same_place 6/10 with the lamp difference named; the director compared
  the angles on the sheet and wrote the known differences down. The interior reads as one room in every shot
  (cream walls, hatch, lamp shelf, handwheel) on the contact sheet.
- In shoot the director caught continuity itself (s05 Grigory outside the tank -> retake; s04 prompt forbids blue
  light/window/exterior). No failed renders; the cut was complete at time-up.

What did not:
1. **Book stage 95 of 180 min.** 5 of 8 plate tasks hit the 30 min limit (exit -2): the plate agents generate batch
   after batch and inspect crops (0003: 10 FLUX batches, ~60 image reads, refs searches), and each
   `studio book review` (3 critics) took 4-11 min. All 4 plates ended as director overrides. Candidates: 1 critic
   per plate review (3 only at approve), a per-task batch cap, and a "good enough" rule in the plate role.
2. **Set correctness is still the gap** (all 3 critics): the interior is not a cramped T-34/85 fighting compartment
   (parlour chair, sideboard-like shelf, ~2.3 m ceiling, steering wheel); the exterior tank's turret/wheels are off.
3. Continuity left in the cut: two lamp models (accepted at book), a bee-like object on the shelf in one wide,
   Alice in a leather mask in the last wide, face drift across close-ups. No review round to fix them.

Final: `shows/stv23a/work/final/film.mp4` (40.0 s). Container `studio-stv23a` stopped (show dir 6.1 GB).

## Part K. v2.4 (2026-12-18, user: "guide the director to arrange time reasonably", quality first)

Every agent now sees the time, and the director is told to spend it where quality shows (guidance, no new gates).
- **Clock under every tool result**: OpenCode plugin `studio/roles/clock.js` (`tool.execute.after` appends a line),
  installed by `studio_run.py` into each role's `opencode/plugin/`. Example (live test in the container, the model
  quoted it back):
  `[clock 20:26] film: 1.00 of 3 h used, 2.00 h left · stage book for 30 min · this task: 25 of 30 min used, 5 left ·
  WRAP UP NOW: deliver the best you have; a task stopped at its limit loses its unfinished work`
  (director: "this turn ... · end the turn soon"). Reads /work/state.json + STUDIO_HOURS/STUDIO_TASK; never throws.
- studio.py: tasks record `limit_min`; stage changes append to `stage_log` (development `stage_t` set at start);
  the board has `time: development 3 min, book 95 min, storyboard 5 min (now); 1.20 h of 3.0 h left`
  (also in every director turn prompt, which includes the board).
- Roles: common.md "The clock" (plan to fit; check before slow steps; WRAP UP = deliver best with flaws written);
  director "## Time (arrange it so the film gets its best quality)": a time plan recorded at development (default
  development 5%, book 25%, storyboard 10%, shoot 35%, review 25%), polish where it shows, compare clock with plan
  every turn and decide (approve with flaws written / fix it yourself / simplify), narrow task notes, don't finish
  early with visible faults. Plate: first review by ~1/3 of the 30 min; at WRAP UP approve the best with --override
  naming its faults. The old absolute "Budgets: development 0:30 ..." line is replaced.
Motivation: stv23a (Part J) spent 95 of 180 min in book (5/8 plate tasks killed at 30 min) and shipped with no review.

## Part L. Pilot stv24a (v2.4 clock, 2026-12-18 23:00 - 12-19 01:47): same 40 s, 3 h

| | stv23a (v2.3) | stv24a (v2.4) |
|---|---|---|
| Stages (min) | dev 3, book 95, storyboard 5, shoot 75, review 0 | dev 3, book 26, storyboard 12, shoot 37, review 90 |
| Wall | 2.96 h (time up) | 2.78 h (director finished, 0.22 h left) |
| Tasks killed at limit | 5 of 8 plate tasks | 0 of 53 |
| Shots | 6 shots of 5-8.5 s, 33 renders | 8 shots of 4.5-5.5 s, 42 renders, 0 failed |
| LLM / GPU | $1.08, 420 GPU-min | $0.79, 316 GPU-min |
| Critic median (3, final cut) | overall 6; motion 6, faces 6, story 6, readability 6, look 6, photoreal 5, space 5, objects 5, scale 5 | overall 5; motion 5, faces 5, story 5, readability 5, look 6, photoreal 6, space 6, objects 5, scale 4 |

The clock worked as a time tool: the director wrote a time plan (dev 10, book 35, storyboard 20, shoot 70, review 45),
book ended in 26 min, a full cut existed at 00:17 with 1.7 h left, and the review round ran 90 min (critic x3, 4
retake rounds on s03, a s05 re-key that made Petya the same boy in every shot; the director's own critic median went
4 -> 5). No task was killed at its limit; the plate task used the WRAP-UP override as written.

But the film did not get better (overall 5 vs 6; one-point differences are within critic noise at n=3):
- **Time was saved on foundations that review cannot fix.** The director skipped the 3D blockout ("a 45-min blockout
  would eat the book budget"), approved the wide plate at WRAP-UP after 0/3 reviews (same_place 6: flat walls vs the
  curved turret), and cut 5 s shots (guidance: 6-10 s with internal cuts). Critics: "a room with a cone", wrong
  scale (4), static tableau motion (5). Review retakes fixed identity (Petya) but not the set geometry or the shot
  structure.
- Remaining: Lev's costume changes in the closing shot; a mid-shot reframe pop at 12.75 s; the bee prop's payoff
  unclear; the tank still not a T-34/85 inside or out.
Lesson: the time guidance must say which work is a foundation (the set for a multi-angle place, shot length) and must
not be traded for review time; save time on polish of one-shot places, extra candidates and long reviews instead.
Final: `shows/stv24a/work/final/film.mp4`. Container stopped.
Fix (v2.4.1, guidance only): director Time section: "Never save time on foundations" (blockout of a multi-angle place,
plates matching the other angles, 6-10 s shots with cuts, one face/costume per character) and "Save time on polish
instead" (one-shot backgrounds, extra candidates, third plate reviews, inserts).
v2.4.2 (user: "save time on polish" is not reasonable): removed that bullet; the over-share rule no longer suggests
simplifying (fewer angles) but: precise note to the stuck task, fix it yourself, or re-plan the remaining stages; accept
a flaw only if review can still fix it. Rerun with 4.5 h (stv24b).
stv24b (4.5 h, v2.4.2) stopped by the user at 0.16 h in book (02:31): the director had chosen the blockout ("foundations
first", plan book 80 / review 60 min). No renders submitted. Found while analysing the critics: since Part I the plate
critic told every critic with --others to check a layout.jpg that was not given (paragraph mis-indented into the
`if others:` block): 29/59 stv23a and 17/18 stv24a plate critics mention it; fixed in bin/film (moved under
`if layout`). Plate critic stats: stv23a 59 runs, 54 fail; median 3.0 min, 20 steps, 31 image reads (every ref subject
and every cast sheet is sent to every plate review, relevant or not); $1.62.

## Part M. v2.5 (2026-12-19): must-fix physics + cause-and-effect scans; plate review = advice, relevant refs only

User: "we still should have critic(s) to scan the film. Its only job is to identify physically wrong frames (e.g. wrong
scale ratio of objects / people), and another critic to identify causal problems (e.g. a soldier dead without being
shot; more general); also unreasonable scenes like Alice standing close to enemies while both pretend not to see each
other. They cannot be tolerated." For the rest (plates): relevant references only; review as advice.

**Scans** (`bin/film critic --focus physics|logic`, `--shots JSON`, `--known FILE`):
- physics: per shot 4 frames (cut) or the first frame (keys); scale/proportion (people vs doors, seats, vehicles,
  rooms, each other; objects; perspective), solid bodies (through/merged/floating), bodies (limbs, duplicates), light
  and matter, changes inside a shot. Sees the sets' listed refs, no cast sheets.
- logic: story + shot list text (+ pictures when they exist): effects without causes, causes without effects,
  unreasonable behaviour (ignoring a plainly visible enemy/weapon/fire; enemies close together not reacting),
  contradictions with earlier shots/story. Works on the plan alone (text, ~20 s).
- studio: `studio scan plan|keys|cut`, `studio faults`, `studio fault dismiss ID --why` (30+ chars; recorded, and
  passed to later scans as "ruled not a fault"). /work/faults.json; board line "faults to fix". Runs: plan logic x2;
  keys physics x2 + logic x1; cut physics x2 + logic x2 (all in parallel); a major finding from any run is open.
- Gates (major findings, not dismissed, block): `studio advance` from development (plan scan, inline); `studio
  storyboard --approve` (keys scan, started by the daemon once all keys are in); `studio finish` (cut scan, started by
  the daemon on every new cut). Time-up still finishes; open findings are recorded in decisions.
- Roles: director section "Physics and cause and effect (must be fixed, never accepted)" (prevent while writing:
  show causes, people react to what they see, stage enemies so seeing each other is part of the action); key, shoot and
  pick roles: physically right / never pick a physically wrong or causally broken take.

Tests:
- Planted plan (4 shots: enemies 2 m behind Alice, nobody reacts; Lev dead with no shot; Lev walks on after): logic
  found all 3 as major + the lantern Lev suddenly carries (minor), 22 s.
- stv24a keyframes: 10 major (gun = bare tube through the crew with no breech/mount in 5 keys; Petya's face/helmet and
  the letter/pencil changing hands between shots), 15 minor (rounds half size, track ending in mid-air ...).
- stv24a cut: 4 major (interior far too large: 2.5-3 m wide room, 1.2 m hatch; the sheet and pencil jump between Lev
  and Petya with no handoff, twice), 8 minor (lamp changes in a shot, rack differs). All plausible; they match the
  film critics' "room with a cone" and scale 4.
- Cost: physics runs 8-17 min each, logic 3-5 min; so keys/cut scans run in the daemon (not inside a director command:
  bash tool timeout 20 min), all critics of a scan in parallel.
- Fake runs stfake13/14: plan/keys/cut scans and gates pass through all stages.
Fixed during the build: a race (the daemon scanned the previous cut: state.json not yet written) -> the cut is passed.

**Plates:** `book review` is advice (no majority pass needed; approve needs a review or --override; the approval
records the major faults left and tells the director). Critics see the set's own refs/, the subjects in set.json
"refs" and in its shots' "refs", and cast sheets only of people in the picture (`set restyle --cast` recorded in
restyles.jsonl, or `book review --cast`). `bin/film` FILM_GROUND_ONLY / FILM_GROUND_CAST.
v2.5.1 (during stv25a, not applied to it): a major finding stays open until its shot changes (plan: the shot's JSON;
keys: the keyframe's sha; cut: the pick take@in) or the director dismisses it; a later critic run that misses it no
longer clears it. Seen in stv25a: the first keys scan flagged s01's tank (IS-2-like turret) as major; the second scan,
with s01's key unchanged (05:36), did not report it and the gate opened. Tested offline (carried while unchanged,
dropped when the key changes).

## Part N. stv25a (v2.5, 40 s, 4.5 h): stopped by the OpenRouter key limit

- Development 9 min, book 62 min, storyboard from 05:51. All 6 keys done; the keys scans ran (1 major, then 0, see v2.5.1).
- 06:09: the OpenRouter key reached its total limit ($50.01 of $50.00, "does not reset"). From then on every director
  turn died in ~5 s with a 403 (63 turns, 06:09-08:17, one every ~2 min). No event or board line showed it, so the run
  sat in storyboard for 2 h with the storyboard never approved; the watcher saw nothing. Stopped at 3.63 h, 08:20.
  No shots were rendered (GPU-min 0). The run's ledger was $1.02; the cap is the key's lifetime spend over all runs.
- v2.5.2 fix (studio.py): `llm_fatal(task)` looks for provider refusals (key limit, no credits, bad key, 401/402/403)
  in a failed task's log. On one: `state.llm_down`, a "blocked" event, a board line "LLM PROVIDER DOWN ...", agent
  tasks and director turns paused, one probe every 10 min; the refused director turn gives its events back (they were
  marked read and lost), and a refused shot/set/plate task gives its try back. The first successful task clears it.
  Tested offline with the stv25a log; on stv23a/24a/25a it flags only the 63 refusals (stv23a's 5 killed tasks are not).

### v2.5.3: the gemini / nano-banana spend on the OpenRouter key (2026-12-19)
- Source: OpenCode's session-title helper. With no `small_model` set, OpenCode titles every session with the provider's
  cheapest/newest model whose name matches nano|flash|lite|mini|haiku|small|fast. On OpenRouter it chose
  google/gemini-3.8-flash (1063 calls: Dec 16 65, Dec 17 205, Dec 18 495, Dec 19 304) and 6 times
  google/gemini-nano-banana-2.1, an image model (Dec 16 and Dec 18; stfull1, stpilot1, _platetest). All of them
  `agent=title small=true`; nothing in the harness calls gemini.
- Size: each call sends the session's first prompt, ~10 k chars mean over 1051 sessions (~2.6 M tokens in all, about
  $2 at $0.75/M input, plus any thinking tokens billed as output at $3.75/M).
- Not ours: crazy_quant uses its own Claude token; no other process or OpenCode log since Dec 15 uses this key file.
  The logged DeepSeek spend of all film runs is ~$13, so most of the $50 is not in our logs: check the OpenRouter
  activity page by model.
- Fix: oc_config.py sets `small_model` to the film model (role and critic configs). Live test: the title call now
  goes to deepseek-v4.1-flash-1214.

## Part O. stv25b (v2.5.3, 40 s, 4.5 h): physics/logic gates on, film finished at time-up
- Stages: development 8, book 39, storyboard 152, shoot 30, review 42 min. $1.85 LLM, 172 GPU-min, 30 takes, 0
  failed renders, 0 failed tasks. 81 tasks: 29 director turns, 1 set, 4 plate, 27 key, 10 shoot, 10 pick.
- Book: one blockout (6 revisions by the director: gun through the mantlet, no ceiling hatch, dark bow wall), all
  5 interior plates restyled from the same render + seed: one room. Plates approved over 0/3 critic passes (advice).
- Storyboard: 14 scan events, 9 with majors. All majors I checked were real: neon fire outline (s01), shells 10x
  too small then 2x too big (s06), lamp flames out of the chimney (s02, s05), a stub gun barrel ending inside the
  room, baked into the s02/s05 plates (fixed only by reframing s05 and dropping the drum in s02), fused double-ended
  shells (s04), two right hands + floating page (s03). Each re-key fixed one fault and often made a new one.
  One flaky finding: s06 "quarter-size seat" raised by 1 of 5 physics runs on an unchanged key (debatable on view).
  2 dismissals, both of findings on keys already replaced. Storyboard approved 20:09 with 1.19 h left.
- Cut scans: 0 majors (the last cut's scan did not finish before time-up).
- Final critics (3 runs, median): overall 5; motion 5, faces 4, readability 6, story 5, look 6, photoreal 4,
  space 6, objects 5, scale 6. stv23a overall 6, stv24a 5. Scale 6 vs 4 (stv24a) / 5 (stv23a).
  Critic majors: Petya looks like Lev's bearded twin in the s03 two-shot and becomes the freckled boy at the cut;
  the interior reads as a 3.5-4 m bright room with a safe-like breech, not a T-34/85 compartment; exterior tank
  not T-34/85-like. Contact sheet: shell size still varies between shots in the video takes.
- Lessons: (1) the gate works (no physical faults reached the takes it checked) but costs ~2 h at keys: every
  round re-scans all 6 keys (~15 min) and each re-key has a fair chance of a new fault. (2) Physics faults baked
  into a plate cannot be fixed by re-keying; they must be fixed in the blockout/plate. (3) Identity (Petya) and
  set realism, not physics, now limit the score.
- Proposed (not applied, waiting for the user): scan only changed keys for physics (logic keeps the whole board);
  a major blocks only if a second look confirms it (two runs agree or a targeted verify pass), else advice;
  run the physics scan on plates at book time so plate-level faults are caught before keys.

## Part P. v2.6 (2026-12-20): incremental physics scans, a second look, plates, frames through each take
User decisions after stv25b: re-check only what changed; confirm a must-fix finding before it blocks; scan the plates
at book time; and check frames sampled through every take, not only keyframes.
- Scopes (`SCANS` in studio.py): plan (logic x2), plates (physics x2), keys (physics x2), board (logic x1, whole
  storyboard once every keyframe is in), shots (physics x2 on each picked take), cut (logic x2). The scheduler runs
  the stage's scopes by itself (book: plates; storyboard: keys + board; shoot: shots; review: shots + cut), at most 2
  at once. Gates: development -> plan; book -> plates; storyboard approve -> keys + board; finish -> shots + cut.
- Incremental physics: a physics scope remembers the version it checked of each unit (plate sha, key sha,
  pick take@in) and checks only units whose version changed; unchanged units go on a small context sheet (up to 8) so
  sizes and looks are still compared across shots. Findings on unchanged units are kept.
- Frames through each take (`film critic --focus physics` with shots that have "clip", "in", "dur"): 4-12 frames
  sampled about every 0.5 s (FILM_SCAN_EVERY) across the part of the take used in the film, one sheet per shot.
- Second look (`film critic --focus verify --claims`): every new major finding goes to a fresh critic with the same
  pictures of only the shots named, told that first checkers are often wrong and often right. Confirmed -> stays
  major (blocks); not confirmed -> minor + "unconfirmed" (advice, listed on the board and in `studio faults`, and
  told to later scans as not a fault); no verdict -> stays major.
- Tested: fake end-to-end run (stfake26) passes every stage with all six scans. Not yet tested on real pictures.
- Real-picture test on stv25b's six picked takes (2026-12-20): the frame sheets (10-12 frames per shot) build fine;
  one physics run took 25.5 min for all six shots (a scan during a run covers only the 1-3 changed shots) and found
  3 minor findings, 0 major (Petya's face changes s02->s03, Alice's helmet, the shell rack), matching the final
  critics. The sheets showed a planned in-shot cut (s06 at 2.5 s, Lev -> Alice) that the prompt did not explain:
  the physics prompt now lists each checked shot with its planned cuts. Second look (7 min) on 4 claims: rejected
  both planted false ones (a third hand, a floating lamp), rejected a half-invented one, confirmed the real identity
  change s02->s03.

## Part Q. stv26a (v2.6, 40 s, 4.5 h; 2026-12-20 16:01-20:31)
- Stages: development 8 min, book 2 h 51 min, storyboard 44 min, shoot ~20 min, review 27 min. $1.90 LLM, 18
  renders, 0 failed. Finished at time-up with a complete 40 s film; 2 confirmed physics faults open in s05.
- Must-fix findings: 37 sent to the second look, 29 confirmed, 8 rejected. Confirmed: scale 19 (shell size 13,
  interior built as a room 5, a doorway in the turret wall 1), solid 9 (double-ended or fused rounds, Lev fused
  behind his seat, gun barrels inside the crew space), change 1. The image model draws 85 mm rounds at 1/3-1/2 size
  whatever the prompt says; that alone cost ~6 plate rounds and 4 keyframe rounds.
- Storyboard keyframes passed physics on the first scan once the plates were clean (except the inherited shell rack
  in s03/s04). The frame-sampled take scan found 2 confirmed faults no keyframe scan could see (the bee prop 2x larger
  in s05 than s02; Alice's headgear changing between shots).
- Final critics (3 runs, medians): overall 5, scale 7 (best of all runs), motion 6, faces 5, look 6, readability 5,
  story 5, space 5, objects 4, photoreal 4. Majors: Petya's identity changes at 0:24-0:27, Lev older at 0:33; the
  interior still not recognisable as a T-34/85 (no breech, tufted bench); the exterior tank has 6 road wheels; the
  carving morphs into a finished bird in 0.1 s at ~11.1 s (missed by 0.5 s sampling); a modern ID badge on Lev.
- Bugs found and fixed in the source during the run (not in stv26a's snapshot): the scan event repeated old findings
  as new; the second look rejected real faults over wrong measurements (prompt now judges substance); findings on
  replaced plates/keys stayed open, so the director dismissed them by hand (now closed automatically); the director's
  hand-run `studio scan` raced the scheduler's scan of the same scope and overwrote it (now one scan per scope; the
  role tells the director not to run scans by hand).
- Next ideas: model ammunition (and other real objects with known size) in the Blender blockout so the restyle keeps
  their size; a time-aware endgame was offered and declined (user keeps the gate strict); sample frames densely around
  big frame-to-frame changes, not only every 0.5 s (to catch morphs); identity drift across shots is now the main
  score limit.
