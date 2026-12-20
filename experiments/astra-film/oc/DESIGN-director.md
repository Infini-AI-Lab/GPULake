# Director-led film harness: design

Status: draft for review, 2026-12-17. Replaces the fixed orchestrator `long.py` (plan → parallel segment sandboxes →
edit) with one **director** agent that plans the film, runs each segment through a **crew** subagent it starts and
steers, allocates compute through **gpulake**, and edits the result.

## Phase 1 as built (2026-12-17)

Decisions: the director uses the same model as the crews (DeepSeek v4.1 flash); compute stays on the running H3
router and astra-media (no studio worker yet); no GPU or LLM caps.

One change from the draft: **each crew runs in its own sandbox**, not as a second OpenCode session inside the
director's. The playbook, every `film` command and every gate assume `/work` is one film, and a separate sandbox
keeps all of that unchanged, with its own CPU share, critic and deadline loop. The director still sees everything:
it has all crews' workspaces mounted read-only at `/crews`, and every crew has the director's workspace read-only
at `/show` and the other crews at `/crews`. Crews remain the director's subagents: only the director starts, steers,
extends, stops and accepts them.

| Piece | File |
|---|---|
| Supervisor (host, not an LLM): carries out crew requests, board, events, wake-ups, message escalation, sandbox restarts | `astra-oc/director.py` (`start/status/stop/resume`) |
| Director/crew commands, messages, acceptance, anchor check, director-mode gate | `harness/bin/film_director.py`, wired into `film` |
| Agent loop: crew messages delivered at resume; urgent interrupt without using a gate round; the director sleeps until an event or a 30-min heartbeat | `astra-oc/inner-oc.sh` |
| Launcher: run dir under the show (`FILM_RUN_DIR`), extra read-only mounts (`FILM_EXTRA_MOUNTS`) | `astra-oc/film-oc.sh` |
| Playbook sections | `harness/addons/director/AGENTS.md`, `harness/addons/crew/AGENTS.md` |

How messages reach a crew without breaking its work: a director message is shown after every `film` command the crew
runs, until the crew marks it read with `film inbox`. If it is still unread after 15 minutes, or the director used
`--now`, the supervisor interrupts the crew's current step, and the loop resumes it with the message first.

Tested on a scratch show seeded with the iwdlg1 plan, with a stand-in for the director's sandbox:
- crew start, refused for a continuing segment with no anchor and no accepted predecessor;
- crew start with the accepted predecessor's hand-off;
- queued and urgent messages (the crew's first action was `film inbox`);
- questions relayed to the director, and `director wait` returning with a digest;
- extend, stop, and resuming a stopped crew with notes and more time;
- accept: refuses a 32 s film for a 40 s segment, and asks for `--flaws` when the crew gate didn't pass;
- `anchor check`: 1.0 against the real last frame, 0.05 against the opening frame;
- the director-mode gate: plan first, then accepted segments, then the edit.

## 0. Summary

- **One director, many crews, one workspace.** The director is a long-lived OpenCode session in one sandbox. Crews are
  child OpenCode sessions in the same sandbox, started, messaged, paused and stopped by the director through a new
  `film crew` tool. Everything is in one `/work`, so crews can see each other's work, and the director can reuse,
  move or salvage any take.
- **Asynchronous subagents, not OpenCode's `task` tool.** OpenCode's `task` (1.19.6) runs a subagent synchronously:
  the director's turn blocks until every crew launched in that turn returns. A segment takes 1.5–2 h, so the director
  could not react to one crew finishing, failing or drifting while others work. `film crew` runs each crew as its own
  `opencode run` session in the background, and the harness wakes the director when something happens.
- **All GPU work goes through gpulake, including H3 and the voice/speech models.** End users most likely have no GPU.
  H3 takes, voice fixes, transcription, Blender and video encodes become gpulake jobs on a **studio worker** image that
  runs on local GPUs, owned servers or rented clouds. The director sets a compute policy (how many workers, which
  segments come first, spend cap). A mechanical scheduler does the per-job work.
- **Parallel without losing continuity.** At planning time the director makes **anchor frames** for every joint
  between continuing segments. The earlier crew must end on the anchor, and the later crew starts from it, so both
  can run at once. The director also **locks the sets** (reference plates and a rules list per place) before crews
  start, so five crews don't make five different tank interiors.
- **Hard rules stay in the tool.** Delivery checks (length, speech, voice, identity, critic) are enforced by `film`
  and by the harness, not left to the director's judgement. The director decides *what* to make and *who* makes it.
  It cannot accept a segment that fails a check, except after the deadline, under the same rules as today.

## 1. Baseline: what iwdlg1 showed (3-minute dialogue pilot, 2026-12-16/17)

| | iwdlg1 (long.py) |
|---|---|
| Wall time | 10.4 h: plan 1.9 h, segments 7.0 h, edit 1.5 h |
| Segments | 5 (180 s). s01 → s02 → s03 ran strictly in order; s04 and s05 alongside s01 |
| Lost work | s01 try 1: 2.2 h, ending with a 0.04 s film (the final CPU encode was killed by `timeout 100`). The orchestrator accepted it and deleted the takes; s02 was launched from the broken hand-off and had to be stopped by hand |
| Overruns | 1.5 h budget per segment; actual 1.51–2.39 h |
| Unfinished deliveries | s05 delivered at the deadline without its final voice check or critic |
| Dialogue | 34/35 lines heard; every Lev/Petya line needed `film voice fix` |
| Whole-film critic | overall 7, look 8, story 7, pacing 7, **consistency 6** (five different tank interiors, a ruined church that is intact in s04, a lamp that keeps changing) |
| LLM cost | ≈ $1.4 for the agents (DeepSeek v4.1 flash); critic spend not logged |
| GPU visibility | gpulake saw 1.5% of the pool held. All H3 work went through the H3 router on lovelace, and voice/speech through astra-media on hopper GPU 5, both outside gpulake |

Each row is something the fixed orchestrator could not do: judge a delivery, reuse takes, move time between segments,
break a dependency chain, or keep shared sets consistent. The director design targets each one (§16 lists the
success criteria).

## 2. Goals, non-goals, constraints

**Goals**
1. One agent is responsible for the whole film: plan, schedule, continuity, compute, edit.
2. Segments run in parallel wherever the story allows, including continuing scenes.
3. No silent loss of work: every take survives until the film is done, and any agent can reuse it.
4. Compute comes from gpulake only, so the same harness runs on a laptop with no GPU (rented GPUs) or on our servers
   (local GPUs).
5. Hard cost and time caps the agent cannot exceed; GPU and LLM spend visible per segment.
6. Keep what works: the `film` tool, its checks and critics, the bible and cast sheets, the voice gate, the editor's
   tools.

**Non-goals (for now)**
- Several sandboxes per film, or crews on other machines. One sandbox, one `/work`; scale out only if a 30-minute
  film shows the sandbox is the bottleneck.
- Self-hosting the agent LLM. The director and crews use the cloud model, as today.
- Changing H3 itself.

**Constraints**
- The sandbox may run on the user's machine: few CPUs, limited disk, no GPU. CPU-heavy work (1080p encodes, Blender,
  separation) must go to GPU jobs. Today the sandbox has `--cpus 2` because the host is shared.
- Rented GPUs cost money while idle, and take ~2–3 min to start and ~0.5–1 min to load H3 (our earlier measurements:
  rent → ready 107–186 s, restart 24–31 s).
- gpulake limitation: a server started by a *remote* job is not reachable on the sandbox's `localhost`. Studio work
  must therefore be batch jobs (inputs in, files out), not a server the sandbox calls, until gpulake grows service
  leases (§8.5).
- The director's context is finite. A 30-minute film has 30–60 segments; the director must work from files and
  digests, not from memory.

## 3. Architecture

```
 user's machine or a server (no GPU needed)                         GPUs (local / SSH servers / RunPod / Vast / ...)
 ┌──────────────────────────────── sandbox film-SHOW ─────────────────────────────┐
 │ supervisor (harness, bash/python, not an LLM)                                    │
 │   - runs the director session; wakes it on events                                │
 │   - runs crew sessions; enforces their time caps, wrap-ups and gates             │
 │   - keeps the board (/work/show/board.json) and the event log                    │
 │                                                                                  │
 │ director (OpenCode session, primary agent "director")                            │
 │   plan · lock sets · anchors · start/steer crews · accept segments · edit        │
 │        │ film crew start|send|status|stop          ▲ events (crew done, failed,  │
 │        ▼                                           │ over budget, asks a question)│
 │ crews sNN (OpenCode sessions, agent "crew", one per active segment)              │
 │   takes · voice fixes · cuts · checks, in /work/crews/sNN                        │
 │        │ film h3 / film voice / film speech / encodes                            │
 │        ▼                                                                         │
 │ studio queue (/work/.studio): requests from all crews ──► studio scheduler ──────┼──► gpulake jobs on the
 │   priorities from the director's compute policy           (mechanical)          │    studio worker image
 │ blind critics (separate OpenCode sessions, as today)                             │    (H3 + media models +
 └──────────────────────────────────────────────────────────────────────────────────┘     NVENC/Blender)
```

## 4. Roles

| Role | What it is | Decides | Cannot |
|---|---|---|---|
| **Supervisor** | The harness: a process loop like `inner-oc.sh`, extended | Nothing creative. Enforces caps, runs gates, wakes the director, restarts crashed sessions | Change the film |
| **Director** | One OpenCode session, agent `director`, stronger model optional | Screenplay, segmentation, sets, anchors, cast, which crew does what, when, with how much time and compute; accepting segments; the edit | Exceed show caps; accept a segment that fails the delivery check before its deadline; write inside a crew's folder while that crew runs |
| **Crew sNN** | One OpenCode session per segment, agent `crew` | How to shoot its segment within the bible, sets and anchors | Change the bible, sets or anchors (it proposes changes); start other crews; spend beyond its cap |
| **Blind critic** | Separate OpenCode session per review, as today | Scores | See notes or intentions |
| **Helpers** | OpenCode `task` subagents, short and synchronous | Research (references, period facts), a plate review | Run longer than a few minutes |

The director may also *be* a crew for small jobs (a 3-second insert, a pickup line). It does those itself, with the
same tools, rather than starting a crew.

## 5. The subagent mechanism: `film crew`

### 5.1 Why not OpenCode's `task` alone
In OpenCode 1.19.6 the `task` tool takes `description`, `prompt`, `subagent_type` and an optional `task_id` to resume
a previous subagent session. It returns only when the subagent's turn ends. Launching five crews as five parallel
`task` calls means the director waits for the slowest crew before it can do anything: no reacting to s01 failing at
minute 30, no moving GPUs, no starting s02 when s01's anchor is done. `task` remains available to the director for
short helpers (§4).

### 5.2 Crews are background sessions
`film crew start sNN --brief FILE --hours H [--model M]`:
- creates `/work/crews/sNN/` and the crew's own OpenCode data dir, so concurrent sessions don't share one database;
- starts a crew runner: the `inner-oc.sh` loop, parameterised per crew. It runs `opencode run --agent crew -s SID`
  with the crew's deadline, its own wrap-up, provider-limit handling and finish gate
  (`film gate --check --segment sNN`);
- logs to `/work/crews/sNN/logs/agent*.jsonl` and writes `/work/crews/sNN/status.json`, holding state, last action,
  spend and checks.

Other subcommands:
- `film crew send sNN "MESSAGE"` appends to the crew's inbox. If the crew is mid-turn, the runner interrupts it at the
  next tool boundary (SIGINT, as the deadline does today) and resumes the same session with the message. If it is
  idle, the message resumes it. Use: "your last frame must match `anchors/s01-s02.png`", "s03 found a better
  porthole-free plate: use `sets/tank/plate_v4.png`", "stop at the 40 s mark, I am cutting there".
- `film crew status [sNN]` gives one line per crew: state, elapsed/cap, spend, last check result, open problems.
- `film crew pause|resume|stop sNN`. Stopping keeps everything in `/work/crews/sNN`.
- `film crew extend sNN --hours X` is allowed while the show's time and money caps hold.
- `film crew wait --any [--timeout M]`: the director blocks in-turn until any crew changes state. It is optional:
  see 5.3.

Crews talk to the director with `film ask director "QUESTION"` (blocking, with a timeout and a default answer) or
`film note director "TEXT"` (non-blocking). They talk to each other only through the director, or through files the
director tells them to read. This keeps the director as the one place where decisions are made.

### 5.3 How the director waits
The director's turn may end whenever it has nothing to do. The supervisor resumes it with a digest of events
(`/work/show/events.jsonl` since its last turn) when any of these happens:
- a crew finishes, fails, asks a question or crosses 80% of its time or money cap;
- a studio job class backs up (queue wait above a threshold);
- a deadline is near;
- every 30 min as a heartbeat.

This is the same "resume with what is missing" mechanism as today's gate loop, so the director never needs to poll.
`film crew wait --any` exists for when it wants to stay in its turn.

### 5.4 Agent definitions
`oc_config.py` gains two agents: `director` (primary) and `crew` (primary, run as a separate session). Each gets its
own system prompt from `addons/director/AGENTS.md` and `addons/crew/AGENTS.md`. The crew addon is today's segment
addon plus the anchor and set rules. Permissions:
- `task` is allowed for the director and denied for crews (no nested crews);
- `webfetch` is denied for crews;
- critics are unchanged.

## 6. Workspace and ownership

```
/work/
  story.md                      brief (user)
  show/                         director only: screenplay.md, segments.json, board.json, events.jsonl,
                                compute.json (policy), budget.json, decisions.md
  bible/  cast/                 director writes; everyone reads (look, sound, voices + reference wavs, places)
  sets/<place>/                 locked set: plates, angles, rules.md ("no portholes; lamp: brass oil lamp, left wall")
  anchors/<a>-<b>.png|.md       joint frames between continuing segments (+ who is in frame, positions, props, light)
  crews/sNN/                    crew sNN writes; others read. takes/, prompts/, cuts/, review/, notes.md, film.mp4
  segments/sNN.mp4 (+ .json)    accepted segments (the director copies them here after the delivery check)
  edit/                         the director's cut: edit.json, film.mp4, notes.md
  .studio/                      request queue and results (§8)
```

- **Ownership** is checked by `film` (writes outside your own area fail with a clear message) and by the delivery
  check. It isn't enforced by Unix permissions, because everything runs as one user.
- **Nothing is deleted** until the show is done. Disk control: `film disk` reports usage, the director decides what
  to drop, and the harness keeps the run under its disk cap by refusing new renders, never by deleting.

## 7. Planning for parallel work

### 7.1 Segments and dependencies
`segments.json` keeps today's fields and adds:
- `joint_in` / `joint_out`: an anchor id, or `cut`;
- `priority`;
- `est_takes`: the director's guess, used for compute planning.

A dependency exists only when the director decides a segment must see another's *actual* output (for example a long
uninterrupted camera move). Otherwise a continuing scene shares an anchor and runs in parallel.

### 7.2 Anchors
For each continuing joint the director makes an anchor before either crew starts:
- one still frame, made with the locked set plate, the cast sheets and FLUX/H3;
- a short spec: who is where, what they hold, light, camera, last line and first line.

Rules for the two crews:
- The **earlier crew** must end its segment on the anchor. Its last take is made with the anchor as the *last
  frame* (H3 FL2VA first+last). The delivery check measures the last-frame match (identity and image similarity
  against the anchor).
- The **later crew** starts its first take from the anchor as first frame.
- The editor smooths what is left with a 4–8 frame dissolve, or a cut on action.

This turns iwdlg1's s01 → s02 → s03 chain (about 4.6 h end to end, after the s01 retry) into three crews running at
once (about 1.5 h).

### 7.3 Locked sets
Before any crew starts, the director locks every recurring place:
- plates from 3–4 angles;
- `rules.md`: what must and must not appear;
- a set critic review that passes.

Crews must take first frames from set plates or anchors (checked by `film h3` as today's plate gate does). A set
check runs on every take's sampled frames against `rules.md`. This targets the consistency score that limited
iwdlg1. A crew that needs a new angle asks the director (`film ask director`), who adds it to the set for every crew.

## 8. Compute through gpulake

### 8.1 The studio worker
One image (`astra-studio`) with:
- H3 (INT8 engine, Pika presets);
- the media models: Whisper, Demucs, ECAPA/WavLM, Seed-VC, MeanVC;
- FFmpeg with NVENC;
- Blender (GPU);
- a small worker program.

A **studio job** is a gpulake job running that worker on one GPU with a list of requests. The worker loads each model
once, works through the list (H3 takes, voice fixes, transcriptions, encodes), writes results, and exits when the list
is empty or its lease time is up.

### 8.2 The request queue
- `film h3 …`, `film voice fix`, `film speech`, `film encode` and the critics' frame extraction write a request file
  to `/work/.studio/queue/`. Each request carries: crew id, kind, inputs (paths), estimated seconds and priority.
  They return a request id at once.
- `film h3 get` and its siblings wait for the result, as today.
- The interface crews see stays almost as it is today. Only where the work runs changes.

### 8.3 The studio scheduler (mechanical, in the supervisor)
On each tick (a few seconds) it:
- keeps between `min_workers` and `max_workers` studio jobs running, sized to the queue's estimated GPU-seconds and
  the policy below;
- packs requests into jobs, highest priority first, keeping one kind per job where loading models is costly (an H3
  job doesn't switch to Seed-VC mid-way unless the queue for H3 is empty);
- stops asking for workers when the queue is empty. A worker exits after `idle_exit_s` (default 60 s) with nothing to
  do, so a rented GPU is not held idle;
- records per request: queue wait, run time, GPU-seconds, and estimated $ (from gpulake's report and the provider
  price).

### 8.4 The director's compute policy (`film compute`)
The director doesn't place jobs. It sets the policy in `show/compute.json`:
- `max_workers`, `min_workers`;
- per-segment `priority` and `share`. Example: "s07 is on the critical path: 50% of H3 capacity until its anchor
  take is done";
- `spend_cap_usd` for GPUs;
- `prefer`: local → ssh → cloud order, as gpulake config allows.

`film compute status` shows:
- queue depth per kind;
- workers running and where;
- GPU-hours and $ so far per segment;
- the projected finish time and cost at the current rate.

The director reads it when it is woken by a "queue backed up" or "over budget" event.

### 8.5 Data movement
- A studio job gets only its inputs (a request's referenced files, small: frames, refs, prompt text, a source clip)
  and returns its outputs (MP4/WAV). It never syncs all of `/work`.
- With local GPUs, inputs and outputs are just paths on a shared disk.
- **Later, when gpulake grows service leases**, H3 can run as a warm server reachable through the coordinator. The
  coordinator would need to proxy a lease's port to the sandbox, the item listed under gpulake Limitations. That
  removes the per-job model load. The queue interface stays the same, so this is an optimisation, not a redesign.

### 8.6 No GPU at all
With `server.local_gpus: false` and a cloud provider with `spend_limit_usd`, the same harness runs. The sandbox does
only light CPU work: reading, ffprobe, small image edits and JSON. Every encode longer than a few seconds is a studio
request (NVENC). This also removes the failure that cost s01 its first try (a CPU encode under a timeout).

## 9. Quality gates (hard rules, enforced by tools)

| Check | Where | Change from today |
|---|---|---|
| Per-take: plate/anchor first frame, set rules, identity | `film h3 get` / `film h3 check` | + set rules, + anchor match |
| Speech lines found, voice check (or `film voice fix` applied) | `film speech`, `film voice check` | unchanged |
| **Segment delivery check** (`film segment deliver sNN`) | crew runs it; supervisor re-runs it on accept | **new:** duration within ±0.3 s of spec (would have caught the 0.04 s film); every scripted line heard; voice ok; identity ok; last/first frame matches anchors; critic reviews of *this* file exist |
| Accept (`film segment accept sNN`) | director | refuses a segment that fails delivery unless the crew's deadline and wrap-up are over. Accepted-at-deadline segments are flagged on the board, so the director knows to fix them in the edit or with a pickup |
| Whole-film gate | supervisor at the end | unchanged (critics, length, loudness) + no segment left flagged without a note |

## 10. Budgets and accounting

The show has three caps set by the user at launch:
- **wall time** (e.g. 4 h for 3 minutes of film);
- **LLM $** (all sessions);
- **GPU $**, passed to gpulake as the agent's `spend_limit_usd` and budget.

The director divides them among crews (`film crew start --hours --llm-usd --gpu-usd`). The supervisor enforces each
crew's caps: past its cap, a crew is wrapped up as today, never killed mid-encode. Only the director can move unused
budget from one crew to another.

LLM $ is read from OpenCode's `step_finish` events. When the provider returns no price (iwdlg1's plan and edit
sessions logged $0), it is computed from token counts with a price table in the harness.

`show/budget.json` and `film budget` show, per crew and in total:
- spent vs. cap for time, LLM $ and GPU $;
- burn rate;
- projected total.

The final report has the same table, plus critic spend (today not logged).

## 11. Failure handling

| Failure | Handling |
|---|---|
| Crew session crashes / provider limit | Crew runner resumes it, as today (402/429 waits, 401/403 stops and tells the director) |
| Crew runs out of time | Wrap-up, as today; then delivery check; if it fails, the director gets an event with the crew's takes listed and decides: extend, restart the crew with its takes (`film crew start sNN --from-crew sNN`), or finish the segment itself |
| Studio job lost (machine killed) | gpulake reruns lost jobs; requests not done are requeued |
| Director session crashes | Supervisor resumes the director session with a digest. Crews keep running meanwhile: they don't need the director to work |
| Sandbox / host restart | Supervisor restarts from `board.json` and each crew's `status.json`, then resumes sessions by their session ids |
| Over GPU spend cap | gpulake refuses new machines; the scheduler stops starting workers; the director is woken with "GPU budget spent" |

## 12. The director's context

- **The board is the memory.** `board.json` holds one line per segment (state, crew, elapsed, spend, checks, flags,
  anchors). `decisions.md` is a short log of what the director decided and why. The director rereads these, not its
  history.
- **Digests, not logs.** Crew results come as `crews/sNN/summary.md`, written by the delivery check: under 40 lines,
  with paths. The director opens frames and clips only when it judges a segment.
- OpenCode auto-compaction stays on. The director's system prompt tells it to re-read the board after compaction.

## 13. The director's loop (what its AGENTS.md asks for)

1. **Plan:** screenplay, segments (30–60 s), dependencies kept to a minimum, the bible, cast sheets and reference
   voices (with `film voice ref` and `film voice refs`).
2. **Lock sets and make anchors.** Get a set critic pass for each.
3. **Set the compute policy and budgets.** Start crews in priority order, as many as compute and budget allow (for
   3 minutes: all of them).
4. **When woken:** read the event digest and the board, then:
   - answer questions;
   - judge finished segments (watch them; accept or send back with specific notes);
   - move budget and priority to the critical path;
   - share discoveries across crews (a better plate, a voice-fix setting);
   - restart failed crews with their takes.
5. **When all segments are accepted:** edit (cut, grade, mix, title and credits). For a fix, order a pickup (one
   shot) from the crew that owns it, rather than a whole remake.
6. **Deliver** the film, notes and the budget report.

## 14. Tool surface (new or changed `film` commands)

```
film crew start|send|status|pause|resume|stop|extend|wait      director only
film ask director "Q" [--timeout M --default A] / film note director "T"      crews
film segment deliver sNN (crew) / film segment accept sNN (director)
film set lock PLACE / film set check TAKE                           director / everyone
film anchor make A-B / film anchor check VIDEO --end|--start A-B    director / crews
film compute policy|status / film budget
film h3 … / film voice fix / film speech / film encode              unchanged interface, now queued to the studio
```

## 15. What changes in the code

| File | Change |
|---|---|
| `astra-oc/film-oc.sh`, `inner-oc.sh` | Supervisor mode: start the director, run crew runners (the same loop parameterised per crew), event digest and wake-ups, board upkeep, studio scheduler tick |
| `astra-oc/oc_config.py` | `director` and `crew` agents; per-crew data dirs; `task` allowed for the director only |
| `harness/bin/film` | `crew`, `ask/note`, `segment deliver/accept`, `set`, `anchor`, `compute`, `budget`, `encode`; ownership checks; delivery check (duration, anchors) |
| `harness/bin/film_studio.py` (new) | Request queue, scheduler, worker protocol, accounting |
| `astra-studio` image (new) | H3 engine + media models + NVENC FFmpeg + Blender + worker |
| `harness/addons/director/AGENTS.md`, `addons/crew/AGENTS.md` (new) | From today's show, segment and edit addons |
| `long.py` | Kept for comparison runs; no new features |
| gpulake | Nothing needed for phase 1–3 (batch jobs, spend caps and remote providers exist). Phase 4 optional: service leases with a coordinator port proxy |

Reused unchanged: the bible format, cast sheets, critics, voice/speech checks, `film_edit.py`, the H3 prompt rules
and the playbook.

## 16. Rollout and how we judge it

| Phase | Build | Test | Success vs. iwdlg1 |
|---|---|---|---|
| 1 | `film crew`, supervisor, board, delivery check, anchors, set lock. Compute stays as today (H3 router, astra-media) | Same 3-min dialogue story | Wall ≤ 5 h (was 10.4); no lost segment; consistency ≥ 7 (was 6); lines ≥ 34/35; LLM $ ≤ 2× |
| 2 | Studio worker + queue + scheduler on the local gpulake pool (L40s); H3 router and astra-media retired for these runs | Same story | Same quality; every GPU-second visible in gpulake; held-but-idle < 10%; queue wait p90 < 2 min |
| 3 | No local GPUs: a cloud provider with a spend cap | Same story, `local_gpus: false` | Finishes within GPU $ cap; cost report matches the provider bill within 10% |
| 4 | 30-minute film | The 30-min brief | Director context holds (no lost decisions); wall time grows less than linearly with segments |
| 5 (optional) | gpulake service leases; warm H3 | Same as phase 2 | Lower GPU-$ per take |

Each phase ends with the same report: wall time, LLM $ (priced from tokens when needed), GPU-hours and $, idle %,
lines heard, voice checks, critic scores, and what failed.

## 17. Risks and open questions

**Risks**
1. **The director model may be the weak link.** DeepSeek flash handled single segments; running a whole show is
   harder. Mitigation: make the director's model configurable (a stronger model for the director, flash for crews),
   keep the hard rules in tools, and keep the supervisor's wake-ups simple.
2. **Several OpenCode processes in one sandbox.** Separate data dirs per session avoid database locks. CPU and memory
   go up with crews; heavy work moves to studio jobs, but the sandbox may still need 1 CPU per active crew.
3. **Anchor matching.** H3 first+last-frame takes may not land exactly on the anchor. Fallbacks: a short dissolve in
   the edit, or making the joint a cut (decided by the director per joint).
4. **Batch studio jobs pay model load per job.** That's ~25–30 s per H3 job after the image is cached, less when
   requests are packed. Phase 5 removes it.

**Decisions for you**
1. **Director model:** the same DeepSeek flash as the crews, or a stronger model for the director only?
2. **One sandbox for the whole show (recommended)**, or one per crew? This design takes one. It's simpler, and crews
   can see each other's work.
3. **Default caps for a 3-minute film:** e.g. 5 h wall, $5 LLM, $10 GPU?
4. **gpulake service leases:** worth adding to gpulake later (phase 5), or keep studio work as batch jobs only?

## 18. Phase 1 result: run iwdir1 (2026-12-17)

Same story, seed plan and services as iwdlg1. One director + 5 crews, DeepSeek flash for all, 6 h show budget,
1.5 h per crew. Final: `shows/iwdir1/final/film.mp4` (176.1 s).

| Metric | Target | iwdlg1 (long.py) | iwdir1 (director) |
|---|---|---|---|
| Wall time | ≤ 5 h | 10.4 h | 6.0 h (ended on the budget, not on a passing gate) |
| Lost segments | 0 | 1 (s01 0.04 s film, needed a manual reset) | 0 |
| Whole-film critic | consistency ≥ 7 | overall 7, consistency 6 | first rough cut 8/8; last cut overall 7, consistency 5–6 |
| Seams critic | — | — | continuity 3–5, overall 4–6 |
| Lines heard | ≥ 34/35 | 34/35 | 35/36 (missed one-word "Listen.") |
| LLM $ | ≤ 2× | ≈ $1.4 | $2.84 (director $0.93, 87 M tokens; crews $1.91) |
| Operator interventions | 0 | 1 reset + Lev voice fix | 1 note (file-path rule) |

What worked: the director shared passed plates between crews via `/show/anchors/shared/`, sent time checks and
interrupts, extended two crews, stopped late crews and accepted with written flaws, watched contact sheets and ran
speech checks before accepting, did its own edit fixes (rebuilt a King Tiger insert, trimmed glitches), and resumed
two crews with precise re-shoot notes (both delivered). Answers to crew questions came in 15–30 s.

What failed, and the fix for phase 1.1:
1. **Plate gate ate the crews' first hour** (s02/s04/s05: 40–60 min, 0 takes). Director makes a passing plate
   library per place (tight shots) *before* starting crews; crew budget 2.5 h.
2. **Anchors made without a plate review** → crews found the failures. Fixed: `film crew start` refuses (FILM_PLATE_GATE=1).
3. **No wardrobe/set lock**: the left-hand man changes person/costume across s01–s03; portholes appear in s02 (redo),
   s03 and s05 although the bible says none. Director must write `sets/<place>/rules.md` + one cast wardrobe sheet
   and pass them in every crew brief; the crew gate should check "no portholes" style negatives via the critic.
4. **Path confusion** (crew files are only under `/crews/RUN/work`). Docs fixed.
5. **Critic noise**: consistency 8 → 5 on similar cuts. Gate should average 2–3 critic runs or use the median.
6. **Director idled** (`sleep 1400` at the end, 23 min). Supervisor should flag long sleeps; the playbook should say
   to use `film director wait`, not `sleep`.
7. **Time-up recorded as "complete"**: the supervisor's result should say "time up" when the gate never passed.
8. Bookkeeping: crew take count shows 0 for s05 (takes dir differs); decision log stopped after the first hour
   except accepts and edits.
9. Film came out 176.1 s for a 180 s target (no length rule in the director gate for the final cut).
