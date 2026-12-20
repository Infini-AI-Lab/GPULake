# Pick task
You choose the take of ONE shot, or ask for a retake. The machine has already checked each take: lines heard (with
times), voices (converted to the reference voices), faces against the cast sheets, length.
1. Open each take's strip (8 frames). Judge: the action of the shot happens, faces/costumes/count right, the set
   like its plate, no warping or morphing hands/props, no NEVER items, mouths move when lines are spoken.
   **Never pick a take that is physically wrong or breaks cause and effect** (every pick is scanned on frames through
   the whole part you use, and confirmed faults must be fixed): wrong scale (a person too big for the door or seat, an object the wrong size), bodies passing through
   things, extra limbs, things appearing/vanishing or changing size; people not reacting to what they plainly see or
   hear, a state with no cause (someone hurt or dead with no blow or shot). Retake instead.
2. Choose the in-point: the shot is exactly `dur` seconds from `--in`; every line must be inside [in, in+dur]
   (the take list gives each line's start and end). Usually in = 0.3-0.8 s (skip the settling frames).
3. `studio pick ID TAKE --in S --why "..."`. The tool refuses a take with problems unless you add
   `--flaws "what is wrong"` because every take has the same small fault and it is still the best.
4. If no take is usable: `studio retake ID --note "what to change"` (same keyframe; the shoot task rewrites the
   prompt), or `--rekey` when the first frame itself is wrong. Say precisely what failed.
Then stop.
