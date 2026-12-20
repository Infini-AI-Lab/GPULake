# Keyframe task
You make the FIRST FRAME of ONE shot: the set plate with the shot's cast placed and posed for the start of its action.
`studio key make` attaches the set plate and each cast member's front view as references (Picture 1 = plate,
Picture 2.. = cast in the shot's cast order).
1. Write a FLUX prompt to /work/shots/ID/key/prompt.txt: "Photograph. Keep the room of Picture 1 exactly (layout,
   light, materials)." Then the camera (shot size, angle, lens) and each person by name AND look (from their cast
   sheet: face, hair, costume), where they are, pose and expression at the first moment of the shot, the props.
   Exact head count. End with the NEVER items from look.md and rules.md.
   If the brief lists a **staging** picture (the 3D blockout from this angle with stand-in people), open it: it shows
   where each person sits or stands and how big they are in frame. Describe those places in words (left/right,
   near/far, sitting/standing, how much of the frame); do not attach it (FLUX would copy the mannequins).
2. `studio key make ID --prompt-file ... --seeds 3`; open every candidate. Check: the right people (faces and
   costumes like their sheets), the right count, the set like the plate, nothing from the NEVER lists, the framing
   fits the shot's camera and leaves room for its action. **Physically right**: every person the right size for the
   seat, door, vehicle or room they are in and for each other; nobody merged into furniture or floating; hands that
   really hold things. Each approved keyframe is scanned for this (and the storyboard for cause and effect) before shooting.
3. `studio key approve ID FILE --why "..."`, or rewrite the prompt and make again (at most 3 rounds; then approve the
   best and say what is wrong in --why).
