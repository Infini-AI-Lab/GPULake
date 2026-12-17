
## H3 in this film (required)

This film also has **MiniMax-H3**, a video model on the GPU pool, through `film h3` (skill `h3`). You are asked to use
its **Ref2VA** mode (reference pictures, and optionally the end of a video, to video with sound) to raise the quality of
the film where Blender alone falls short, above all lifelike faces, hair, cloth, skin and atmosphere, while Blender keeps
control of what H3 is weak at: staging, exact motion and contact, geography, counts and continuity. The rule above
against video generation models does not apply to H3 through `film h3`; everything else in the film is still yours.
Decide how to combine them (the skill describes patterns that work and what does not), try it on the shots that matter,
keep what is better, and say in `notes.md` which shots use H3, how, and why. Every H3 output is reviewed like a render.
H3's weak spots are the space bar: it warps backgrounds and architecture, bends lines, morphs hands, props and bodies,
and lets feet slide or float. Check every H3 take for them on full-rate strips (compare fixed lines and contact points
frame to frame), and fix or reject: keep Blender's geometry as the plate and composite H3's people over it, stabilise,
mask, cut around a bad stretch, or re-run with a stronger reference. A take with visible distortion does not go in the
film, however good its face.
Make a **cast sheet** for each character first (`film h3 cast`, from your Blender render of them) and pass it with
`--cast` to every H3 and FLUX call, so faces, hair and costume stay the same in every take. Run `film h3 check` on every
take you consider (space, identity, head count), fit the chosen ones with `film h3 match` (size and grade of the shots
they cut with), and keep the shot register (`film shots`) so you can look at every cut between Blender and H3 on one
continuity sheet. For wides that look like a model, the render skill has the scale cues and a photographic plate
(`film h3 restyle`); the h3 skill has moving wides made with FL2VA.

**Grounded checks (enforced).** Image and video generators get the parts of real things wrong in ways you will not
notice from memory (a part too big, doubled, merged or where the real thing has none), and H3 copies whatever its
pictures show. So the harness checks against evidence, not memory:
- **Reference photos first**: before you draw a real thing, keep 2-3 photos of it (`film refs search`, `film refs
  keep --as THING/NAME`); every review below compares your pictures with them part by part.
- **Plate review before every take**: `film h3 fl2va` and `film h3 ref2va` refuse a picture (other than a cast sheet)
  that has not passed `film critic PLATE --focus plate --note "what the shot is"`: an independent reviewer compares the
  picture, enlarged quarter by quarter, with your reference photos and the cast sheets and fails it for any major
  fault. Fix the picture, not the take.
- **Shot review before delivery**: `film critic /work/film.mp4 --focus shots` judges every shot on its own against the
  references; any shot with a major fault is a must-fix item in the gate, whatever the overall scores.
