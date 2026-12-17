---
name: audio
description: Editing, composing and mixing sound with code - measuring loudness, looking at waveforms and spectrograms, cutting and crossfading, dialogue clean-up, ducking music under dialogue, composing a score as MIDI and rendering it with a General MIDI soundfont, sound effects layering, loudness normalisation for delivery.
---

# Sound with code

You cannot hear. You work on sound with tools that measure it and draw it, and with code that makes it.

## See and measure
- `film audio FILE` (video or WAV): integrated loudness (LUFS), true peak, clipping, per-second level, silent gaps, and a
  picture (waveform over a spectrogram, time in seconds) - open it. Dialogue shows as banded energy in 100-4000 Hz;
  music as steady harmonic lines; explosions as broadband bursts; clicks as thin vertical lines.
- `film speech FILE`: what is said, with times, and whether each scripted line is there (`--script`).
- `film voice check FILE`: whether each line is in its character's reference voice (`bible/voices/<id>.wav`);
  `film voice fix FILE --out NEW` converts drifted lines to that voice with their timing kept (Seed-VC, GPU).
- `ffmpeg -i F -af ebur128=peak=true -f null -` for a loudness log; `astats` for levels per channel.

## Edit
- Work at 48 kHz stereo WAV (`ffmpeg -i in.mp4 -vn -ar 48000 -ac 2 a.wav`); put the result back with
  `ffmpeg -i video.mp4 -i mix.wav -map 0:v -map 1:a -c:v copy -c:a aac -b:a 192k -shortest out.mp4`.
- Cuts: 5-10 ms fades at every edit point (`afade`) or crossfade (`acrossfade=d=0.05`) so nothing clicks. Sound
  across a picture cut (J and L cuts) makes joins feel natural.
- Clean-up: `highpass=f=80` removes rumble under dialogue, `afftdn` light denoise, `deesser`, `alimiter` on peaks.
- Python: numpy + soundfile (read/write), scipy.signal (filters), pydub (quick edits), pyloudnorm (loudness).
- Stems: `film stems F --out DIR` (htdemucs on the GPU service; seconds per minute of sound) separates
  dialogue from everything else, so you can replace a take's music or noise but keep its lip-synced lines.

## Compose
- Write the score as MIDI with `pretty_midi` (tempo, instruments by General MIDI program, notes with velocities,
  control changes for swells), render it with fluidsynth and the General MIDI soundfont:
  `fluidsynth -ni -F cue.wav -r 48000 $FLUID_SOUNDFONT cue.mid`, then shape it
  with ffmpeg (reverb with `aecho` or a convolution, EQ, fades).
- Write to the picture: list the times of cuts and beats (`film motion`, the edit's boundaries) and put musical events
  on them; hold back in dialogue, rise into action, and let silence play where it is stronger. Leitmotifs: a short
  theme per character or idea, varied by instrument and tempo across the film.
- Strings and low brass, solo piano, solo voice-like pads, low drums suit a war drama; avoid wall-to-wall music.
- Synthesis for sound design: numpy noise bursts through filters and envelopes for wind, rumble, distant guns.

## Mix and deliver
- Levels: dialogue on top (about -20 to -16 LUFS short-term during lines), effects and ambience under it, music ducked
  6-12 dB under dialogue (`sidechaincompress` with the dialogue as the key, or volume automation from the
  transcript's times).
- Even out levels between pieces cut from different takes before the final mix.
- Final: `loudnorm=I=-16:TP=-1.5:LRA=11` (two passes for accuracy), AAC 192k. Check with `film audio` again.

## Image notes
- Soundfont: `$FLUID_SOUNDFONT` = `/usr/share/sounds/sf2/FluidR3_GM.sf2` (General MIDI, MIT). sox, fluidsynth,
  pretty_midi, mido, pydub, pyloudnorm, soundfile, scipy and librosa are installed. Heavy models never run on this
  sandbox's CPUs (they are shared with the whole cluster): `film speech` and `film stems` run on the astra-media GPU
  service. Do not run demucs, whisper, torch models or other heavy number-crunching here; light work (ffmpeg cuts,
  sox, fluidsynth, numpy on a few minutes of sound) is fine.
