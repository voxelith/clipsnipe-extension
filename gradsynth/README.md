# gradsynth

A node-based synthesizer that learns sounds. Wire up a patch, give it a
recording, and gradient descent sets the knobs. The result is an ordinary patch
you can edit, save and play at other pitches.

This is a prototype. It is self-contained and independent of the browser
extension in the rest of this repository.

## Run it

```bash
cd gradsynth
pip install -r requirements.txt
python -m gradsynth ui
```

Open http://127.0.0.1:8765, load a target sound, choose a preset patch and press
**Learn sound**. The device is picked automatically: CUDA, then Apple MPS, then
CPU.

From the command line (PCM WAV input):

```bash
python -m gradsynth fit sound.wav                    # try each method, print a ranking
python -m gradsynth fit sound.wav --patch hybrid     # one preset, or a path to a patch JSON
python -m gradsynth render out/fm.json up5.wav --semitones 5
python -m gradsynth bench                            # CPU against your GPU
```

## Nodes

| Family | Nodes |
|---|---|
| Additive | `Additive`: 40 partials, each with a learned amplitude curve |
| FM | `FMOp`: sine operator with feedback; stack them through `pm` |
| Subtractive | `Osc` (saw to pulse), `Noise`, `Filter` (lowpass to bandpass to highpass) |
| Physical | `String` (waveguide), `Modal` (24 resonances), `Strike` (exciter) |
| Control | `Pitch`, `Env`, `LFO` |
| Utility | `VCA`, `Mixer`, `Out` |

Square ports accept modulation, and its depth is learned too. A new node is one
decorated function in `nodes.py`; the optimizer and editor pick it up from there.

## How it works

- **No per-sample loops.** Filters, the string's feedback loop and FM feedback
  are computed in parallel forms (frequency domain or fixed point), so they suit
  a GPU and backpropagate cheaply. The tests check the string against a literal
  delay loop.
- **Many candidates at once.** A population of random starts is trained as one
  batch and thinned out as it goes, because synth parameters are full of local
  minima. This is where a GPU should pay off.
- **Loss.** Multi-resolution spectrogram distance, plus an early "transport" term
  measuring how far energy must move in frequency.
- **Backprop does not work for pitch.** Changing a frequency shifts the phase of
  every later sample, which covers the loss in tiny steep ripples, and the exact
  gradient follows a ripple. So pitch, ratios and similar parameters have their
  slope measured across a finite, shrinking distance, using two extra
  forward-only renders per step. Everything else uses backprop.

## Measurements

Distance to four real recordings (lower is better; 1 s clip, 200 steps, 8
candidates, one seed):

| | Additive | FM | Subtractive | String | Modal |
|---|---|---|---|---|---|
| Guitar A2 | **0.32** | 0.70 | 0.60 | 0.70 | 0.60 |
| Cello A2 | **0.35** | 0.71 | 0.59 | 0.78 | 0.72 |
| Xylophone C5 | 0.52 | 0.70 | 0.79 | 0.79 | **0.51** |
| Trumpet A3 | **0.52** | 0.85 | 0.67 | 0.93 | 1.05 |

Additive has about 640 parameters against a few dozen for FM or subtractive, so
it matches best but gives you the least meaningful knobs.

Measured slope against plain autograd:

- Finding 233 Hz from starts 11 to 42% away: 32 of 32 runs landed within 0.1 Hz.
  With autograd the runs ended between 211 and 237 Hz.
- On the recordings (string, FM and subtractive; 120 steps): better in 9 of 12
  fits, tied in 1, slightly worse in 2.

## Limits

- Only tested on CPU so far; CUDA and MPS are supported in code but unverified.
- One pitched note at a time. Chords and speech are out of reach of these patches.
- Not real time: each key press renders a whole note, then plays it.
- Patches cannot contain feedback loops between nodes.
- `String` and `Modal` use their pitch input's average, so they ignore vibrato.
- The patch's structure is yours to choose; only its parameters are learned.
