# gradsynth

A node-based percussion synthesizer that learns sounds. Wire up a patch, give it
a recording or point it at a plugin, and it learns the knobs, by gradient descent or evolution. All DSP
is written in [Cmajor](https://cmajor.dev). A learned patch plays in real time in the
editor and exports as a Cmajor instrument.

This is a prototype, independent of the browser extension in the rest of this
repository.

> **The UI is ugly on purpose.** Windows 98, wood panelling, gel buttons and a
> GeoCities page are a reminder to design a real one. Replace the stylesheet at
> the top of `gradsynth/ui.html`.

## Run it

Needs Python 3.10 or later, git, and `clang++` or `g++` (without either, the
`ziglang` package stands in; it also builds the real-time player).

```bash
cd gradsynth
pip install -r requirements.txt
python -m gradsynth setup    # once: downloads and builds Cmajor's compiler front end
python -m gradsynth ui
```

Open http://127.0.0.1:8765, drop in a hit, pick a preset from Start and press
**Learn It!**

Every command starts with `python -m gradsynth`:

| Command | |
|---|---|
| `fit hit.wav --patch taiko` | Learn one sound. `--patch all` tries every preset and ranks them |
| `fit soft.wav hard.wav --velocities 0.4 1` | Learn velocity layers together, as one patch |
| `dataset Drum.vst3 --out hits --notes 48 60 --variations 50` | Query a plugin |
| `learn hits --patch boom` | One patch per sound in a dataset, or in any folder of audio |
| `render out/taiko.json hit.wav --velocity 0.6` | Render a patch |
| `export out/taiko.json MyDrum` | Write a playable `.cmajorpatch` |

## Playing

Click anywhere, wait for **ON AIR**, and play: mouse, computer keys A to K, or a MIDI
keyboard or pad (**Connect MIDI**; needs a browser with Web MIDI). Note 60 is the
patch's own pitch.

- The patch runs as WebAssembly in the browser's audio thread, eight voices at most.
  It is the same Cmajor code that was learned, and output matches the training
  render, apart from a soft ceiling that keeps loud rolls from clipping.
- Knobs act while the sound rings. Changing modules, cables or custom code recompiles
  in the background, about a second each; the first one after installing takes longer.
- **Restrike same drum** adds each hit to the drum that is already ringing, so rolls
  build up. Otherwise each hit is a fresh copy.
- Esc silences everything.

## Modules

| Family | Modules |
|---|---|
| Exciter | `Strike` (mallet or stick contact) |
| Physical | `Membrane` (drum head), `Waveguide` (cymbals, gongs), `Plate` (the same from 336 modes), `Modal` (24 free resonances), `String` |
| Subtractive | `Boom` (falling sub), `NoiseBands`, `Osc`, `Noise`, `Filter` |
| FM | `Metal` (bells, clangs), `FMOp` |
| Additive | `Additive` (16 harmonics) |
| Effect | `Comb` (twelve parallel combs), `Drive`, `Room` |
| Control, utility | `Env`, `LFO`, `VCA`, `Mixer`, `Out` |
| Custom | Your own Cmajor code |

Each is one file in `gradsynth/modules/`. Drop another in and it appears in the
editor. The `{}` button on a node shows its code and can turn it into a custom copy.

### Cymbals and gongs

`Waveguide` is one short feedback loop through 24 allpass filters of random length. They smear a
hit into a wash. A short loop alone would ring with fixed tones, and a long one repeats audibly,
so every allpass drifts slowly at random. **Drift** sets how far and **Drift rate** how fast.
**Delay drift** adds a wandering delay line as well. The presets lock all three, because the
learner's score prefers fixed tones.

Between those stages the wave bends its own phase: its height sets its speed, so its slopes
steepen as it travels. That is the bloom. **Bloom** sets how fast it builds. A hard stick is
steep already and shimmers at once; a soft mallet has to climb there, and a tap never does.
Each allpass is a rotation, which cannot add energy.

A bloom is chaotic: a rounding error grows until two renders differ like two strikes of the
same gong. An exported or live patch matches in spectrum, not sample for sample.

`Comb` is a separate bank of twelve parallel combs that colours it. **Nesting** hides an allpass
comb inside each, which bends its harmonics out of line, after Ahn and Dudas, "Musical
Applications of Nested Comb Filters for Inharmonic Resonator Effects" (ICMC 2013), as described
in summaries of the paper. At 0 they are plain combs.

`Plate` is the earlier modal model. It copies individual partials more closely, but sounds more
mechanical and needs over 300 modes. No preset uses it now.

### Custom Cmajor code

Add **Custom Cmajor Code**, edit, and press Ctrl+Enter. Endpoints become controls:

```
input event  float trigger;                               // velocity, on each hit
input value  float pitch;                                 // played note / root note
input stream float in;                                    // signal input
input value  float decay [[ min: 0.1, max: 9, init: 1 ]];  // knob
input stream float depth [[ min: 0, max: 1, init: 0 ]];    // knob with a modulation port
input value  float<8> levels [[ min: 0, max: 1 ]];         // row of bars
output stream float out;                                  // output, as many as you like
```

Extra annotations: `name`, `unit`, `log: true`, and `phase: true`, which belongs on
anything that changes a frequency or a delay time (see below). Your knobs are learned
like any other.

## Plugins and datasets

VST3 and, on macOS, Audio Unit instruments run in a separate process, so a crash
does not take the editor down. VST2, CLAP and effects cannot be loaded.

A dataset is notes x velocities x random settings of the parameters you tick,
saved as WAV files plus a `manifest.json` with the settings behind each one.
Hits that share settings are learned together as one patch. Learned patches record
those plugin settings too, giving you pairs of plugin and synth settings.

## How it works

- **One source for the DSP.** Cmajor's compiler turns a patch into C++. That is
  compiled twice: as is, and with every float replaced by a value that carries 16
  derivatives. So gradients are those of the real code, custom modules included.
- **CPU for sound, GPU for the loss.** Percussion synthesis is a chain of
  per-sample feedback, which suits a CPU: a taiko hit renders about 70
  times faster than real time on one core. Only the spectral loss runs on a GPU if there is one.
- **Many candidates.** Several starting points, some seeded by analysing the
  target, are trained together and thinned out along the way.
- **Evolution where slopes fail.** Sliding a comb drags its teeth past the target's one by
  one, and a loop that bends its own phase is chaotic. Patches with a `Comb` or `Waveguide`
  (up to 60 learned values) use CMA-ES instead: render a cloud of settings, keep the better half,
  reshape the cloud. For a waveguide it first learns the strike and bloom by brightness over
  time alone, then keeps those and learns the rest.
- **Pitch gets two methods.** A tiny change of frequency shifts the phase of every
  later sample, so its exact slope can mislead. Tables of frequencies marked `phase`
  have their slope measured across a finite, shrinking distance instead. For single
  frequencies neither method always wins, so half the candidates use each.

## Measurements

Default settings, 1.5 s, one seed. Distance starts at the best untrained candidate;
0 is identical, and lower is better. These took 11 to 213 s each on 4 CPU cores.

| Recording | Preset | Start | Learned |
|---|---|---|---|
| Woodblock | snap | 1.16 | 0.50 |
| Taiko | taiko | 1.28 | 0.61 |
| Tom | taiko | 1.22 | 0.77 |
| Tubular bell | metal | 1.14 | 0.74 |
| Timpani | taiko | 1.65 | 1.08 |
| Kick | boom | 2.07 | 1.06 |
| Orchestra hit | everything | 2.23 | 1.21 |
| Acoustic snare | snap | 1.63 | 1.05 |
| Electronic snare | snap | 2.51 | 1.73 |
| Reverse cymbal | cymbal, with the earlier `Plate` | 3.17 | 2.24 |

The last two are poor matches. The presets are built around a strike and decay, so
a swell needs a different patch.

The cymbal, gong, conga and timbale presets come with settings learned from recordings. Share
of energy between 1.5 and 10 kHz, at the strike and half a second later:

| Hit | Real | Preset |
|---|---|---|
| Gong, 100% | -27, then -7 dB | -22, then -9 dB |
| Gong, 55% | -57, then -27 dB | -42, then -25 dB |
| Gong, 25% | -66, then -69 dB | -63, then -56 dB |
| Cymbal, 100% | -7, then 0 dB | -3, then -2 dB |
| Cymbal, 35% | -21, then -10 dB | -26, then -3 dB |

The waveguide has no control over single partials, so it is not a close copy of one instrument.
Averaged over semitone bands it is 9 to 16 dB off, where `Plate` was 5 to 7 dB.

Measured on an earlier version:

- Recovering the pitch of the synth's own falling sub, from starts 10 to 25% away:
  15 of 16 within 1%.
- One patch for a test plugin's three velocities and a second note: 1.63 to 0.49. At
  full, 60% and 25% velocity its peaks were 1, 0.57 and 0.23; learned, 1, 0.59 and 0.27.

## Limits

- Mono. Real-time playing happens in the browser; to play in a DAW, export.
- Three gong hits of 3 s take about 2.5 minutes to learn on 4 CPU cores (100 steps).
- An export is `.cmajor` source. Open it with the Cmajor plugin or tools, which can
  also build a VST3, AU or CLAP. Tables and modulation depths are fixed in the export.
- The patch's structure is yours to choose; only its parameters are learned.
- No feedback loops between nodes.
- Tested on Linux only. macOS, Windows, a GPU for the loss, and commercial plugins
  are untested; plugin hosting was checked with a small VST3 built for the purpose.

## Licences

Cmajor is GPLv3 or commercial. `setup` downloads it and nothing of it is stored here.
Its licence says C++ generated from your own Cmajor code is yours. pedalboard, which
hosts the plugins, is GPLv3.

The learned presets hold parameters only, no audio. Cymbal, gong and conga were learned from
the [Versilian Community Sample Library](https://github.com/sgossner/VCSL) (CC0), and the
timbale from the FluidR3 General MIDI soundfont (MIT).

## Tests

```bash
pip install pytest
python -m pytest tests
```
