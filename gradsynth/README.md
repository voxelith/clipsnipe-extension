# gradsynth

A node-based percussion synthesizer that learns sounds. Wire up a patch, give it
a recording or point it at a plugin, and gradient descent sets the knobs. All DSP
is written in [Cmajor](https://cmajor.dev), and a learned patch exports as a
playable Cmajor instrument.

This is a prototype, independent of the browser extension in the rest of this
repository.

> **The UI is ugly on purpose.** Windows 98, wood panelling, gel buttons and a
> GeoCities page are a reminder to design a real one. Replace the stylesheet at
> the top of `gradsynth/ui.html`.

## Run it

Needs Python 3.10 or later, git, and `clang++` or `g++` (without either, the
`ziglang` package stands in).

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

## Modules

| Family | Modules |
|---|---|
| Exciter | `Strike` (mallet or stick contact) |
| Physical | `Membrane` (drum head), `Modal` (24 free resonances), `String` |
| Subtractive | `Boom` (falling sub), `NoiseBands`, `Osc`, `Noise`, `Filter` |
| FM | `Metal` (cymbals, gongs), `FMOp` |
| Additive | `Additive` (16 harmonics) |
| Effect | `Drive`, `Room` |
| Control, utility | `Env`, `LFO`, `VCA`, `Mixer`, `Out` |
| Custom | Your own Cmajor code |

Each is one file in `gradsynth/modules/`. Drop another in and it appears in the
editor. The `{}` button on a node shows its code and can turn it into a custom copy.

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
- **Pitch gets two methods.** A tiny change of frequency shifts the phase of every
  later sample, so its exact slope can mislead. Tables of frequencies marked `phase`
  have their slope measured across a finite, shrinking distance instead. For single
  frequencies neither method always wins, so half the candidates use each.

## Measurements

Fits to real drum recordings are still running; results will go here.

## Limits

- Mono, one hit at a time. The editor renders each hit and then plays it; for
  real-time playing, export.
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

## Tests

```bash
pip install pytest
python -m pytest tests
```
