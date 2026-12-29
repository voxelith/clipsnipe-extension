"""python -m gradsynth {setup, ui, fit, render, export, dataset, learn}"""
import argparse
import json
import time
from pathlib import Path

from . import presets


def load_patch(name):
    if name in presets.PRESETS:
        return presets.get(name)
    if not Path(name).exists():
        raise SystemExit(f"{name}: not a preset ({', '.join(presets.PRESETS)}) or a patch file")
    return json.loads(Path(name).read_text(encoding="utf-8"))


def fit_options(a):
    return dict(steps=a.steps, population=a.population, max_seconds=a.max_seconds, seed=a.seed, device=a.device)


def cmd_setup(a):
    from .cmajor import setup
    setup(a.source)


def cmd_fit(a):
    from .audio import read, write_wav
    from .fit import Target, fit
    vel = a.velocities or [1.] * len(a.targets)
    if len(vel) != len(a.targets):
        raise SystemExit("give one velocity per target")
    targets = [Target(read(t, a.sr), v, 0., t) for t, v in zip(a.targets, vel)]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for name in list(presets.PRESETS) if a.patch == "all" else [a.patch]:
        t, stem = time.time(), Path(name).stem
        for r in fit(load_patch(name), targets, a.sr, **fit_options(a)):
            print(f"\r{stem:12} step {r.step:4}/{r.steps}  distance {r.loss:.3f} (from {r.start_loss:.3f})", end="", flush=True)
        print(f"  {time.time() - t:.0f}s")
        (out / f"{stem}.json").write_text(json.dumps(r.patch, indent=1), encoding="utf-8")
        for k, x in enumerate(r.audio):
            write_wav(str(out / (f"{stem}.wav" if len(r.audio) == 1 else f"{stem}_{k}.wav")), x, a.sr)
        results.append((r.loss, stem))
    if len(results) > 1:
        print("closest:", ", ".join(f"{n} {l:.3f}" for l, n in sorted(results)))


def cmd_render(a):
    from .audio import write_wav
    from .graph import render_patch
    write_wav(a.out, render_patch(load_patch(a.patch), a.seconds, a.sr, a.semitones, a.velocity), a.sr)


def cmd_export(a):
    from .graph import export_patch
    print("wrote", export_patch(load_patch(a.patch), a.out, a.name, a.root))


def cmd_dataset(a):
    from . import dataset
    from .plugin import Plugin
    p = Plugin(a.plugin, a.name)
    try:
        if a.preset:
            p.load_preset(a.preset)
        if a.edit:
            print("Set the plugin up in its window, then close it.")
            p.edit()
        if a.list:
            for q in p.parameters():
                print(f"{q['name']:32} {q['value']:.3f}  {q['text']}{'  (not varied by default)' if q['dull'] or q['discrete'] else ''}")
            return
        if not a.out:
            raise SystemExit("give --out, a folder for the dataset")
        for done, total, message in dataset.generate(p, a.out, a.notes, [v / 127 for v in a.velocities], a.variations, a.vary, a.spread, a.seconds, a.sr, seed=a.seed):
            print(f"\r{done}/{total}  {message}", end="", flush=True)
        print()
    finally:
        p.close()


def cmd_learn(a):
    from . import dataset
    last = None
    for g, k, n, r in dataset.learn(a.folder, load_patch(a.patch), a.sr, **fit_options(a)):
        if last not in (None, g):
            print()
        last = g
        print(f"\r[{k + 1}/{n}] {g:16} step {r.step:4}/{r.steps}  distance {r.loss:.3f} (from {r.start_loss:.3f})", end="", flush=True)
    print(f"\npatches are in {Path(a.folder) / 'patches'}")


def cmd_ui(a):
    from .fit import pick_device
    from .server import serve
    serve(a.port, pick_device(a.device), a.sr)


def main():
    ap = argparse.ArgumentParser(prog="gradsynth", description="Learn percussion patches from recordings and plugins.")
    sub = ap.add_subparsers(required=True, metavar="command")

    def command(name, fn, help):
        p = sub.add_parser(name, help=help)
        p.set_defaults(fn=fn)
        return p

    def fitting(p):
        p.add_argument("--steps", type=int, default=300)
        p.add_argument("--population", type=int, default=12)
        p.add_argument("--max-seconds", type=float, default=2.)
        p.add_argument("--sr", type=int, default=44100)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--device", default="auto", help="where the loss runs: auto, cpu, cuda, mps")

    p = command("setup", cmd_setup, "build the Cmajor code generator (once)")
    p.add_argument("--source", help="an existing Cmajor checkout; otherwise it is downloaded")
    p = command("ui", cmd_ui, "node editor in the browser")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--device", default="auto")
    p.add_argument("--sr", type=int, default=44100, help="sample rate used while learning")
    p = command("fit", cmd_fit, "learn a patch from one or more recordings of the same sound")
    p.add_argument("targets", nargs="+")
    p.add_argument("--velocities", type=float, nargs="+", help="0..1, one per target")
    p.add_argument("--patch", default="taiko", help="preset, patch JSON, or 'all'")
    p.add_argument("--out", default="out")
    fitting(p)
    p = command("render", cmd_render, "render a patch to WAV")
    p.add_argument("patch")
    p.add_argument("out")
    p.add_argument("--seconds", type=float, default=3.)
    p.add_argument("--semitones", type=float, default=0.)
    p.add_argument("--velocity", type=float, default=1.)
    p.add_argument("--sr", type=int, default=44100)
    p = command("export", cmd_export, "write a playable Cmajor patch for a DAW")
    p.add_argument("patch")
    p.add_argument("out", help="folder")
    p.add_argument("--name", default="Learned Hit")
    p.add_argument("--root", type=int, default=60, help="MIDI note that plays the patch at its own pitch")
    p = command("dataset", cmd_dataset, "query a VST3/AU instrument for hits to learn from")
    p.add_argument("plugin")
    p.add_argument("--out")
    p.add_argument("--name", help="which plugin, if the file holds several")
    p.add_argument("--list", action="store_true", help="list parameters and stop")
    p.add_argument("--edit", action="store_true", help="open the plugin's window first")
    p.add_argument("--preset", help="a .vstpreset to load first")
    p.add_argument("--notes", type=int, nargs="+", default=[60])
    p.add_argument("--velocities", type=int, nargs="+", default=[127, 80, 40], help="1..127")
    p.add_argument("--variations", type=int, default=1, help="random parameter settings to sample")
    p.add_argument("--vary", nargs="+", help="parameters to randomise; default: every musical-looking one")
    p.add_argument("--spread", type=float, default=1., help="1 = anywhere, less = near the current setting")
    p.add_argument("--seconds", type=float, default=2.5)
    p.add_argument("--sr", type=int, default=44100)
    p.add_argument("--seed", type=int, default=0)
    p = command("learn", cmd_learn, "learn one patch per sound in a dataset or folder")
    p.add_argument("folder")
    p.add_argument("--patch", default="taiko")
    fitting(p)
    a = ap.parse_args()
    try:
        a.fn(a)
    except (ValueError, RuntimeError, OSError) as e:
        raise SystemExit(f"error: {e}") from None


if __name__ == "__main__":
    main()
