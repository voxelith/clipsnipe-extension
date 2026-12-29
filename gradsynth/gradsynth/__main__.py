"""python -m gradsynth {ui, fit, render, bench}"""
import argparse
import json
import time
from pathlib import Path

import torch

from . import presets
from .audio import read_wav, write_wav
from .fit import fit, pick_device
from .graph import Graph, render_patch


def load_patch(name):
    return presets.get(name) if name in presets.PRESETS else json.loads(Path(name).read_text())


def cmd_fit(a):
    target = read_wav(a.target, a.sr)
    names = ["additive", "fm", "subtractive", "string", "modal"] if a.patch == "all" else [a.patch]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for name in names:
        t = time.time()
        for r in fit(load_patch(name), target, a.sr, a.steps, a.population, transport=a.transport,
                     max_seconds=a.max_seconds, seed=a.seed, device=a.device):
            print(f"\r{Path(name).stem:12} step {r.step:4}/{r.steps}  loss {r.loss:.4f} (from {r.start_loss:.4f})", end="")
        print(f"  {time.time() - t:.1f}s")
        stem = Path(name).stem
        (out / f"{stem}.json").write_text(json.dumps(r.patch, indent=1))
        write_wav(str(out / f"{stem}.wav"), r.audio, a.sr)
        results.append((r.loss, stem))
    if len(results) > 1:
        print("best:", ", ".join(f"{n} {l:.4f}" for l, n in sorted(results)))


def cmd_render(a):
    x = render_patch(load_patch(a.patch), a.seconds, a.sr, 2 ** (a.semitones / 12))
    write_wav(a.out, x, a.sr)


def cmd_bench(a):
    """Time one training step (forward + loss + backward) per device and population."""
    from .loss import SpectralLoss
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else []) + (["mps"] if torch.backends.mps.is_available() else [])
    n = int(a.seconds * a.sr)
    print(f"{a.patch}, {a.seconds}s at {a.sr} Hz, ms per step")
    for d in devices:
        def sync():
            if d != "cpu":
                getattr(torch, d).synchronize()
        g = Graph(load_patch(a.patch))
        loss = SpectralLoss(torch.randn(n, device=d))
        for pop in a.populations:
            u = {k: v.repeat(pop, *[1] * (v.dim() - 1)).requires_grad_() for k, v in g.initial(d).items()}
            for i in range(6):
                if i == 1:  # first step warms up
                    sync()
                    t = time.time()
                torch.autograd.grad(loss(g.render(u, n, a.sr), 1.).sum(), list(u.values()), allow_unused=True)
            sync()
            ms = (time.time() - t) / 5 * 1000
            print(f"  {d:5} population {pop:4}: {ms:8.1f}  ({ms / pop:.2f} per candidate)")


def cmd_ui(a):
    from .server import serve
    serve(a.port, pick_device(a.device), a.sr)


def main():
    ap = argparse.ArgumentParser(prog="gradsynth", description=__doc__)
    sub = ap.add_subparsers(required=True)
    p = sub.add_parser("ui", help="node editor in the browser")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--device", default="auto")
    p.add_argument("--sr", type=int, default=22050, help="sample rate used while fitting")
    p.set_defaults(fn=cmd_ui)
    p = sub.add_parser("fit", help="learn a sound from a WAV file")
    p.add_argument("target")
    p.add_argument("--patch", default="all", help="preset name, patch JSON, or 'all' to try each method")
    p.add_argument("--out", default="out")
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--population", type=int, default=16)
    p.add_argument("--transport", type=float, default=1.0, help="weight of the transport loss (0 = off)")
    p.add_argument("--max-seconds", type=float, default=3.)
    p.add_argument("--sr", type=int, default=22050)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.set_defaults(fn=cmd_fit)
    p = sub.add_parser("render", help="render a patch to WAV")
    p.add_argument("patch")
    p.add_argument("out")
    p.add_argument("--seconds", type=float, default=2.)
    p.add_argument("--semitones", type=float, default=0.)
    p.add_argument("--sr", type=int, default=44100)
    p.set_defaults(fn=cmd_render)
    p = sub.add_parser("bench", help="compare CPU and GPU step times")
    p.add_argument("--patch", default="hybrid")
    p.add_argument("--seconds", type=float, default=2.)
    p.add_argument("--sr", type=int, default=22050)
    p.add_argument("--populations", type=int, nargs="+", default=[1, 8, 32])
    p.set_defaults(fn=cmd_bench)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
