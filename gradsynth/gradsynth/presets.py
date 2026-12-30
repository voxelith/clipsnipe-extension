"""Starting patches for cinematic percussion."""
import copy
import json
from pathlib import Path

# Settings learned from recordings of real instruments (sources in the README), by preset and node.
LEARNED = json.loads((Path(__file__).parent / "learned.json").read_text(encoding="utf-8"))


def _n(id, type, x, y, lock=(), **params):
    return dict(id=id, type=type, x=x, y=y, params=params, lock=list(lock))


def _e(src, dst, amount=None):
    to, port = dst.split(".")
    e = {"from": src, "to": to, "port": port}
    if amount is not None:
        e["amount"] = amount
    return e


def taiko():
    """Big drum: mallet into an ideal head and a set of free shell modes, sub weight, skin noise, room."""
    return dict(
        nodes=[_n("mallet", "Strike", 20, 20, contact=3., grit=0.15), _n("head", "Membrane", 290, 20, freq=68., decay=1.1, hit=0.01),
               _n("sub", "Boom", 290, 400, freq=52., sweep=0.8, sweepTime=0.04, decay=0.9), _n("skin", "NoiseBands", 20, 400, level=0.15),
               _n("shell", "Modal", 290, 760, hit=0.3), _n("mix", "Mixer", 560, 60, gainA=0.5, gainB=0.3, gainC=0.5, gainD=1.), _n("drive", "Drive", 830, 60, drive=1.5, mix=0.3),
               _n("room", "Room", 830, 300, decay=2.2, size=1.4, mix=0.12), _n("out", "Out", 1100, 60, level=0.205)],
        edges=[_e("mallet", "head.in"), _e("head", "mix.a"), _e("sub", "mix.b"), _e("skin", "mix.c"), _e("shell", "mix.d"),
               _e("mix", "drive.in"), _e("drive", "room.in"), _e("room", "out.in")])


def boom():
    """Trailer hit: distorted falling sub with a noise transient and a long tail."""
    return dict(
        nodes=[_n("sub", "Boom", 20, 20, freq=38., sweep=2.2, sweepTime=0.08, decay=3.5, drive=3.),
               _n("crack", "NoiseBands", 290, 20, level=0.4), _n("body", "Membrane", 20, 400, freq=60., decay=0.7),
               _n("mix", "Mixer", 560, 20, gainA=1., gainB=0.4, gainC=0.4), _n("drive", "Drive", 830, 20, drive=4., tone=3500.),
               _n("room", "Room", 830, 270, decay=5., size=2.2, mix=0.3), _n("out", "Out", 1100, 20, level=1.4)],
        edges=[_e("sub", "mix.a"), _e("crack", "mix.b"), _e("body", "mix.c"), _e("mix", "drive.in"), _e("drive", "room.in"), _e("room", "out.in")])


def metal():
    """Anvil, bell or pipe: free resonances seeded from the target's partials."""
    return dict(
        nodes=[_n("modes", "Modal", 290, 20), _n("ping", "NoiseBands", 20, 20, level=0.05, attack=0.0003),
               _n("mix", "Mixer", 560, 20, gainA=1., gainB=0.5), _n("room", "Room", 830, 20, mix=0.05), _n("out", "Out", 1100, 20, level=0.95)],
        edges=[_e("modes", "mix.a"), _e("ping", "mix.b"), _e("mix", "room.in"), _e("room", "out.in")])


def _plate(level, stick, **plate):
    return dict(
        nodes=[_n("stick", "Strike", 20, 20, **stick), _n("plate", "Plate", 290, 20, **plate),
               _n("mix", "Mixer", 560, 20, gainA=1., gainB=0.02), _n("room", "Room", 830, 20, mix=0.05), _n("out", "Out", 1100, 20, level=level)],
        edges=[_e("plate", "mix.a"), _e("stick", "mix.b"), _e("mix", "room.in"), _e("room", "out.in")])


def cymbal():
    """Suspended, crash and ride cymbals: a dense plate that crashes harder the harder it is hit."""
    return _plate(2.5, dict(contact=0.3, grit=0.4), cascade=20., tonal=0.1)


def gong():
    """Gongs and tam-tams: heavy low plate, soft mallet, slow bloom into the shimmer."""
    return _plate(2.8, dict(contact=6., grit=0.1), low=600., bend=1.5, hardness=500., velHard=0.8,
                  decay=16., decayHigh=2.5, cascade=150., tonal=0.5, glide=-0.01)


def combs():
    """Metal from sixteen nested combs in parallel: brash and ringing. Less exact than the plate."""
    return dict(
        nodes=[_n("stick", "Strike", 20, 20, contact=0.3, grit=0.4), _n("comb", "Comb", 290, 20), _n("noise", "NoiseBands", 20, 420, level=0.3),
               _n("mix", "Mixer", 560, 20, gainA=1., gainB=0.5), _n("room", "Room", 830, 20, mix=0.05), _n("out", "Out", 1100, 20, level=1.)],
        edges=[_e("stick", "comb.in"), _e("comb", "mix.a"), _e("noise", "mix.b"), _e("mix", "room.in"), _e("room", "out.in")])


def _hand_drum(level, strike, head, body, slap):
    return dict(
        nodes=[_n("strike", "Strike", 20, 20, **strike), _n("head", "Membrane", 290, 20, hit=0.01, **head), _n("body", "Modal", 290, 420, hit=0.3, **body),
               _n("slap", "NoiseBands", 20, 420, **slap), _n("mix", "Mixer", 560, 20, gainA=0.5, gainB=1., gainC=0.5),
               _n("room", "Room", 830, 20, mix=0.04, size=0.6, decay=0.8), _n("out", "Out", 1100, 20, level=level)],
        edges=[_e("strike", "head.in"), _e("head", "mix.a"), _e("body", "mix.b"), _e("slap", "mix.c"), _e("mix", "room.in"), _e("room", "out.in")])


def conga():
    """Congas and bongos: a hand on thick skin, over the free modes of a real, unevenly tuned drum."""
    return _hand_drum(0.3, dict(contact=2., grit=0.1), dict(freq=165., decay=0.7, position=0.6, glide=0.03), {}, dict(level=0.15))


def timbale():
    """Timbales: a stick on a tight thin head over a ringing steel shell."""
    return _hand_drum(0.3, dict(contact=0.5, grit=0.05), dict(freq=270., decay=1., damping=0.3, position=0.5, uneven=0.02, glide=0.02), {}, dict(level=0.15))


def snap():
    """Snares, claps, woodblocks, sticks: short modes and noise."""
    return dict(
        nodes=[_n("head", "Membrane", 20, 20, freq=180., decay=0.25, damping=1.5), _n("wood", "Modal", 290, 20, decays=[0.12 * 0.95 ** k for k in range(24)]),
               _n("wires", "NoiseBands", 20, 420, level=0.6, decays=[0.2] * 10), _n("mix", "Mixer", 560, 20),
               _n("drive", "Drive", 830, 20, mix=0.3), _n("room", "Room", 830, 270, decay=0.8, size=0.7, mix=0.08), _n("out", "Out", 1100, 20, level=1)],
        edges=[_e("head", "mix.a"), _e("wood", "mix.b"), _e("wires", "mix.c"), _e("mix", "drive.in"), _e("drive", "room.in"), _e("room", "out.in")])


def braam():
    """Low brass-like blast: detuned saws through an opening filter and drive."""
    return dict(
        nodes=[_n("osc", "Osc", 20, 20, freq=55., detune=14.), _n("fm", "FMOp", 20, 300, freq=55.), _n("mix", "Mixer", 290, 20),
               _n("fenv", "Env", 290, 420, attack=0.25, hold=0.3, decay=3.), _n("filter", "Filter", 560, 20, cutoff=250., q=1.5),
               _n("aenv", "Env", 560, 280, attack=0.08, hold=0.8, decay=3.5), _n("vca", "VCA", 830, 20),
               _n("drive", "Drive", 830, 200, drive=5.), _n("room", "Room", 1100, 20, decay=4., size=2., mix=0.25), _n("out", "Out", 1370, 20, level=1.8)],
        edges=[_e("osc", "mix.a"), _e("fm", "mix.b"), _e("mix", "filter.in"), _e("fenv", "filter.cutoff", 3.), _e("filter", "vca.in"),
               _e("aenv", "vca.env"), _e("vca", "drive.in"), _e("drive", "room.in"), _e("room", "out.in")])


def everything():
    """Every method at once. Slowest to learn, least likely to be stuck for ideas."""
    return dict(
        nodes=[_n("mallet", "Strike", 20, 20), _n("head", "Membrane", 290, 20, hit=0.01), _n("sub", "Boom", 290, 400), _n("modes", "Modal", 560, 20),
               _n("clang", "Metal", 560, 420), _n("noise", "NoiseBands", 20, 400), _n("tone", "Additive", 830, 420, attack=0.002),
               _n("mix", "Mixer", 830, 20, gainD=0.1), _n("drive", "Drive", 1100, 20, mix=0.3), _n("room", "Room", 1100, 270), _n("out", "Out", 1370, 20, level=0.165)],
        edges=[_e("mallet", "head.in"), _e("head", "mix.a"), _e("sub", "mix.b"), _e("modes", "mix.c"), _e("clang", "mix.d"), _e("noise", "mix.e"),
               _e("tone", "mix.f"), _e("mix", "drive.in"), _e("drive", "room.in"), _e("room", "out.in")])


PRESETS = {f.__name__: f for f in (taiko, conga, timbale, boom, metal, cymbal, gong, combs, snap, braam, everything)}


def get(name):
    patch = PRESETS[name]()
    for n in patch["nodes"]:
        n["params"].update(copy.deepcopy(LEARNED.get(name, {}).get(n["id"], {})))
    return patch
