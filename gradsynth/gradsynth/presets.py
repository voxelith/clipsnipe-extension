"""Starting patches for cinematic percussion."""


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


def cymbal():
    """Gongs, cymbals and scrapes: FM metal with banded noise."""
    return dict(
        nodes=[_n("clang", "Metal", 20, 20, freq=320., decay=3.), _n("sizzle", "NoiseBands", 290, 20, level=0.4),
               _n("mix", "Mixer", 560, 20), _n("tone", "Filter", 830, 20, cutoff=300., mode=1.8), _n("fenv", "Env", 560, 420, decay=0.8),
               _n("room", "Room", 1100, 20, mix=0.1), _n("out", "Out", 1370, 20, level=3.3)],
        edges=[_e("clang", "mix.a"), _e("sizzle", "mix.b"), _e("mix", "tone.in"), _e("fenv", "tone.cutoff", 0.5),
               _e("tone", "room.in"), _e("room", "out.in")])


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


PRESETS = {f.__name__: f for f in (taiko, boom, metal, cymbal, snap, braam, everything)}


def get(name):
    return PRESETS[name]()
