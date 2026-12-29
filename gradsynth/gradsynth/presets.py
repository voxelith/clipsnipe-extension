"""Starting patches, one per synthesis method plus a hybrid of all four."""


def _n(id, type, x, y, lock=(), **params):
    return dict(id=id, type=type, x=x, y=y, params=params, lock=list(lock))


def _e(src, dst, amount=None):
    to, port = dst.split(".")
    e = {"from": src, "to": to, "port": port}
    if amount is not None:
        e["amount"] = amount
    return e


def additive():
    return dict(nodes=[_n("pitch", "Pitch", 40, 120), _n("add", "Additive", 330, 100), _n("out", "Out", 640, 120)],
                edges=[_e("pitch", "add.pitch"), _e("add", "out.in")])


def fm():
    """Two modulator -> carrier pairs with independent index envelopes."""
    return dict(
        nodes=[_n("pitch", "Pitch", 30, 260),
               _n("ienv1", "Env", 30, 20, sustain=0.2), _n("mod1", "FMOp", 290, 20, ratio=1.),
               _n("ienv2", "Env", 30, 480, decay=0.15, sustain=0.1), _n("mod2", "FMOp", 290, 480, ratio=3.),
               _n("car1", "FMOp", 550, 20, ratio=1., index=0.5), _n("car2", "FMOp", 550, 480, ratio=1., index=0.5),
               _n("aenv1", "Env", 550, 250), _n("aenv2", "Env", 550, 710),
               _n("vca1", "VCA", 810, 90), _n("vca2", "VCA", 810, 480),
               _n("mix", "Mixer", 1050, 200), _n("out", "Out", 1300, 220)],
        edges=[_e("pitch", f"{k}.pitch") for k in ("mod1", "mod2", "car1", "car2")]
        + [_e("mod1", "car1.pm"), _e("mod2", "car2.pm"), _e("ienv1", "car1.index", 0.2), _e("ienv2", "car2.index", 0.2),
           _e("car1", "vca1.in"), _e("aenv1", "vca1.env"), _e("car2", "vca2.in"), _e("aenv2", "vca2.env"),
           _e("vca1", "mix.a"), _e("vca2", "mix.b"), _e("mix", "out.in")])


def subtractive():
    """Two oscillators and noise into an enveloped resonant filter."""
    return dict(
        nodes=[_n("pitch", "Pitch", 30, 40), _n("osc1", "Osc", 290, 20), _n("osc2", "Osc", 290, 230, ratio=1.005),
               _n("noise", "Noise", 290, 440, level=0.05), _n("mix", "Mixer", 540, 80, gain_c=0.2),
               _n("fenv", "Env", 540, 330, sustain=0.2), _n("filter", "Filter", 800, 80),
               _n("aenv", "Env", 800, 330), _n("vca", "VCA", 1050, 100), _n("out", "Out", 1290, 120)],
        edges=[_e("pitch", "osc1.pitch"), _e("pitch", "osc2.pitch"), _e("osc1", "mix.a"), _e("osc2", "mix.b"),
               _e("noise", "mix.c"), _e("mix", "filter.in"), _e("fenv", "filter.cutoff", 1.5),
               _e("filter", "vca.in"), _e("aenv", "vca.env"), _e("vca", "out.in")])


def string():
    """A knock plus a noise burst, filtered, exciting a waveguide string."""
    return dict(
        nodes=[_n("pitch", "Pitch", 540, 20), _n("noise", "Noise", 30, 60),
               _n("burst", "Env", 30, 200, attack=0.001, decay=0.008, sustain=0., hold=0.1, release=0.02),
               _n("vca", "VCA", 290, 80, gain=0.2), _n("strike", "Strike", 290, 250),
               _n("tone", "Filter", 540, 250, cutoff=5000., q=0.7),
               _n("string", "String", 800, 80), _n("out", "Out", 1060, 100)],
        edges=[_e("noise", "vca.in"), _e("burst", "vca.env"), _e("vca", "tone.in"), _e("strike", "tone.in"),
               _e("tone", "string.in"), _e("pitch", "string.pitch"), _e("string", "out.in")])


def modal():
    return dict(nodes=[_n("pitch", "Pitch", 40, 120, vib_depth=0.0005), _n("modal", "Modal", 330, 100),
                       _n("out", "Out", 640, 120)],
                edges=[_e("pitch", "modal.pitch"), _e("modal", "out.in")])


def hybrid():
    """All four methods at once; the mixer gains decide who contributes."""
    return dict(
        nodes=[_n("pitch", "Pitch", 30, 260), _n("add", "Additive", 560, 20),
               _n("mod", "FMOp", 290, 220, ratio=2.), _n("car", "FMOp", 560, 220),
               _n("fenv", "Env", 30, 480), _n("ienv", "Env", 290, 480),
               _n("osc", "Osc", 560, 460), _n("filter", "Filter", 820, 460), _n("aenv", "Env", 1070, 480),
               _n("noise", "Noise", 290, 720), _n("burst", "Env", 30, 720, attack=0.001, decay=0.01, sustain=0.),
               _n("exc", "VCA", 560, 700, gain=0.2), _n("strike", "Strike", 560, 860), _n("string", "String", 820, 700),
               _n("vfm", "VCA", 820, 220), _n("vsub", "VCA", 1070, 300),
               _n("mix", "Mixer", 1320, 200), _n("out", "Out", 1560, 220)],
        edges=[_e("pitch", f"{k}.pitch") for k in ("add", "mod", "car", "osc", "string")]
        + [_e("mod", "car.pm"), _e("ienv", "car.index", 0.2), _e("osc", "filter.in"), _e("fenv", "filter.cutoff", 1.),
           _e("noise", "exc.in"), _e("burst", "exc.env"), _e("exc", "string.in"), _e("strike", "string.in"),
           _e("car", "vfm.in"), _e("aenv", "vfm.env"), _e("filter", "vsub.in"), _e("aenv", "vsub.env"),
           _e("add", "mix.a"), _e("vfm", "mix.b"), _e("vsub", "mix.c"), _e("string", "mix.d"), _e("mix", "out.in")])


PRESETS = {f.__name__: f for f in (additive, fm, subtractive, string, modal, hybrid)}


def get(name):
    return {"span": 2.0, **PRESETS[name]()}
