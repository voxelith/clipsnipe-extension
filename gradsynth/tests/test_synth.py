"""Run `python -m gradsynth setup` first. The first run also compiles every patch."""
import ctypes
import http.client
import json
import shutil
import subprocess
import threading
from http.server import ThreadingHTTPServer

import numpy as np
import pytest
import torch

from gradsynth import dataset, presets
from gradsynth.audio import bands, detect_pitch, partials, read_wav, write_wav
from gradsynth.cmajor import NATIVE, CmajorError, cxx, generate
from gradsynth.fit import Target, fit
from gradsynth.graph import CUSTOM_TEMPLATE, Graph, PatchError, builtin, custom, export_patch, render_patch
from gradsynth.loss import SpectralLoss
from gradsynth.presets import _e, _n
from gradsynth.server import App, make_handler

SR = 44100


def patch(*nodes, edges):
    return dict(nodes=[*nodes, _n("out", "Out", 0, 0, level=1.)], edges=list(edges))


def solo(type, **params):
    """One module into Out, struck if it wants striking, fed noise if it wants a signal."""
    m = builtin()[type]
    nodes, edges = [_n("x", type, 0, 0, **params)], [_e("x", "out.in")]
    if m.inputs:
        nodes.append(_n("src", "Strike" if type in ("String", "Membrane", "Modal") else "NoiseBands", 0, 0))
        edges += [_e("src", f"x.{i}") for i in m.inputs]
    return patch(*nodes, edges=edges)


def ring_peaks(x, count=8):
    return np.sort(partials(x, SR, count)[:, 0])


@pytest.mark.parametrize("name", presets.PRESETS)
def test_presets_render_at_a_sane_level(name):
    x = render_patch(presets.get(name), 3)
    assert x.isfinite().all() and 0.5 < x.abs().max() < 1.2


def check_gradients(p, seconds=0.12):
    """Exact gradients against central differences in a 64-bit build."""
    g = Graph(p)
    v = g.values()
    frames = int(seconds * SR)
    adjoint = np.random.default_rng(0).standard_normal((1, frames)).astype(np.float32)
    grads = g.library.pullback(v, adjoint, SR, np.arange(g.size))[0]
    assert np.isfinite(grads).all()
    reference = g._build(precise=True)
    checked = 0
    for key, q in g.spec.items():
        if q.kind != "float":
            continue
        for j in {0, (q.size or 1) - 1}:
            k = g.offset[key] + j
            h = max(abs(v[0, k]), 0.05 * (q.hi - q.lo) if not q.log else 0) * (1e-5 if q.phase else 1e-3)
            both = np.repeat(v, 2, 0)
            both[:, k] += [h, -h]
            y = reference.render(both, frames, SR).astype(float)
            step = float(both[0, k]) - float(both[1, k])
            fd = ((y[0] - y[1]) @ adjoint[0].astype(float)) / step
            # The output is 32-bit, which limits how well a difference can be measured.
            noise = 6e-8 * np.abs(y).max() * np.sqrt(frames) / step
            # A random projection can cancel to near zero, so judge the error against
            # the size of the derivative signal itself.
            scale = np.sqrt((((y[0] - y[1]) / step) ** 2).sum())
            assert abs(fd - grads[k]) <= 0.03 * scale + 8 * noise, (key, j, fd, grads[k], scale)
            checked += abs(fd) > 20 * noise
    assert checked


@pytest.mark.parametrize("type", [k for k in builtin() if k not in ("Out", "Room")])
def test_module_gradients_are_exact(type):
    check_gradients(solo(type))


def test_table_parameters_arrive_whole():
    freqs = [200. * 1.31 ** k for k in range(8)] + [9000.] * 16
    x = render_patch(solo("Modal", freqs=freqs, amps=[1.] * 8 + [0.001] * 16, decays=[4.] * 24, hit=1.), 2)
    assert np.allclose(ring_peaks(x), freqs[:8], rtol=0.004)
    g = Graph(solo("Modal", freqs=freqs))
    d = g.library.pullback(g.values(), np.ones((1, 4000), np.float32), SR, np.arange(g.offset["x.amps"], g.offset["x.amps"] + 8))[0]
    assert (np.abs(d) > 0).all() and len(np.unique(d)) == 8


def test_membrane_has_the_modes_of_a_drum_head():
    x = render_patch(solo("Membrane", freq=100., decay=6., damping=0.1, spread=1., hit=1., glide=0.), 2)
    f = ring_peaks(x, 10)
    for ratio in (1., 1.594, 2.136):  # zeros of Bessel functions, relative to the first
        assert np.abs(f / 100 - ratio).min() < 0.02, f


def test_pitch_and_velocity():
    p = solo("Boom", freq=110., sweep=0., decay=3.)
    for semi in (0, 12):
        assert detect_pitch(render_patch(p, 1, semitones=semi), SR, 40.)[0] == pytest.approx(110 * 2 ** (semi / 12), rel=0.01)
    assert render_patch(p, 0.5, velocity=0.3).abs().max() < 0.6 * render_patch(p, 0.5).abs().max()
    assert render_patch(p, 0.2, velocity=0).abs().max() < 1e-4


def test_noise_is_repeatable_per_seed():
    p = solo("NoiseBands")
    a, b, c = (render_patch(p, 0.2, seed=s) for s in (1, 1, 2))
    assert torch.equal(a, b) and not torch.allclose(a, c, atol=1e-3)


# ---- custom modules

def test_custom_template_and_ports():
    m = custom(CUSTOM_TEMPLATE)
    assert m.inputs == ("in",) and m.params["depth"].mod and m.params["freq"].phase and not m.params["decay"].mod
    n = _n("c", "Custom", 0, 0)
    n["code"] = CUSTOM_TEMPLATE
    check_gradients(patch(n, edges=[_e("c", "out.in")]))


def test_custom_tables_outputs_and_modulation():
    code = """processor Two {
        input event float trigger;
        input value float[4] lev [[ min: 0, max: 1, init: 0.5 ]];
        input stream float m [[ min: 0, max: 1, init: 0 ]];
        output stream float a; output stream float b;
        void main() { loop { a <- lev[0] + 10.0f * lev[3]; b <- m; advance(); } } }"""
    src = _n("s", "Custom", 0, 0, lev=[0.1, 0., 0., 0.2], m=0.25)
    dst = _n("d", "Custom", 0, 0, m=0.)
    src["code"] = dst["code"] = code
    edges = [{"from": "s", "output": "b", "to": "d", "port": "m", "amount": 0.5}, {"from": "d", "output": "b", "to": "out", "port": "in"},
             {"from": "s", "output": "a", "to": "out", "port": "in"}]
    x = render_patch(patch(src, dst, edges=edges), 0.1)
    assert x[100:].numpy() == pytest.approx(2.1 + 0.125, abs=1e-3)


@pytest.mark.parametrize("code, message", [
    ("processor X { output stream float out; void main() { loop { out <- nope; advance(); } } }", "Cannot find symbol 'nope'"),
    ("processor X { input value float a [[ min: 1, max: 0 ]]; output stream float out; void main() { loop { out <- a; advance(); } } }", "min < max"),
    ("processor X { output stream float<2> out; void main() { loop advance(); } }", "mono"),
    ("not cmajor at all", "error"),
])
def test_custom_mistakes_are_explained(code, message):
    with pytest.raises((CmajorError, PatchError), match=message):
        custom(code)


def test_bad_patches_are_rejected():
    loop = patch(_n("a", "Drive", 0, 0), _n("b", "Drive", 0, 0), edges=[_e("a", "b.in"), _e("b", "a.in"), _e("b", "out.in")])
    for p, m in [(loop, "feedback"), (patch(edges=[_e("ghost", "out.in")]), "missing node"), (dict(nodes=[], edges=[]), "Out"),
                 (patch(_n("a", "Boom", 0, 0), edges=[_e("a", "out.nope")]), "no input"), (patch(_n("a", "Zap", 0, 0), edges=[]), "unknown")]:
        with pytest.raises(PatchError, match=m):
            Graph(p)
    with pytest.raises(PatchError, match="finite"):
        render_patch(solo("Boom", freq=float("nan")), 0.1)


# ---- export

HARNESS = """
#include <array>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
%s
template <typename T> auto raw (T& x, int) -> decltype (x.value) { return x.value; }  // smoothed
template <typename T> T raw (T& x, long) { return x; }                                // stepped
extern "C" void play (int note, int velocity, int frames, float* out) {
    auto s = new Synth(); s->initialise (1, 44100.0);
    %s
    s->advance (1);
    Synth::std_midi_Message m; m.message = (0x90 << 16) | (note << 8) | velocity; s->addEvent_midiIn (m);
    for (int i = 0; i < frames; i += 512) { s->advance (512); std::memcpy (out + i, s->cmajIO.out.elements, 2048); }
    delete s; }
"""


@pytest.mark.parametrize("name", ["taiko", "cymbal", "cymbal without bloom", "custom"])
def test_exported_instrument_sounds_like_training(name, tmp_path):
    if name == "custom":
        n = _n("it's \"x\"", "Custom", 0, 0, depth=0.3)
        n["code"] = CUSTOM_TEMPLATE
        p = patch(n, edges=[_e(n["id"], "out.in")])
    else:
        p = presets.get(name.split()[0])
        if "without" in name:
            p["nodes"][0]["params"]["bloom"] = 0.01
    f = export_patch(p, tmp_path, "9 Big hits!", root=48)
    manifest = json.loads(f.read_text())
    cpp, info = generate((tmp_path / manifest["source"]).read_text())
    # Hosts apply `init` themselves, so do as they do.
    c = {True: "true", False: "false"}
    sets = "".join(f"{{ decltype (raw (s->cmajState._v_{e['endpointID']}, 0)) v = {c.get(i, i) if isinstance(i, bool) else i}; s->_setValue_{e['endpointID']} (s->cmajState, v, 0); }}"
                   for e in info["inputs"] if e.get("purpose") == "parameter" for i in [e["annotation"]["init"]])
    (tmp_path / "h.cpp").write_text(HARNESS % (cpp[cpp.index("struct Synth"):], sets))
    r = subprocess.run([*cxx(), "-std=c++17", "-O1", "-w", "-shared", "-fPIC", f"-I{NATIVE}", str(tmp_path / "h.cpp"), "-o", str(tmp_path / "h.so")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[:2000]
    y = np.zeros(512 * 40, np.float32)
    ctypes.CDLL(str(tmp_path / "h.so")).play(50, 100, len(y), y.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
    x = render_patch(p, 512 * 40 / SR + 1e-6, semitones=2, velocity=100 / 127).numpy()[:len(y)]
    assert np.abs(x).max() > 0.01
    if name == "cymbal":
        # A bloom is chaotic: a rounding error grows until two builds differ like two strikes
        # of one cymbal. So compare the level of each octave instead of each sample.
        def octaves(z):
            power = np.abs(np.fft.rfft(z * np.hanning(len(z)))) ** 2
            return 10 * np.log10([b.sum() for b in np.split(power, [150, 300, 600, 1200, 2400, 4800])])
        assert np.abs(octaves(x) - octaves(y)).max() < 4
    else:
        # Fast-math differs between the builds, and phases drift apart slowly.
        assert np.sqrt(np.mean((x - y) ** 2)) < 0.05 * np.sqrt(np.mean(x ** 2))


# ---- learning

def treble(x, t):
    """Level of 1.5 to 10 kHz in dB relative to everything, t seconds in."""
    y = x.numpy()[int(t * SR):][:4096]
    power, f = np.abs(np.fft.rfft(y * np.hanning(4096))) ** 2, np.fft.rfftfreq(4096, 1 / SR)
    return 10 * np.log10(power[(f > 1500) & (f < 10000)].sum() / power.sum())


def struck_loop(velocity=1., **params):
    return render_patch(patch(_n("x", "Waveguide", 0, 0, **{**dict(velHard=0.), **params}), edges=[_e("x", "out.in")]),
                        2, SR, velocity=velocity)


def test_bloom_speed_depends_on_amount_mallet_and_strength():
    soft = dict(hardness=150., bloom=60.)
    x = struck_loop(**soft)
    assert treble(x, 0.5) > treble(x, 0.01) + 15
    assert treble(struck_loop(hardness=150., bloom=200.), 0.01) > treble(x, 0.01) + 15  # more bends faster
    assert treble(struck_loop(hardness=5000., bloom=60.), 0.01) > treble(x, 0.01) + 15  # a stick is bright at once
    assert treble(struck_loop(0.2, **soft), 1) < treble(x, 1) - 10  # a tap never gets there


def test_waveguide_has_no_tones():
    """Its tail should be a wash: no spectral line far above its surroundings."""
    x = struck_loop(hardness=300., bloom=60.).numpy()[SR // 2:][:65536]
    level = 20 * np.log10(np.abs(np.fft.rfft(x * np.hanning(len(x)))) + 1e-9)
    f = np.fft.rfftfreq(len(x), 1 / SR)
    for lo, hi in ((300, 1000), (1000, 3000), (3000, 9000)):
        band = level[(f > lo) & (f < hi)]
        blocks = band[:len(band) // 200 * 200].reshape(-1, 200)
        assert np.percentile(blocks - np.median(blocks, 1, keepdims=True), 99) < 24


@pytest.mark.parametrize("extreme", [
    dict(bloom=1000., hit=4., hardness=80.), dict(bloom=1000., hit=4., hardness=16000., size=15., dispersion=0.75, drift=4., rate=10.),
    dict(decay=40., decayHigh=20., delayDrift=4., rate=10., size=15., bloom=300.)])
def test_waveguide_stays_finite_and_bounded(extreme):
    x = render_patch(patch(_n("x", "Waveguide", 0, 0, **extreme), edges=[_e("x", "out.in")]), 6, SR)
    assert torch.isfinite(x).all()
    assert x[-SR:].abs().max() <= x.abs().max() < 200


def test_evolution_finds_a_comb():
    """Sliding a comb past another one has a local minimum at every tooth."""
    def combed(freq):
        p = solo("Comb", spread=1.5, nesting=0., ratio=1.6, ring=0.5, mix=0.9, freq=freq)
        for n in p["nodes"]:
            n["lock"] = [k for k in builtin()[n["type"]].params if (n["type"], k) != ("Comb", "freq")]
        return p

    r = list(fit(combed(150.), render_patch(combed(420.), 0.5), steps=30, population=8, max_seconds=0.5, device="cpu"))[-1]
    assert r.patch["nodes"][0]["params"]["freq"] == pytest.approx(420, rel=0.02)


@pytest.mark.parametrize("extreme", [
    dict(cascade=3000., climb=2.5, spill=1., hit=2.), dict(decay=60., decayHigh=30., glide=0.1, hardness=20000.), dict(low=30., bend=3., decayTilt=3.)])
def test_plate_stays_finite_and_bounded(extreme):
    p = solo("Plate")
    known = {k: min(max(v, q.lo), q.hi) for k, v in extreme.items() for q in [builtin()["Plate"].params[k]]}
    next(n for n in p["nodes"] if n["type"] == "Plate")["params"] = known
    x = render_patch(p, 4, SR)
    assert torch.isfinite(x).all()
    assert x[-SR // 2:].abs().max() <= x.abs().max() < 50


PLAY = """
const fs = require("fs"), [wasm, values, out] = process.argv.slice(1), im = {}
const m = new WebAssembly.Module(fs.readFileSync(wasm))
for (const i of WebAssembly.Module.imports(m)) (im[i.module] ??= {})[i.name] = () => 0
const x = new WebAssembly.Instance(m, im).exports, v = JSON.parse(values), y = []
const run = n => { for (let i = 0; i < n; i++) y.push(...new Float32Array(x.memory.buffer, x.process(), 128)) }
x._initialize(); x.start(22050)
new Float32Array(x.memory.buffer, x.parameters(), v.length).set(v)
x.hit(0.8, 1, 0); run(100)
fs.writeFileSync(out, Buffer.from(new Float32Array(y).buffer))
const count = []
for (let i = 0; i < 20; i++) x.hit(1, 1 + i / 20, 0)
run(1); count.push(x.ringing()); x.silence(); run(2); count.push(x.ringing(), Math.max(...y.slice(-128).map(Math.abs)))
x.hit(1, 1, 1); x.hit(1, 1, 1); run(1); count.push(x.ringing())
console.log(JSON.stringify(count))
"""


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node to run WebAssembly")
@pytest.mark.parametrize("name", ["gong", "conga"])
def test_live_engine_sounds_like_training(name, tmp_path):
    g = Graph(presets.get(name))
    (tmp_path / "x.wasm").write_bytes(g.live())
    r = subprocess.run(["node", "-e", PLAY, tmp_path / "x.wasm", json.dumps(g.values()[0].tolist()), tmp_path / "x.raw"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    y = np.fromfile(tmp_path / "x.raw", np.float32)
    x = render_patch(presets.get(name), len(y) / 22050, 22050, velocity=0.8).numpy()[:len(y)]
    assert np.abs(x).max() > 0.01
    assert np.sqrt(((x - y[:len(x)]) ** 2).mean() / (x ** 2).mean()) < (0.05 if name == "gong" else 0.01)  # a bloom magnifies rounding
    assert json.loads(r.stdout) == [8, 0, 0, 1]  # eight voices at most; silence; restriking adds no voice


def test_loss_prefers_the_target():
    t = render_patch(presets.boom(), 1)
    f = SpectralLoss(t, SR)
    near = render_patch({**presets.boom()}, 1, semitones=0.5)
    far = render_patch(presets.snap(), 1)
    same, a, b = f(torch.stack([t, near, far]), 0.5).tolist()
    assert same < 0.01 < a < b


def test_analysis():
    t = torch.arange(SR * 2) / SR
    x = sum(a * torch.sin(2 * np.pi * f * t) * 10 ** (-3 * t / d) for f, a, d in [(220., 1., 1.), (571., 0.5, 0.5)])
    p = partials(x, SR, 4)
    assert p[0] == pytest.approx([220, 1, 1], rel=0.12) and p[1] == pytest.approx([571, 0.5, 0.5], rel=0.25)
    level, t60 = bands(x, SR)
    assert level.max() == 1 and np.isfinite(t60).all()
    silence = torch.zeros(3000)
    assert len(partials(silence, SR, 4)) == 0 and np.isfinite(bands(silence, SR)[0]).all()


def test_close_partials_are_told_apart():
    """Gongs have loud and quiet partials side by side; a short window would blur their levels."""
    t = torch.arange(3 * SR) / SR
    want = [(140., 0.1, 9.), (152., 1., 4.), (300., 0.5, 6.), (316., 0.05, 12.)]
    x = sum(a * torch.sin(2 * np.pi * f * t) * torch.exp(-6.9078 * t / d) for f, a, d in want)
    found = sorted(partials(x, SR, 4).tolist())
    for (f, a, d), (f2, a2, d2) in zip(want, found):
        assert abs(f2 / f - 1) < 0.005 and abs(a2 / a - 1) < 0.2 and abs(d2 / d - 1) < 0.2


def test_fit_recovers_a_drum():
    true = solo("Boom", freq=61., sweep=1.4, sweepTime=0.05, decay=0.6)
    r = list(fit(solo("Boom"), render_patch(true, 0.8), steps=120, population=8, max_seconds=0.8, device="cpu"))[-1]
    got = next(n for n in r.patch["nodes"] if n["id"] == "x")["params"]
    assert r.done and r.loss < 0.35 * r.start_loss
    assert got["freq"] == pytest.approx(61, rel=0.05) and got["decay"] == pytest.approx(0.6, rel=0.25)


def test_velocity_layers_are_learned_together():
    true = solo("Boom", freq=80., velSweep=1., sweep=2., decay=0.4)
    targets = [Target(render_patch(true, 0.5, velocity=v), v) for v in (1., 0.4)]
    first, *_, last = fit(solo("Boom", velSweep=0.1), targets, steps=120, population=4, max_seconds=0.5, device="cpu")
    assert len(last.audio) == 2 and last.loss < 0.6 * first.loss
    assert next(n for n in last.patch["nodes"] if n["type"] == "Boom")["params"]["velSweep"] > 0.7  # truly 1, from 0.1
    a, b = (x.abs().max() for x in last.audio)
    assert b < 0.8 * a


def test_locks_hold_and_input_is_untouched():
    p = solo("Boom", freq=50.)
    p["nodes"][0]["lock"] = ["freq"]
    before = json.dumps(p)
    r = list(fit(p, render_patch(solo("Boom", freq=90.), 0.3), steps=6, population=3, max_seconds=0.3, device="cpu"))[-1]
    assert json.dumps(p) == before and r.patch["nodes"][0]["params"]["freq"] == 50.
    assert r.patch["nodes"][0]["params"]["decay"] != before
    for n in p["nodes"]:
        n["lock"] = list(builtin()[n["type"]].params)
    with pytest.raises(ValueError, match="locked"):
        next(fit(p, torch.randn(4000), device="cpu"))


@pytest.mark.parametrize("x", [torch.zeros(5000), torch.randn(60), torch.ones(3000)])
def test_awkward_targets_do_not_break_learning(x):
    try:
        r = list(fit(solo("NoiseBands"), x, steps=4, population=3, device="cpu"))[-1]
        assert np.isfinite(r.loss)
    except ValueError as e:
        assert str(e)


# ---- datasets and server

class FakePlugin:
    """A 'plugin' made of one of our own modules."""
    path, info = "fake.vst3", {"name": "Fake"}

    def __init__(self):
        self.v = {"tune": 0.5, "bypass": 0.}

    def parameters(self):
        return [dict(name=k, value=v, dull=k == "bypass", discrete=False) for k, v in self.v.items()]

    def set(self, values):
        self.v.update(values)

    def state(self):
        return ""

    def render(self, sr, seconds, note, velocity):
        return render_patch(solo("Boom", freq=40. + 60 * self.v["tune"], decay=0.2), seconds, sr, note - 60, velocity)


def test_dataset_round_trip(tmp_path):
    pytest.importorskip("pedalboard")
    plug, d = FakePlugin(), tmp_path / "ds"
    *_, (done, total, _) = dataset.generate(plug, d, notes=[60, 65], velocities=[1., 0.5], variations=3, seconds=0.3)
    assert done == total == 12 and plug.v == {"tune": 0.5, "bypass": 0.}
    meta = dataset.load(d)
    assert meta["varied"] == ["tune"] and len({i["params"]["tune"] for i in meta["items"]}) == 3
    t = dataset.targets(d, "0001", SR)
    assert [(q.velocity, q.semitones) for q in t] == [(1., 0), (0.5, 0), (1., 5), (0.5, 5)]
    with pytest.raises(ValueError, match="already"):
        next(dataset.generate(plug, d))
    seen = {g for g, *_ in dataset.learn(d, solo("Boom"), steps=3, population=2, max_seconds=0.2, device="cpu")}
    assert seen == {"0000", "0001", "0002"} and "tune" in json.loads((d / "patches/0001.json").read_text())["learned"]["plugin_params"]
    assert not list(dataset.learn(d, solo("Boom"), steps=3, device="cpu"))  # resumes


def test_plain_folder_reads_velocity_from_names(tmp_path):
    for n in ("boom_v127", "boom_v64", "clap"):
        write_wav(str(tmp_path / f"{n}.wav"), torch.randn(500) * 0.1, SR)
    items = dataset.load(tmp_path)["items"]
    assert [(i["group"], round(i["velocity"] * 127)) for i in items] == [("boom", 127), ("boom", 64), ("clap", 127)]


def test_wav_round_trip(tmp_path):
    x = torch.sin(torch.arange(1000) * 0.1) * 0.5
    write_wav(str(tmp_path / "a.wav"), x, SR)
    assert torch.allclose(read_wav(str(tmp_path / "a.wav"), SR), x, atol=1e-3)


@pytest.fixture
def server():
    s = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(App("cpu", SR)))
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield s.server_port
    s.shutdown()


def ask(port, method, path, body=None, **headers):
    c = http.client.HTTPConnection("127.0.0.1", port)
    c.request(method, path, body, headers)
    r = c.getresponse()
    return r.status, r.read()


def test_server(server, tmp_path):
    assert ask(server, "GET", "/")[0] == 200 and json.loads(ask(server, "GET", "/api/info")[1])["nodes"]["Boom"]
    status, wav = ask(server, "POST", "/api/render", json.dumps({"patch": presets.boom(), "seconds": 0.2}))
    assert status == 200 and wav[:4] == b"RIFF"
    status, r = ask(server, "POST", "/api/live", json.dumps({"patch": presets.boom()}))
    layout, wasm = r.split(b"\n", 1)
    assert status == 200 and wasm[:4] == b"\0asm" and ["out.level", None] in json.loads(layout)
    status, r = ask(server, "POST", "/api/describe", json.dumps({"code": "processor X {"}))
    assert status == 400 and json.loads(r)["error"]
    assert ask(server, "POST", "/api/render", "[1]")[0] == 400
    assert ask(server, "GET", "/api/nope")[0] == 404 and ask(server, "GET", "/api/__init__")[0] == 404
    # Anything that is not our own page is refused.
    assert ask(server, "POST", "/api/describe", "{}", Origin="http://evil.example")[0] == 403
    assert ask(server, "GET", "/api/info", Host="evil.example")[0] == 403
    # Datasets only hand out their own files.
    write_wav(str(tmp_path / "a.wav"), torch.randn(500) * 0.1, SR)
    q = lambda f: ask(server, "POST", "/api/dataset/audio", json.dumps({"folder": str(tmp_path), "file": f}))[0]
    assert q("a.wav") == 200 and q("../a.wav") == 400
