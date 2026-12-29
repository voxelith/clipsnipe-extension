import math

import numpy as np
import pytest
import torch

from gradsynth import presets
from gradsynth.audio import detect_pitch, read_wav, write_wav
from gradsynth.fit import fit
from gradsynth.graph import Graph, PatchError, render_patch
from gradsynth.loss import SpectralLoss
from gradsynth.nodes import NODES, Ctx, P, svf_response

SR = 22050


def run(name, inputs, n=SR, sr=SR, **params):
    t = NODES[name]
    p = {k: torch.tensor(params.get(k, s.default), dtype=torch.float32)[None] for k, s in t.params.items()}
    p = {k: v if v.dim() > 1 else v[:, None] for k, v in p.items()}
    return t.fn(Ctx(sr, n, 1, torch.device("cpu"), n / sr), p, inputs)


def peak_hz(x, lo, hi, sr=SR):
    n = 1 << 18
    m = torch.fft.rfft(x * torch.hann_window(len(x)), n).abs()
    a, b = int(lo * n / sr), int(hi * n / sr)
    return (a + int(m[a:b].argmax())) * sr / n


def impulse(n=SR):
    x = torch.zeros(1, n)
    x[0, 0] = 1
    return x


@pytest.mark.parametrize("name", presets.PRESETS)
def test_every_parameter_gets_a_finite_gradient(name):
    g = Graph(presets.get(name))
    torch.manual_seed(0)
    u = {k: (v.expand(3, *v.shape[1:]) + 0.3 * torch.randn(3, *v.shape[1:])).requires_grad_() for k, v in g.initial().items()}
    n = SR // 2
    x = g.render(u, n, SR)
    assert x.shape == (3, n) and x.isfinite().all() and x.abs().max() > 1e-3
    loss = SpectralLoss(torch.sin(torch.arange(n) * 0.1))(x, 1.)
    grads = torch.autograd.grad(loss.sum(), list(u.values()), allow_unused=True)
    dead = {f"{i}.index" for i in g.of_type("FMOp") if "pm" not in g.incoming[i]}
    dead |= {f"{i}.gain_{k}" for i in g.of_type("Mixer") for k in "abcd" if k not in g.incoming[i]}
    for k, gr in zip(u, grads):
        if k in dead:
            continue
        assert gr is not None and gr.isfinite().all(), k
        # hold/release only matter if note-off falls inside the clip
        if k.split(".")[1] not in ("hold", "release"):
            assert gr.abs().sum() > 0, k


@pytest.mark.parametrize("f0", [82.4, 440., 1500.])
@pytest.mark.parametrize("damping", [0.05, 0.7])
def test_string_is_in_tune(f0, damping):
    y = run("String", {"pitch": torch.tensor([[f0]]), "in": impulse()}, damping=damping, stiffness=1e-6, t60=4.)[0]
    # A very dull, high string hits the loop-gain limit; its broad resonance leans a few cents flat.
    assert abs(1200 * math.log2(peak_hz(y, f0 * .8, f0 * 1.2) / f0)) < 8


def test_string_stiffness_and_t60():
    f0, B, t60 = 220., 1e-3, 1.
    y = run("String", {"pitch": torch.tensor([[f0]]), "in": impulse()}, damping=0.05, stiffness=B, t60=t60)[0]
    for k in (2, 5, 8):
        want = k * f0 * math.sqrt(1 + B * k * k)
        assert abs(peak_hz(y, want - 60, want + 60) - want) < 3
    # Isolate the fundamental and measure its decay.
    t = torch.arange(SR) / SR
    z = y * torch.exp(-2j * math.pi * f0 * t)
    w = SR // 10
    a, b = z[w:2 * w].mean().abs(), z[6 * w:7 * w].mean().abs()
    assert 20 * math.log10(b / a) == pytest.approx(-60 * 0.5 / t60, abs=2)


def test_string_matches_sample_by_sample_loop():
    """The frequency-domain waveguide equals a literal delay loop."""
    n, D, b = 8000, 100, 0.3
    w0 = 2 * math.pi / D
    # Pick f0 so the loop's explicit delay comes out as an integer.
    f0 = None
    for _ in range(50):
        delay = math.atan2(b * math.sin(w0), 1 - b * math.cos(w0)) / w0
        w0 = 2 * math.pi / (D + delay)
    f0 = w0 * SR / (2 * math.pi)
    t60 = 0.5
    y = run("String", {"pitch": torch.tensor([[f0]]), "in": impulse(n)}, n=n, damping=b, stiffness=0., t60=t60,
            pick=0.5, level=1.)[0].numpy()
    gain = 10 ** (-3 / (t60 * f0)) / ((1 - b) / math.sqrt(1 - 2 * b * math.cos(w0) + b * b))
    ref, lp = np.zeros(n), 0.
    for i in range(n):
        lp = (1 - b) * (ref[i - D] if i >= D else 0.) + b * lp
        ref[i] = (i == 0) - (i == D // 2) + gain * lp
    assert np.abs(y - ref).max() < 0.01


@pytest.mark.parametrize("mode", [0., 1., 2.])
def test_filter_matches_its_response(mode):
    n = 8192
    x = torch.zeros(1, n)
    x[0, n // 2] = 1
    y = run("Filter", {"in": x}, n=n, cutoff=1000., q=4., mode=mode)[0]
    H = svf_response(torch.arange(n // 2 + 1) * SR / n, torch.tensor([1000.]), torch.tensor([4.]), torch.tensor([mode]), SR)
    err = (torch.fft.rfft(y).abs() - H.abs()).abs()
    assert err.max() < 0.02 * H.abs().max()


def test_filter_passes_audio_unchanged_when_open():
    x = torch.randn(1, 5000) * 0.1
    y = run("Filter", {"in": x}, n=5000, cutoff=16000., q=0.7, mode=0., sr=96000)
    # Compare far below cutoff, where the filter's own phase shift is negligible.
    low = torch.fft.rfft(y - x)[0, :20].abs().max() / torch.fft.rfft(x)[0, :20].abs().max()
    assert low < 0.05


def test_osc_aliasing_is_low():
    f = 1234.
    y = run("Osc", {"pitch": torch.tensor([[f]])}, shape=0.)[0]
    m = torch.fft.rfft(y * torch.hann_window(SR)).abs()
    k = torch.arange(len(m))
    near = ((k + f / 2) % f - f / 2).abs() < 6
    # Audible aliases (below the fundamental) at least 40 dB under it.
    assert m[20:int(f) - 10].max() < 0.01 * m[int(f)]
    assert m[near].pow(2).sum() > 0.99 * m.pow(2).sum()


def test_fm_sidebands_are_bessel():
    sr = SR
    pitch = torch.tensor([[1000.]])
    mod = run("FMOp", {"pitch": pitch, "pm": None}, ratio=0.25, feedback=0.)
    y = run("FMOp", {"pitch": pitch, "pm": mod}, index=2., feedback=0.)[0]
    m = torch.fft.rfft(y).abs() / (sr / 2)
    for hz, j in [(1000, 0.2239), (1250, 0.5767), (1500, 0.3528)]:  # J0..J2(2)
        assert float(m[hz]) == pytest.approx(j, abs=0.01)


def test_params_round_trip():
    for t in NODES.values():
        for p in t.params.values():
            for v in np.linspace(0.1, 0.9, 5):
                v = p.lo * (p.hi / p.lo) ** v if p.log else p.lo + v * (p.hi - p.lo)
                assert float(p.to_value(p.from_value(v))) == pytest.approx(v, rel=1e-3, abs=1e-3)


@pytest.mark.parametrize("f0", [55., 220., 880.])
def test_pitch_detection(f0):
    t = torch.arange(SR) / SR
    x = sum(torch.sin(2 * math.pi * f0 * k * t + k) / k for k in range(1, 8))
    f, conf = detect_pitch(x, SR)
    assert f == pytest.approx(f0, rel=0.005) and conf > 0.9


def test_wav_round_trip(tmp_path):
    x = torch.sin(torch.arange(SR) * 0.05) * 0.5
    write_wav(str(tmp_path / "a.wav"), x, SR)
    assert (read_wav(str(tmp_path / "a.wav"), SR) - x).abs().max() < 1e-3
    up = read_wav(str(tmp_path / "a.wav"), 44100)
    assert len(up) == 44100 and (up[2000:-2000:2] - x[1000:-1000]).abs().max() < 0.01


def test_bad_patches_are_rejected():
    p = presets.get("fm")
    p["edges"].append({"from": "car1", "to": "mod1", "port": "pm"})
    with pytest.raises(PatchError, match="feedback loop"):
        Graph(p)
    p = presets.get("additive")
    p["edges"] = p["edges"][1:]
    with pytest.raises(PatchError, match="not connected"):
        Graph(p)


def test_fit_recovers_pitch_from_a_wrong_start_and_respects_locks():
    """No warm start: 200 -> 233 Hz has to come from the gradient alone."""
    true = {**presets.get("additive"), "span": 0.5}
    true["nodes"][0]["params"]["freq"] = 233.
    target = render_patch(true, 0.5, SR)
    start = presets.get("additive")
    start["nodes"][0]["params"]["freq"] = 200.
    start["nodes"][0]["lock"] = ["vib_rate", "vib_depth", "bend", "bend_time"]
    start["nodes"][1]["lock"] = ["amps", "stretch"]
    for r in fit(start, target, SR, steps=100, population=2, spread=0.05, warm=False, device="cpu"):
        pass
    assert r.done and r.loss < 0.5 * r.start_loss
    assert r.patch["nodes"][0]["params"]["freq"] == pytest.approx(233., rel=0.005)
    assert "vib_rate" not in r.patch["nodes"][0]["params"]
