"""DSP nodes.

Every node is a pure function of batched tensors: signals are [B, T] (or [B, 1]
when constant), where B is a population of candidate patches rendered at once.
Nothing here loops over samples. Anything recursive in its usual form (filters,
waveguides, FM feedback) is written in a parallel form instead, because
per-sample loops are hopeless on a GPU and painfully slow under autograd.
"""
import math
from dataclasses import dataclass, field

import torch

TAU = 2 * math.pi
NODES = {}


@dataclass(frozen=True)
class P:
    """A bounded parameter. `mod` lets other nodes be patched into it."""
    default: object
    lo: float
    hi: float
    log: bool = False
    mod: bool = False
    phase: bool = False     # shifts the phase of all later samples; see fit.py
    unit: str = ""
    help: str = ""

    @property
    def shape(self):
        return (len(self.default),) + ((len(self.default[0]),) if isinstance(self.default[0], (list, tuple)) else ()) \
            if isinstance(self.default, (list, tuple)) else ()

    # The optimizer works on an unbounded u; the sigmoid keeps values in range.
    def to_value(self, u):
        x = torch.sigmoid(u)
        if self.log:
            return self.lo * torch.exp(x * math.log(self.hi / self.lo))
        return self.lo + (self.hi - self.lo) * x

    def from_value(self, v):
        v = torch.as_tensor(v, dtype=torch.float32)
        if self.log:
            x = torch.log(v.clamp(min=self.lo) / self.lo) / math.log(self.hi / self.lo)
        else:
            x = (v - self.lo) / (self.hi - self.lo)
        return torch.logit(x.clamp(0.002, 0.998))

    def modulate(self, base, amount, signal):
        """Log params are modulated in octaves, linear ones in fractions of range."""
        if self.log:
            return (base * torch.exp2(amount * signal)).clamp(self.lo, self.hi)
        return (base + amount * (self.hi - self.lo) * signal).clamp(self.lo, self.hi)


@dataclass
class Ctx:
    sr: int
    n: int
    batch: int
    device: torch.device
    span: float             # seconds covered by time-varying tables
    transpose: float = 1.0  # frequency multiplier, for playing learned patches
    generator: torch.Generator = None
    t: torch.Tensor = field(init=False)

    def __post_init__(self):
        self.t = (torch.arange(self.n, device=self.device) / self.sr)[None]


@dataclass(frozen=True)
class NodeType:
    name: str
    fn: object
    inputs: tuple
    params: dict
    family: str
    help: str


def node(name, family, inputs=(), **params):
    def deco(fn):
        NODES[name] = NodeType(name, fn, tuple(inputs), params, family, (fn.__doc__ or "").strip())
        return fn
    return deco


# ---------------------------------------------------------------- helpers

def phase(freq, c):
    """Cycles elapsed, unwrapped. Constant pitch avoids cumsum's rounding drift."""
    if freq.shape[-1] == 1:
        return freq * c.t
    dt = 1.0 / c.sr
    return torch.cumsum(freq, -1) * dt - freq[:, :1] * dt


def fade_nyquist(freq, sr):
    """1 below ~0.45 sr, falling to 0 at Nyquist, so partials vanish smoothly."""
    return ((0.5 * sr - freq) / (0.05 * sr)).clamp(0, 1)


def fft_len(n):
    """Smallest 2^a or 3*2^a >= n."""
    p = 1 << (n - 1).bit_length()
    return p * 3 // 4 if p * 3 // 4 >= n else p


def scalar(x):
    return x.mean(-1, keepdim=True)


# ---------------------------------------------------------------- control

@node("Pitch", "control",
      freq=P(220., 20., 5000., log=True, mod=True, phase=True, unit="Hz"),
      vib_rate=P(5., 0.5, 12., log=True, phase=True, unit="Hz"),
      vib_depth=P(0.002, 0.0005, 1., log=True, unit="semitones"),
      bend=P(0., -12., 12., unit="semitones", help="offset at t=0, decaying to 0"),
      bend_time=P(0.05, 0.005, 1., log=True, unit="s"))
def pitch(c, p, i):
    """Fundamental frequency in Hz, with vibrato and an onset bend."""
    semis = p["vib_depth"] * torch.sin(TAU * p["vib_rate"] * c.t) + p["bend"] * torch.exp(-c.t / p["bend_time"])
    return p["freq"] * c.transpose * torch.exp2(semis / 12)


@node("Env", "control",
      attack=P(0.005, 0.0005, 2., log=True, unit="s"),
      decay=P(0.4, 0.005, 8., log=True, unit="s"),
      sustain=P(0.3, 0., 1.),
      hold=P(1., 0.01, 8., log=True, unit="s", help="note-off time"),
      release=P(0.15, 0.005, 4., log=True, unit="s"))
def env(c, p, i):
    """ADSR envelope, 0 to 1, in closed form."""
    a = (c.t / p["attack"]).clamp(max=1)
    d = p["sustain"] + (1 - p["sustain"]) * torch.exp(-(c.t - p["attack"]).clamp(min=0) / p["decay"])
    r = torch.exp(-(c.t - p["hold"]).clamp(min=0) / p["release"])
    return a * d * r


@node("LFO", "control",
      rate=P(4., 0.05, 30., log=True, mod=True, phase=True, unit="Hz"),
      offset=P(0., 0., 1., unit="cycles"))
def lfo(c, p, i):
    """Sine LFO, -1 to 1."""
    return torch.sin(TAU * (phase(p["rate"], c) + p["offset"]))


# ---------------------------------------------------------------- additive

HARMONICS, FRAMES = 40, 16


@node("Additive", "additive", inputs=("pitch",),
      amps=P([[max(0.001, 0.5 / k * math.exp(-3 * f / FRAMES)) for f in range(FRAMES)]
              for k in range(1, HARMONICS + 1)], 1e-4, 1., log=True,
             help="harmonic x time breakpoint, packed towards the onset"),
      stretch=P(1e-5, 1e-6, 0.02, log=True, phase=True, help="inharmonicity: f_k = k f0 sqrt(1 + B k^2)"))
def additive(c, p, i):
    """40 sine partials, each with its own learned amplitude curve."""
    k = torch.arange(1, HARMONICS + 1, device=c.device, dtype=torch.float32)[None, :, None]
    ratio = k * torch.sqrt(1 + p["stretch"][:, :, None] * k * k)
    f0 = i["pitch"]
    # Quadratic breakpoint spacing: breakpoint j sits at span * (j / (F-1))^2.
    pos = (c.t[0] / c.span).clamp(0, 1).sqrt() * (FRAMES - 1)
    lo = pos.floor().long().clamp(max=FRAMES - 2)
    w = pos - lo
    a = p["amps"][:, :, lo] * (1 - w) + p["amps"][:, :, lo + 1] * w
    a = a * fade_nyquist(ratio * f0[:, None], c.sr)
    return (a * torch.sin(TAU * ratio * phase(f0, c)[:, None])).sum(1)


# ---------------------------------------------------------------- FM

@node("FMOp", "fm", inputs=("pitch", "pm"),
      ratio=P(1., 0.25, 16., log=True, mod=True, phase=True),
      index=P(2., 0., 12., mod=True, unit="rad", help="how strongly pm modulates phase"),
      feedback=P(0.02, 0., 0.95),
      level=P(1., 0., 1., mod=True))
def fm_op(c, p, i):
    """Sine operator. Patch operators into pm to stack them."""
    ph = TAU * (phase(i["pitch"] * p["ratio"], c) % 1.0)
    if i["pm"] is not None:
        ph = ph + p["index"] * i["pm"]
    # Instantaneous feedback y = sin(ph + b y) is a contraction for b < 1, so a
    # few fixed-point steps replace the usual one-sample-delay loop.
    y = torch.sin(ph)
    for _ in range(6):
        y = torch.sin(ph + p["feedback"] * y)
    return y * p["level"]


# ---------------------------------------------------------------- subtractive

def poly_blep(ph, dt):
    """Polynomial correction that band-limits a unit step at ph = 0."""
    a = ph / dt
    b = (ph - 1) / dt
    return torch.where(ph < dt, 2 * a - a * a - 1, torch.where(ph > 1 - dt, b * b + 2 * b + 1, torch.zeros_like(ph)))


@node("Osc", "subtractive", inputs=("pitch",),
      ratio=P(1., 0.25, 4., log=True, mod=True, phase=True),
      shape=P(0.2, 0., 1., mod=True, help="0 = saw, 1 = pulse"),
      width=P(0.5, 0.05, 0.95, mod=True, help="pulse width"),
      level=P(1., 0., 1., mod=True))
def osc(c, p, i):
    """Band-limited saw / pulse oscillator (polyBLEP)."""
    f = i["pitch"] * p["ratio"]
    dt = (f / c.sr).clamp(1e-5, 0.45)

    def saw(x):
        x = x % 1.0
        return 2 * x - 1 - poly_blep(x, dt.expand_as(x))
    ph = phase(f, c)
    s = saw(ph)
    pulse = s - saw(ph + p["width"])  # difference of two saws; DC-free
    return p["level"] * ((1 - p["shape"]) * s + p["shape"] * pulse)


@node("Noise", "subtractive", level=P(0.5, 0.001, 1., log=True, mod=True))
def noise(c, p, i):
    """White noise. Redrawn on every training step, so its spectrum is learned, not one take."""
    # Density per Hz is what matters, so scale with sample rate.
    x = torch.randn(c.batch, c.n, device=c.device, generator=c.generator)
    return p["level"] * x * 0.3 * math.sqrt(c.sr / 22050)


@node("Filter", "subtractive", inputs=("in",),
      cutoff=P(1500., 30., 16000., log=True, mod=True, unit="Hz"),
      q=P(1., 0.5, 15., log=True, mod=True),
      mode=P(0.05, 0., 2., help="0 = lowpass, 1 = bandpass, 2 = highpass"))
def filter_(c, p, i):
    """Resonant state-variable filter, applied per frame in the frequency domain."""
    x = i["in"].expand(c.batch, c.n)
    size, hop = 1024, 256
    nfft = 2 * size  # room for the filter's ring
    pad = size
    frames = (c.n + 2 * pad - size) // hop + 1
    win = torch.hann_window(size, device=c.device) / 2  # sums to 1 at 75% overlap
    X = torch.fft.rfft(torch.nn.functional.pad(x, (pad, pad)).unfold(-1, size, hop) * win, nfft)

    centre = (torch.arange(frames, device=c.device) * hop + size // 2 - pad).clamp(0, c.n - 1)

    def per_frame(v):
        return (v if v.shape[-1] == 1 else v[:, centre])[..., None]
    H = svf_response(torch.arange(nfft // 2 + 1, device=c.device) * c.sr / nfft,
                     per_frame(p["cutoff"]), per_frame(p["q"]), p["mode"][..., None], c.sr)
    y = torch.fft.irfft(X * H, nfft).transpose(1, 2)
    length = (frames - 1) * hop + nfft
    y = torch.nn.functional.fold(y, (1, length), (1, nfft), stride=(1, hop))
    return y[:, 0, 0, pad:pad + c.n]


def svf_response(freqs, cutoff, q, mode, sr):
    def warp(f):
        return torch.tan(math.pi * (f / sr).clamp(1e-6, 0.4995))
    w = warp(freqs) / warp(cutoff.clamp(max=0.49 * sr))
    # Divided through by (1 + w^2) so nothing overflows near Nyquist.
    a = 1 / (1 + w * w)
    b = w * a / q
    lp, bp, hp = (1 - mode).clamp(min=0), 1 - (mode - 1).abs(), (mode - 1).clamp(min=0)
    return torch.complex(lp * a - hp * (1 - a), bp * b) / torch.complex(2 * a - 1, b)


# ---------------------------------------------------------------- physical

@node("Strike", "physical",
      width=P(0.0005, 5e-5, 0.02, log=True, unit="s", help="softer mallet or pick = wider"),
      level=P(0.5, 0.001, 1., log=True))
def strike(c, p, i):
    """One short knock at t = 0, to excite a String or Modal. Unlike noise, it is identical every time."""
    return p["level"] * torch.exp(-c.t / p["width"])


@node("String", "physical", inputs=("pitch", "in"),
      t60=P(2., 0.05, 20., log=True, unit="s", help="decay time of the fundamental"),
      damping=P(0.3, 0.001, 0.95, help="loop lowpass: higher = duller"),
      stiffness=P(1e-5, 1e-6, 0.01, log=True, phase=True, help="inharmonicity"),
      pick=P(0.2, 0.02, 0.5, help="excitation point along the string"),
      level=P(0.5, 0.001, 1., log=True))
def string(c, p, i):
    """Waveguide string (extended Karplus-Strong). Excite it through `in`."""
    # The feedback loop is LTI, so its closed-loop response 1/(1 - L(z)) can be
    # evaluated at all FFT bins at once. Doing so on a circle slightly outside
    # |z| = 1 (weighting by e^-at in, e^+at out) stops the long ring from
    # wrapping round the end of the buffer.
    x = i["in"].expand(c.batch, c.n)
    f0 = scalar(i["pitch"])
    n = fft_len(c.n * 3 // 2)
    alpha = 9.0 / n
    decay = torch.exp(-alpha * torch.arange(c.n, device=c.device))
    X = torch.fft.rfft(x * decay, n)
    w = TAU * torch.arange(n // 2 + 1, device=c.device)[None] / n
    w0 = TAU * f0 / c.sr

    b = p["damping"]
    # Damping is specified at 22.05 kHz; convert so patches sound alike at any rate.
    b = b ** (22050 / c.sr)
    r = math.exp(-alpha)
    lp = (1 - b) / torch.complex(1 - b * r * torch.cos(w), b * r * torch.sin(w))
    # Phase and gain of the lowpass at f0, removed so it does not detune the
    # string or shorten the fundamental's t60.
    lp_delay = torch.atan2(b * torch.sin(w0), 1 - b * torch.cos(w0)) / w0
    lp_gain = (1 - b) / torch.sqrt(1 - 2 * b * torch.cos(w0) + b * b)
    gain = torch.minimum(10 ** (-3 / (p["t60"] * f0)) / lp_gain, torch.full_like(b, 0.99999))

    xh = w / w0
    B = p["stiffness"]
    s = torch.sqrt(1 + 4 * B * xh * xh)
    q = torch.sqrt(2 / (1 + s))
    theta = TAU * xh * q                    # loop phase that puts partial k at k f0 sqrt(1 + B k^2)
    delay = TAU / w0 / (q * s)              # its group delay, in samples
    theta = theta - w * lp_delay
    mag = gain * torch.exp(-alpha * (delay - lp_delay).clamp(min=0))
    loop = lp * torch.complex(mag * torch.cos(theta), -mag * torch.sin(theta))
    pp = theta * p["pick"]
    pm = torch.exp(-alpha * delay * p["pick"])
    comb = torch.complex(1 - pm * torch.cos(pp), pm * torch.sin(pp))
    y = torch.fft.irfft(X * comb / (1 - loop), n)[:, :c.n]
    return p["level"] * y / decay


MODES = 24
_BAR = [((2 * k + 1) / 3.0112) ** 2 for k in range(1, MODES + 1)]


@node("Modal", "physical", inputs=("pitch", "in"),
      ratio=P([min(r / _BAR[0], 60.) for r in _BAR], 0.2, 64., log=True, phase=True, help="mode frequency / pitch"),
      amp=P([0.5 / k for k in range(1, MODES + 1)], 1e-4, 1., log=True),
      t60=P([3. / k ** 0.7 for k in range(1, MODES + 1)], 0.01, 20., log=True, unit="s"))
def modal(c, p, i):
    """24 decaying resonances: bars, bells, plates. Struck by an impulse unless `in` is patched."""
    f = p["ratio"] * scalar(i["pitch"])
    a = p["amp"] * fade_nyquist(f, c.sr)
    y = (a[..., None] * torch.exp(-6.9078 * c.t / p["t60"][..., None]) * torch.sin(TAU * f[..., None] * c.t)).sum(1)
    if i["in"] is not None:
        n = fft_len(2 * c.n)
        y = torch.fft.irfft(torch.fft.rfft(y, n) * torch.fft.rfft(i["in"].expand(c.batch, c.n), n), n)[:, :c.n] * 0.1
    return y


# ---------------------------------------------------------------- utility

@node("VCA", "utility", inputs=("in", "env"), gain=P(1., 0.001, 2., log=True, mod=True))
def vca(c, p, i):
    """Multiplies `in` by `env`."""
    y = p["gain"] * i["in"]
    return y if i["env"] is None else y * i["env"]


@node("Mixer", "utility", inputs=("a", "b", "c", "d"),
      **{f"gain_{k}": P(0.5, 0.001, 2., log=True, mod=True) for k in "abcd"})
def mixer(c, p, i):
    """Sums four inputs, each with a learned gain."""
    y = torch.zeros(c.batch, c.n, device=c.device)
    for k in "abcd":
        if i[k] is not None:
            y = y + p["gain_" + k] * i[k]
    return y


@node("Out", "utility", inputs=("in",), level=P(0.5, 1e-3, 4., log=True))
def out(c, p, i):
    """The patch's output."""
    return p["level"] * i["in"]


OPTIONAL = {("FMOp", "pm"), ("Modal", "in"), ("VCA", "env"),
            *(("Mixer", k) for k in "abcd")}
