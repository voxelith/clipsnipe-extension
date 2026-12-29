"""Learn a patch's parameters from a target sound.

Fitting synths by gradient descent mostly fails by getting stuck, not by being
slow: pitch, FM ratios and delay lengths are full of local minima. So a
population of differently-initialised candidates is optimised in one batch and
thinned out as it goes. That batch is also what makes a GPU worthwhile.

Autograd is exact but useless for parameters like pitch. Nudging a frequency
shifts the phase of every later sample, which covers the loss in tiny, very
steep ripples; the exact gradient is the slope of a ripple, often with the wrong
sign, while the loss as a whole is a smooth bowl. For those parameters
(P.phase) the slope is instead measured across a finite distance, wide at first
and shrinking, by rendering each candidate twice more with antithetic
perturbations (SPSA). Everything else uses backprop.
"""
import math
from dataclasses import dataclass

import torch

from .audio import detect_pitch, prepare, spectral_peaks
from .graph import Graph
from .loss import SpectralLoss


PROBE_START, PROBE_END = 0.05, 0.0003  # in unconstrained units; about 7% and 0.04% of a frequency


def pick_device(name=None):
    if name and name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@dataclass
class Progress:
    step: int
    steps: int
    loss: float        # best candidate, spectral loss only
    start_loss: float  # best candidate at step 0
    population: int
    patch: dict = None
    audio: torch.Tensor = None
    done: bool = False


class Adam:
    """Adam over a dict of [B, ...] tensors whose batch can shrink mid-run."""

    def __init__(self, u, keys):
        self.keys, self.k = keys, 0
        self.m = {k: torch.zeros_like(u[k]) for k in keys}
        self.v = {k: torch.zeros_like(u[k]) for k in keys}

    def step(self, u, grads, lrs, b1=0.9, b2=0.99):
        self.k += 1
        for k in self.keys:
            g, lr = grads[k], lrs[k]
            if g is None:
                continue
            g = torch.nan_to_num(g, 0., 0., 0.)
            self.m[k] = b1 * self.m[k] + (1 - b1) * g
            self.v[k] = b2 * self.v[k] + (1 - b2) * g * g
            step = self.m[k] / (1 - b1 ** self.k) / ((self.v[k] / (1 - b2 ** self.k)).sqrt() + 1e-8)
            # Past +-7 the sigmoid is flat and a parameter could never come back.
            u[k] = (u[k].detach() - lr * step).clamp(-7, 7)

    def keep(self, idx):
        self.m = {k: v[idx] for k, v in self.m.items()}
        self.v = {k: v[idx] for k, v in self.v.items()}


def _initialise(graph, target, sr, pop, spread, gen, warm, device):
    """Candidate 0 is the patch as given; the rest are scattered around it."""
    u = {k: v.expand(pop, *v.shape[1:]).clone() for k, v in graph.initial().items()}
    for k, v in u.items():
        if not graph.locked(k):
            scale = spread * (0.3 if v.dim() > 1 else 1.)
            v[1:] += scale * torch.randn(v[1:].shape, generator=gen)
    if warm:
        f0, confidence = detect_pitch(target, sr)
        freqs, amps = spectral_peaks(target, sr, 24)
        if confidence < 0.6 and len(freqs):  # bells etc.: no clear period, use the strongest partial
            f0 = float(freqs[0])
        for i in graph.of_type("Pitch"):
            key, p = f"{i}.freq", graph.spec[f"{i}.freq"]
            if not graph.locked(key):
                # Detectors make octave errors, so a quarter of the population bets on one.
                octave = torch.zeros(pop)
                octave[3::8], octave[7::8] = 1., -1.
                cents = 0.002 * torch.randn(pop, generator=gen)
                cents[0] = 0
                u[key] = p.from_value(f0 * torch.exp2(octave + cents))
            for name in ("vib_depth", "bend"):
                if not graph.locked(f"{i}.{name}"):
                    u[f"{i}.{name}"][:] = graph.initial()[f"{i}.{name}"]
            hz = graph.spec[key].to_value(u[key])
            for m in graph.of_type("Modal"):
                if {"ratio", "amp"} & set(graph.nodes[m].get("lock", [])):
                    continue
                n = len(freqs)
                u[f"{m}.ratio"][:, :n] = graph.spec[f"{m}.ratio"].from_value(freqs[None] / hz[:, None])
                u[f"{m}.amp"][:, :n] = graph.spec[f"{m}.amp"].from_value(0.5 * amps)
    u = {k: v.to(device) for k, v in u.items()}

    key = f"{graph.out}.level"
    if not graph.locked(key):  # start everyone at the right loudness
        with torch.no_grad():
            p = graph.spec[key]
            rms = graph.render(u, len(target), sr).pow(2).mean(1).sqrt().clamp(min=1e-6)
            u[key] = p.from_value((p.to_value(u[key]) * target.pow(2).mean().sqrt().item() / rms).cpu()).to(device)
    return u


def fit(patch, target, sr=22050, steps=400, population=16, lr=0.06, spread=0.7, transport=1.0,
        max_seconds=3., warm=True, seed=0, device=None, report_every=10, probe=True):
    """Generator of Progress. The last one has done=True and holds the result.

    target: mono tensor at `sr`.
    probe: measure phase parameters' slopes by finite perturbation (see above)
        instead of autograd.
    """
    device = pick_device(device)
    target = prepare(target.float().cpu(), sr, max_seconds)
    n = len(target)
    graph = Graph({**patch, "span": n / sr})
    gen = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    u = _initialise(graph, target, sr, population, spread, gen, warm, device)
    keys = [k for k in graph.spec if not graph.locked(k)]
    if not keys:
        raise ValueError("every parameter is locked; nothing to learn")
    loss_fn = SpectralLoss(target.to(device))
    opt = Adam(u, keys)

    # Loss at fixed noise, so candidates are compared fairly.
    def score():
        with torch.no_grad():
            s = loss_fn(graph.render(u, n, sr, seed=1))
            return torch.nan_to_num(s, nan=math.inf)

    s = score()
    start = best_loss = s.min().item()
    best_u = {k: v[s.argmin()][None].clone() for k, v in u.items()}

    def snapshot(step, done=False):
        with torch.no_grad():
            audio = graph.render(best_u, n, sr, seed=1)[0].cpu()
        return Progress(step, steps, best_loss, start, len(s), graph.to_patch(best_u), audio, done)

    yield snapshot(0)
    cuts = {steps // 5: max(1, population // 2), steps * 2 // 5: max(1, population // 4),
            steps * 3 // 5: max(1, population // 8)}
    probed = [k for k in keys if probe and graph.spec[k].phase]
    smooth = [k for k in keys if k not in probed]
    for step in range(1, steps + 1):
        # Transport steers early on, then fades so the precise loss has the last word.
        w = transport * max(0., 1 - step / (0.5 * steps))
        cosine = 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * step / steps))
        grads, lrs = {}, {}
        noise = int(torch.randint(1 << 30, (), generator=gen))
        if smooth:
            for k in smooth:
                u[k].requires_grad_(True)
            loss = loss_fn(graph.render(u, n, sr, seed=noise), w)
            # Candidates share no parameters, so the gradient of the sum is each one's own.
            total = torch.nan_to_num(loss, 0., 0., 0.).sum()
            grads.update(zip(smooth, torch.autograd.grad(total, [u[k] for k in smooth], allow_unused=True)))
            lrs.update(dict.fromkeys(smooth, lr * min(1., step / 10) * cosine))
            u = {k: v.detach() for k, v in u.items()}
        if probed:
            reach = PROBE_START * (PROBE_END / PROBE_START) ** (step / steps)
            sign = {k: (torch.randint(0, 2, u[k].shape, generator=gen) * 2. - 1).to(device) for k in probed}
            with torch.no_grad():
                both = {k: torch.cat([v + reach * sign[k], v - reach * sign[k]]) if k in sign else torch.cat([v, v])
                        for k, v in u.items()}
                up, down = loss_fn(graph.render(both, n, sr, seed=noise), w).chunk(2)
            slope = (up - down) / (2 * reach)
            for k in probed:
                grads[k] = slope.view(-1, *[1] * (u[k].dim() - 1)) * sign[k]
                lrs[k] = 0.5 * reach
        opt.step(u, grads, lrs)

        if step in cuts or step % report_every == 0 or step == steps:
            s = score()
            if s.min().item() < best_loss:
                best_loss = s.min().item()
                best_u = {k: v[s.argmin()][None].clone() for k, v in u.items()}
            if step in cuts and cuts[step] < len(s):
                idx = s.argsort()[:cuts[step]]
                u = {k: v[idx] for k, v in u.items()}
                opt.keep(idx)
                s = s[idx]
            if step < steps:
                yield snapshot(step)
    yield snapshot(steps, done=True)
