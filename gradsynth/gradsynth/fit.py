"""Learn a patch's parameters from one or more recorded hits.

A population of differently-initialised candidates is optimised together and
thinned out as it goes, because synth parameters are full of local minima.

Gradients come from two places. Most parameters use exact derivatives of the
Cmajor code. Parameters marked `phase` shift a frequency or delay, which moves the
phase of every later sample and covers the loss in small steep ripples. Their slope
can also be measured across a finite, shrinking distance, by rendering each candidate
twice more with antithetic perturbations (SPSA).

Neither wins everywhere. Tables of frequencies do better measured. For single
frequencies, exact slopes find a clean pitch more reliably while measured ones do
slightly better on many recordings, so candidates alternate between the two and the
thinning decides.

Several targets can share a patch, each with its own velocity and note. That is how
"velocity to brightness" and the like get learned.
"""
import math
from dataclasses import dataclass, field

import numpy as np
import torch

from .audio import bands, detect_pitch, hardness, measure, partials, prepare, resample
from .graph import Graph
from .loss import SpectralLoss

PROBE_START, PROBE_END = 0.05, 0.0005  # in unconstrained units; about 8% and 0.08% of a frequency


def pick_device(name=None):
    """Device for the loss. The synths themselves run as native code on the CPU."""
    if name and name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@dataclass
class Target:
    audio: torch.Tensor
    velocity: float = 1.
    semitones: float = 0.  # above the patch's own pitch
    name: str = ""


@dataclass
class Progress:
    step: int
    steps: int
    loss: float        # best candidate, spectral loss only
    start_loss: float  # best candidate at step 0
    population: int
    patch: dict = None
    audio: list = field(default_factory=list)  # one render per target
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
            g = torch.nan_to_num(grads[k], 0., 0., 0.)
            self.m[k] = b1 * self.m[k] + (1 - b1) * g
            self.v[k] = b2 * self.v[k] + (1 - b2) * g * g
            step = self.m[k] / (1 - b1 ** self.k) / ((self.v[k] / (1 - b2 ** self.k)).sqrt() + 1e-8)
            # Past +-7 the sigmoid is flat and a parameter could never come back.
            u[k] = (u[k] - lrs[k] * step).clamp(-7, 7)

    def keep(self, idx):
        self.m = {k: v[idx] for k, v in self.m.items()}
        self.v = {k: v[idx] for k, v in self.v.items()}


class Problem:
    """A patch and its targets, evaluated for whole populations."""

    def __init__(self, graph, targets, sr, device):
        self.graph, self.targets, self.sr, self.device = graph, targets, sr, device
        self.losses = [SpectralLoss(t.audio.to(device), sr) for t in targets]

    def render(self, u, target, seed):
        t = self.targets[target]
        return self.graph.library.render(self.graph.flatten(u).numpy(), len(t.audio), self.sr, t.velocity, 2 ** (t.semitones / 12), seed)

    def loss(self, u, seed, transport=0.):
        with torch.no_grad():
            total = sum(f(torch.from_numpy(self.render(u, k, seed)).to(self.device), transport) for k, f in enumerate(self.losses))
            return torch.nan_to_num(total.cpu() / len(self.targets), nan=math.inf)

    def gradient(self, u, keys, seed, transport=0.):
        """Exact gradient with respect to the unconstrained parameters `keys`."""
        g = self.graph
        flat = g.flatten(u).numpy()
        which = np.array([g.offset[k] + j for k in keys for j in range(g.spec[k].size or 1)], np.int32)
        total = 0
        for t, f in zip(self.targets, self.losses):
            args = dict(velocity=t.velocity, pitch=2 ** (t.semitones / 12), seed=seed)
            x = torch.from_numpy(g.library.render(flat, len(t.audio), self.sr, **args)).to(self.device).requires_grad_()
            loss = torch.nan_to_num(f(x, transport), 0., 0., 0.)
            # Candidates are independent, so the gradient of the sum is each one's own.
            adjoint = torch.nan_to_num(torch.autograd.grad(loss.sum(), x)[0], 0., 0., 0.).cpu().numpy()
            total = total + g.library.pullback(flat, adjoint, self.sr, which, **args)
        total = torch.from_numpy(np.nan_to_num(total, nan=0., posinf=0., neginf=0.)) / len(self.targets)
        out, at = {}, 0
        for k in keys:
            p, n = g.spec[k], g.spec[k].size or 1
            x = torch.sigmoid(u[k])
            slope = x * (1 - x) * (p.to_value(u[k]) * math.log(p.hi / p.lo) if p.log else p.hi - p.lo)
            out[k] = total[:, at:at + n].reshape(u[k].shape) * slope
            at += n
        return out


def _all_partials(targets, sr, table):
    """The strongest partials of every hit, taken in turns. Soft hits
    show the low ones that a crash buries. Levels are as heard in the hardest hit."""
    order = sorted((t for t in targets if t.semitones == targets[0].semitones), key=lambda t: -t.velocity)
    lists = [list(partials(t.audio, sr, table.size, table.lo, table.hi)) for t in order]
    out = []
    while any(lists) and len(out) < table.size:
        for i, found in enumerate(lists):
            while found:
                f, a, t60 = found.pop(0)
                if all(abs(math.log2(f / g)) > 0.008 for g, *_ in out):
                    out.append((f, a, t60))
                    break
    out = np.array(out[:table.size]).reshape(-1, 3)
    if len(order) > 1 and len(out):
        amp, _ = measure(order[0].audio, sr, out[:, 0])
        out[:, 1] = amp / max(1e-9, amp.max())
    return out


def _initialise(problem, pop, spread, gen, warm):
    """Candidate 0 is the patch as given (plus analysis); the rest are scattered around it."""
    g, sr = problem.graph, problem.sr
    u = {k: v.expand(pop, *v.shape[1:]).clone() for k, v in g.initial().items()}
    for k, v in u.items():
        if not g.locked(k):
            v[1:] += spread * (0.4 if v.dim() > 1 else 1.) * torch.randn(v[1:].shape, generator=gen)
    if warm:
        # Pitch and bands come from the hardest hit: it has the most above the noise.
        t = max(problem.targets, key=lambda t: t.velocity)
        shift = 2 ** (-t.semitones / 12)
        found = partials(t.audio, sr, 24)
        f0, confidence = detect_pitch(t.audio, sr, 25.) if len(t.audio) > 4096 else (0, 0)
        low = [f for f, a, _ in found if f < 500 and a > 0.03] or [f for f, *_ in found[:1]]
        guesses = ([f0] if confidence > 0.75 else []) + low
        amp, t60 = bands(t.audio, sr)
        for key, p in g.spec.items():
            if g.locked(key) or not p.learn:
                continue
            v = u[key]
            if p.learn == "f0" and guesses:
                # A drum's strongest partial is often not its lowest, so spread the bets. Repeats of
                # a guess fan out around it: a falling pitch has no single peak.
                fan = torch.tensor([(0., 0.35, -0.25, 0.7, -0.5)[i // len(guesses) % 5] for i in range(pop)])
                f = torch.tensor([guesses[i % len(guesses)] for i in range(pop)]) * shift
                v[:] = p.from_value(f * torch.exp2(fan + 0.01 * torch.randn(pop, generator=gen)))
            elif p.learn.startswith("partials.") and len(found):
                column = {"freq": 0, "amp": 1, "t60": 2}[p.learn[9:]]
                table = g.spec.get(key.rsplit(".", 1)[0] + ".freqs", p)
                found = _all_partials(problem.targets, sr, table)
                n = min(len(found), p.size)
                x = found[:n, column] * (shift if column == 0 else 0.5 if column == 1 else 1)
                v[:, :n] = p.from_value(x)
                if column == 1 and n < p.size:
                    v[:, n:] = p.from_value(p.lo * 2)
            elif p.learn == "hardness":
                v[:] = p.from_value(hardness(t.audio, sr) * torch.exp2(torch.tensor([(0, -1, -2, 1)[i % 4] for i in range(pop)])))
            elif p.learn.startswith("bands.") and p.size == len(amp):
                v[:] = p.from_value(0.5 * amp if p.learn == "bands.amp" else t60)
            if v.dim() > 1:
                v[1:] += 0.15 * (p.learn != "partials.freq") * torch.randn(v[1:].shape, generator=gen)
    for key, p in g.spec.items():
        if p.learn == "level" and not g.locked(key):  # start everyone at the right loudness
            rms = np.mean([np.sqrt((problem.render(u, k, 1) ** 2).mean(1)) / (t.audio.pow(2).mean().sqrt().item())
                           for k, t in enumerate(problem.targets)], 0)
            u[key] = p.from_value(p.to_value(u[key]) / torch.from_numpy(np.nan_to_num(rms, nan=1.)).float().clamp(min=1e-6))
    return u


def fit(patch, targets, sr=44100, steps=200, population=8, lr=0.08, spread=0.6, transport=0.5,
        max_seconds=2.5, warm=True, seed=0, device=None, report_every=10, normalise=True):
    """Generator of Progress. The last one has done=True and holds the result.

    targets: a mono tensor at `sr`, or a list of Target.
    """
    device = pick_device(device)
    if isinstance(targets, torch.Tensor):
        targets = [Target(targets)]
    # One gain for the whole set, so quieter velocities stay quieter.
    loudest = max(float(t.audio.abs().max()) for t in targets)
    ready = []
    for t in targets:
        peak = float(t.audio.abs().max())
        ready.append(Target(prepare(t.audio.float().cpu(), sr, max_seconds) * ((peak / loudest) if normalise else 1.), t.velocity, t.semitones, t.name))
    graph = Graph(patch)
    keys = [k for k in graph.spec if not graph.locked(k)]
    if not keys:
        raise ValueError("every parameter is locked; nothing to learn")
    problem = fine = Problem(graph, ready, sr, device)
    # Explore at half the sample rate, where everything costs half as much, then
    # switch to the real one once the population has been thinned.
    coarse = Problem(graph, [Target(resample(t.audio, sr, sr // 2), t.velocity, t.semitones) for t in ready], sr // 2, device) \
        if sr >= 32000 and population > 2 else fine
    gen = torch.Generator().manual_seed(seed)
    u = _initialise(problem, population, spread, gen, warm)
    opt = Adam(u, keys)
    phase = [k for k in keys if graph.spec[k].phase]
    tables = [k for k in phase if graph.spec[k].size]
    exact = [k for k in keys if k not in tables]
    # Detected partials are already within a fraction of a percent. Refine those, do not search.
    step_size = {k: 0.04 if warm and graph.spec[k].learn == "partials.freq" else 0.3 if graph.spec[k].learn == "partials.t60" else 1. for k in phase}
    measured = torch.arange(population) % 2 == 1  # which candidates probe their single frequencies too

    def score():  # always the same noise, so candidates are compared fairly
        return fine.loss(u, 1)

    s = score()
    if not torch.isfinite(s).any():
        raise ValueError("this patch does not produce usable sound; check its modules for NaNs")
    start = best_loss = s.min().item()
    best = {k: v[s.argmin()][None].clone() for k, v in u.items()}

    def snapshot(step, done=False):
        audio = [torch.from_numpy(fine.render(best, k, 1)[0]) for k in range(len(ready))]
        return Progress(step, steps, best_loss, start, len(s), graph.to_patch(best), audio, done)

    yield snapshot(0)
    cuts = {steps // 6: max(1, population // 2), steps // 3: max(1, population // 4), steps * 3 // 5: max(1, population // 8)}
    for step in range(1, steps + 1):
        # Transport steers early on, then fades so the precise loss has the last word.
        problem = coarse if step <= steps // 3 else fine
        w = transport * max(0., 1 - step / (0.4 * steps))
        noise = int(torch.randint(2, 1 << 30, (), generator=gen))
        grads, lrs = {}, {}
        if exact:
            grads.update(problem.gradient(u, exact, noise, w))
            cosine = 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * step / steps))
            lrs.update(dict.fromkeys(exact, lr * min(1., step / 8) * cosine))
        if tables or (phase and measured.any()):
            reach = PROBE_START * (PROBE_END / PROBE_START) ** (step / steps)
            sign = {k: torch.randint(0, 2, u[k].shape, generator=gen) * 2. - 1 for k in phase}
            for k in phase:
                if k not in tables:
                    sign[k] = sign[k] * measured
            both = {k: torch.cat([v + reach * step_size[k] * sign[k], v - reach * step_size[k] * sign[k]]) if k in sign else torch.cat([v, v]) for k, v in u.items()}
            up, down = problem.loss(both, noise, w).chunk(2)
            slope = torch.nan_to_num((up - down) / (2 * reach), 0., 0., 0.)
            for k in phase:
                if k in tables:
                    grads[k], lrs[k] = slope[:, None] * sign[k], 0.5 * reach * step_size[k]
                else:
                    grads[k] = torch.where(measured, slope * sign[k], grads[k])
                    lrs[k] = torch.where(measured, 0.5 * reach, lrs[k])
        opt.step(u, grads, lrs)

        if step in cuts or step % report_every == 0 or step == steps:
            s = score()
            if s.min().item() < best_loss:
                best_loss = s.min().item()
                best = {k: v[s.argmin()][None].clone() for k, v in u.items()}
            if step in cuts and cuts[step] < len(s):
                idx = s.argsort()[:cuts[step]]
                u = {k: v[idx] for k, v in u.items()}
                opt.keep(idx)
                measured = measured[idx]
                s = s[idx]
            if step < steps:
                yield snapshot(step)
    yield snapshot(steps, done=True)
