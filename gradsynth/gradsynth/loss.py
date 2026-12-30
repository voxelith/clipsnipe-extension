"""Spectral losses for one-shot sounds, returned per candidate as [B]."""
import math

import torch

SCALES = (16384, 4096, 2048, 1024, 512, 256, 128)
TEXTURE = 0.12
PER_OCTAVE = 12
GRAIN = 0.15
COURSE = 0.3


def _mag(x, n):
    X = torch.stft(x, n, n // 4, window=torch.hann_window(n, device=x.device), return_complex=True)
    return (X.real ** 2 + X.imag ** 2 + 1e-10).sqrt()


class SpectralLoss:
    def __init__(self, target, sr):
        """target: [T]"""
        self.items = []
        self.wash = False  # also score blooms and smoothness, which drums learn better without
        for n in SCALES:
            if n > len(target) or (n > 4096 and 3 * n > len(target)):
                continue
            T = _mag(target[None], n)
            # Weight bins by their width in octaves. Linear bins would spend half the
            # loss above 11 kHz, where percussion mostly is not.
            f = torch.arange(n // 2 + 1, device=target.device) * sr / n
            w = 1 / (f + 80)
            if n < 4096:
                # A window under about three cycles long sees the waveform's phase, not
                # its spectrum. Leave those bins to the longer windows.
                w = w * (f >= 3 * sr / n)
            w = (w / w.sum())[None, :, None]
            eps = 1e-3 * T.max()
            self.items.append((n, T, w, eps, torch.log(T + eps), (T ** 2 * w).sum()))
        # Cymbals, snares and rooms are partly noise. No synth can or should copy the
        # exact speckle, so also compare smooth band levels, a semitone apart.
        self.bands = []
        for n in (8192, 2048, 512):
            if n > len(target):
                continue
            f = torch.arange(n // 2 + 1, device=target.device) * sr / n
            centre = 50 * 2 ** (torch.arange(math.ceil(PER_OCTAVE * math.log2(sr / 2 / 50)), device=target.device) / PER_OCTAVE)
            centre = centre[centre * 0.75 / PER_OCTAVE > sr / n]
            if len(centre):
                fb = (1 - (torch.log2((f[None] + 1e-3) / centre[:, None]) * PER_OCTAVE).abs()).clamp(min=0)
                fb = fb / fb.sum(1, keepdim=True).clamp(min=1e-6)
                power = fb @ _mag(target[None], n) ** 2
                self.bands.append((n, fb, 1e-6 * power.max(), torch.log(power + 1e-6 * power.max())))
        # How each octave rises and falls, over logarithmic time. A bloom is over in half a
        # second, which an average over the whole tail would hardly notice.
        self.course = None
        n = 2048
        if len(target) >= 4 * n:
            f = torch.arange(n // 2 + 1, device=target.device) * sr / n
            edge = 90 * 2. ** torch.arange(math.ceil(math.log2(sr / 2 / 90)) + 1, device=target.device)
            fb = ((f[None] >= edge[:-1, None]) & (f[None] < edge[1:, None])).float()
            power = fb @ _mag(target[None], n) ** 2
            count = power.shape[2]
            cuts = sorted({round(count ** (k / 14)) for k in range(15)} | {0})
            spans = torch.zeros(count, len(cuts) - 1, device=target.device)
            for k, (a, b) in enumerate(zip(cuts, cuts[1:])):
                spans[a:b, k] = 1 / (b - a)
            power = power @ spans
            floor = 1e-7 * power.max()
            self.course = (n, fb, spans, floor, torch.log(power + floor))
        # Whether a sound rings with separate tones or is a smooth wash: how far the average
        # log level of the lines in a band falls below the log of their average power.
        self.grain = None
        n = 8192
        if len(target) >= 2 * n:
            f = torch.arange(n // 2 + 1, device=target.device) * sr / n
            edge = 200 * 2 ** (torch.arange(math.ceil(2 * math.log2(sr / 2 / 200)) + 1, device=target.device) / 2)
            fb = ((f[None] >= edge[:-1, None]) & (f[None] < edge[1:, None])).float()
            fb = fb / fb.sum(1, keepdim=True).clamp(min=1)
            power = _mag(target[None], n) ** 2
            floor = 1e-7 * power.max()
            level = fb @ power
            weight = (level > 1e-5 * level.max()).float()
            self.grain = (n, fb, floor, self._grain(power, fb, floor), weight / weight.sum())
        n, T, w, *_ = next(i for i in self.items if i[0] <= 4096)
        self.first = n
        self.octaves = w * (torch.log2(torch.tensor(sr / 2 / 80.)) + 1)
        self.cdf = T.cumsum(1) / T.sum(1, keepdim=True)
        energy = T.sum(1)
        self.weight = energy / energy.sum()

    @staticmethod
    def _grain(power, fb, floor):
        return torch.log(fb @ power + floor) - fb @ torch.log(power + floor)

    def spectral(self, x):
        """Multi-resolution STFT distance. Long windows pin down pitch, short ones the attack."""
        total = 0
        for n, T, w, eps, logT, power in self.items:
            S = _mag(x, n)
            convergence = (((S - T) ** 2 * w).sum((1, 2)) / power + 1e-12).sqrt()
            total = total + convergence + ((torch.log(S + eps) - logT).abs() * w).sum(1).mean(1)
        total = total / len(self.items)
        for n, fb, eps, logT in self.bands:
            total = total + TEXTURE * (torch.log(fb @ _mag(x, n) ** 2 + eps) - logT).abs().mean((1, 2))
        if self.wash and self.course:
            n, fb, spans, floor, target = self.course
            total = total + COURSE * (torch.log(fb @ _mag(x, n) ** 2 @ spans + floor) - target).abs().mean((1, 2))
        if self.wash and self.grain:
            n, fb, floor, target, weight = self.grain
            total = total + GRAIN * ((self._grain(_mag(x, n) ** 2, fb, floor) - target).abs() * weight).sum((1, 2))
        return total

    def brightness(self, x):
        """Error in the share of energy between 1.4 and 11 kHz, where a bloom happens, as
        [B, time], and error in the overall level. Both in nepers of power."""
        n, fb, spans, _, target = self.course
        share = lambda power: torch.log(power[:, 4:7].sum(1) / power.sum(1).clamp(min=1e-20) + 1e-6)
        power = fb @ _mag(x, n) ** 2 @ spans
        return (share(power) - share(target.exp())).abs(), torch.log(power.sum((1, 2)) / target.exp().sum((1, 2)))

    def transport(self, x):
        """How far energy has to move in frequency, frame by frame. Keeps a useful
        slope even when the partials of the two sounds do not overlap at all."""
        S = _mag(x, self.first)
        cdf = S.cumsum(1) / S.sum(1, keepdim=True)
        return (((cdf - self.cdf).abs() * self.octaves).sum(1) * self.weight).sum(1)

    def __call__(self, x, transport=0.):
        loss = self.spectral(x)
        return loss + transport * self.transport(x) if transport else loss
