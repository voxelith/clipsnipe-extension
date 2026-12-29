"""Spectral losses, returned per candidate as [B]."""
import torch

SCALES = (2048, 1024, 512, 256, 128)


def _mag(x, n):
    X = torch.stft(x, n, n // 4, window=torch.hann_window(n, device=x.device), return_complex=True, center=True)
    return (X.real ** 2 + X.imag ** 2 + 1e-10).sqrt()


class SpectralLoss:
    def __init__(self, target):
        """target: [T]"""
        self.t = {n: _mag(target[None], n) for n in SCALES if n <= len(target)}
        n = max(self.t)
        self.n = n
        # Bin widths on a log-ish frequency axis, so an octave error costs about
        # the same wherever it happens.
        f = torch.arange(n // 2 + 1, device=target.device) / 4 + 1
        self.width = torch.diff(torch.log(f), append=torch.log(f[-1:] + 0.25))[None, :, None]
        T = self.t[n]
        self.cdf = T.cumsum(1) / T.sum(1, keepdim=True)
        e = T.sum(1)
        self.weight = e / e.sum()

    def spectral(self, x):
        """Multi-resolution STFT distance: precise, but blind to far-off pitch errors."""
        total = 0
        for n, T in self.t.items():
            S = _mag(x, n)
            eps = 1e-3 * T.max()  # ignore anything 60 dB down
            conv = (((S - T) ** 2).sum((1, 2)) + 1e-12).sqrt() / (T ** 2).sum().sqrt()
            total = total + conv + (torch.log(S + eps) - torch.log(T + eps)).abs().mean((1, 2))
        return total / len(self.t)

    def transport(self, x):
        """Wasserstein-1 between normalised spectra, frame by frame.

        Measures how far energy has to *move* in frequency, so it has a useful
        slope even when the partials of the two sounds do not overlap at all.
        """
        S = _mag(x, self.n)
        cdf = S.cumsum(1) / S.sum(1, keepdim=True)
        return (((cdf - self.cdf).abs() * self.width).sum(1) * self.weight).sum(1)

    def __call__(self, x, transport=0.):
        loss = self.spectral(x)
        return loss + transport * self.transport(x) if transport else loss
