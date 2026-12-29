"""Spectral losses for one-shot sounds, returned per candidate as [B]."""
import torch

SCALES = (4096, 2048, 1024, 512, 256, 128)


def _mag(x, n):
    X = torch.stft(x, n, n // 4, window=torch.hann_window(n, device=x.device), return_complex=True)
    return (X.real ** 2 + X.imag ** 2 + 1e-10).sqrt()


class SpectralLoss:
    def __init__(self, target, sr):
        """target: [T]"""
        self.items = []
        for n in SCALES:
            if n > len(target):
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
        n, T, w, *_ = self.items[0]
        self.first = n
        self.octaves = w * (torch.log2(torch.tensor(sr / 2 / 80.)) + 1)
        self.cdf = T.cumsum(1) / T.sum(1, keepdim=True)
        energy = T.sum(1)
        self.weight = energy / energy.sum()

    def spectral(self, x):
        """Multi-resolution STFT distance. Long windows pin down pitch, short ones the attack."""
        total = 0
        for n, T, w, eps, logT, power in self.items:
            S = _mag(x, n)
            convergence = (((S - T) ** 2 * w).sum((1, 2)) / power + 1e-12).sqrt()
            total = total + convergence + ((torch.log(S + eps) - logT).abs() * w).sum(1).mean(1)
        return total / len(self.items)

    def transport(self, x):
        """How far energy has to move in frequency, frame by frame. Keeps a useful
        slope even when the partials of the two sounds do not overlap at all."""
        S = _mag(x, self.first)
        cdf = S.cumsum(1) / S.sum(1, keepdim=True)
        return (((cdf - self.cdf).abs() * self.octaves).sum(1) * self.weight).sum(1)

    def __call__(self, x, transport=0.):
        loss = self.spectral(x)
        return loss + transport * self.transport(x) if transport else loss
