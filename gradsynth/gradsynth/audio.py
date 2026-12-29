"""WAV I/O and the target analysis used to warm-start a fit."""
import wave

import numpy as np
import torch


def read_wav(path_or_file, sr):
    """Mono float32 tensor at `sr`. PCM 8/16/24/32-bit only."""
    with wave.open(path_or_file, "rb") as w:
        width, ch, rate = w.getsampwidth(), w.getnchannels(), w.getframerate()
        raw = np.frombuffer(w.readframes(w.getnframes()), np.uint8)
    if width == 1:
        x = (raw.astype(np.float32) - 128) / 128
    else:
        b = raw.reshape(-1, width)
        full = np.zeros((len(b), 4), np.uint8)
        full[:, 4 - width:] = b
        x = full.view("<i4")[:, 0].astype(np.float32) / 2 ** 31
    return resample(torch.from_numpy(x.reshape(-1, ch).mean(1).copy()), rate, sr)


def resample(x, src, dst):
    if src == dst:
        return x
    n = round(len(x) * dst / src)
    X = torch.fft.rfft(x)
    Y = torch.zeros(n // 2 + 1, dtype=X.dtype)
    k = min(len(X), len(Y))
    Y[:k] = X[:k]
    return torch.fft.irfft(Y, n) * (n / len(x))


def write_wav(path_or_file, x, sr):
    x = x.detach().cpu().numpy()
    x = x / max(1.0, float(np.abs(x).max()) / 0.98)
    with wave.open(path_or_file, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((x * 32767).astype("<i2").tobytes())


def prepare(x, sr, max_seconds):
    """Trim leading silence, cap the length, normalise the peak."""
    peak = x.abs().max()
    if not torch.isfinite(peak) or peak < 1e-5:
        raise ValueError("the target sound is silent")
    start = max(0, int((x.abs() > 0.01 * peak).nonzero()[0]) - int(0.002 * sr))
    x = x[start:start + int(max_seconds * sr)]
    if len(x) < 2048:
        x = torch.nn.functional.pad(x, (0, 2048 - len(x)))
    return x * (0.9 / x.abs().max())


def detect_pitch(x, sr, lo=40., hi=2000.):
    """YIN over the loudest frames. Returns (Hz, periodicity 0..1)."""
    size = min(int(sr * 0.1), len(x) // 2)
    maxlag = min(int(sr / lo), size - 1)
    frames = x[:len(x) - 1].unfold(0, 2 * size, size // 2) if len(x) > 2 * size else x[None, :2 * size]
    frames = frames[frames.pow(2).sum(1).argsort(descending=True)[:9]].double()
    n = 4 * size
    a = frames[:, :size]
    corr = torch.fft.irfft(torch.fft.rfft(a, n).conj() * torch.fft.rfft(frames, n), n)[:, :maxlag + 1]
    cum = torch.nn.functional.pad(frames.pow(2).cumsum(1), (1, 0))
    energy = cum[:, size:size + maxlag + 1] - cum[:, :maxlag + 1]
    d = energy[:, :1] + energy - 2 * corr
    lag = torch.arange(1, maxlag + 1)
    cmnd = d[:, 1:] * lag / d[:, 1:].cumsum(1).clamp(min=1e-12)
    found = []
    for row in cmnd.numpy():
        first = int(sr / hi)
        below = np.nonzero(row[first:] < 0.15)[0]
        k = first + (int(below[0]) if len(below) else int(row[first:].argmin()))
        while k + 1 < len(row) and row[k + 1] < row[k]:
            k += 1
        shift = 0.
        if 0 < k < len(row) - 1:
            l, m, r = row[k - 1:k + 2]
            shift = 0.5 * (l - r) / (l - 2 * m + r + 1e-12)
        found.append((sr / (k + 1 + shift), 1 - row[k]))
    f, c = np.array(found).T
    return float(np.median(f)), float(np.clip(np.median(c), 0, 1))


def spectral_peaks(x, sr, count):
    """The `count` strongest spectral peaks as (Hz, relative amplitude)."""
    n = 1 << (len(x) - 1).bit_length()
    m = torch.fft.rfft(x * torch.hann_window(len(x)), n).abs()
    m[:int(30 * n / sr)] = 0
    gap = max(1, int(15 * n / sr))  # peaks closer than 15 Hz count as one
    top = torch.nn.functional.max_pool1d(m[None, None], 2 * gap + 1, 1, gap)[0, 0]
    idx = ((m == top) & (m > 1e-3 * m.max())).nonzero()[:, 0]
    idx = idx[m[idx].argsort(descending=True)[:count]]
    return idx * sr / n, m[idx] / m.max()
