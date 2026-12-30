"""WAV I/O and the target analysis used to warm-start a fit."""
import wave

import math

import numpy as np
import torch


def read(path, sr):
    """Mono float32 tensor from any format pedalboard can open, or PCM WAV without it."""
    try:
        from pedalboard.io import AudioFile
    except ImportError:
        return read_wav(path, sr)
    with AudioFile(str(path)) as f:
        x, rate = f.read(f.frames), f.samplerate
    return resample(torch.from_numpy(x.mean(0).copy()), int(rate), sr)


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
    x = np.nan_to_num(x) / max(1.0, float(np.abs(np.nan_to_num(x)).max(initial=0)) / 0.98)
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


def _slope_t60(level_db, dt):
    """T60 from a level curve, fitted from its peak down to 45 dB below."""
    k = int(level_db.argmax())
    y = level_db[k:]
    stop = np.nonzero(y < y[0] - 45)[0]
    y = y[:max(4, int(stop[0]) if len(stop) else len(y))]
    if len(y) < 3:
        return 0.05
    slope = np.polyfit(np.arange(len(y)) * dt, y, 1)[0]
    return float(np.clip(-60 / slope if slope < -1e-3 else 20., 0.02, 20.))


def partials(x, sr, count, lo=25., hi=1e9):
    """The strongest partials as (Hz, starting amplitude 0..1, T60), strongest first."""
    n = 1 << max(12, (min(len(x), 3 * sr) - 1).bit_length())
    # Skip the first few ms so the broadband strike does not hide the ringing modes.
    y = x[min(int(0.008 * sr), len(x) // 4):][:n]
    m = torch.fft.rfft(y * torch.hann_window(2 * len(y))[len(y):], n).abs()
    f = torch.arange(len(m)) * sr / n
    m[(f < lo) | (f > hi)] = 0
    peaks = []
    left = m.clone()
    for _ in range(count):
        k = int(left.argmax())
        if left[k] < 1e-3 * m.max() or left[k] <= 0:
            break
        a, b, c = [float(v) for v in torch.log(m[max(k - 1, 0):k + 2] + 1e-9)] if 0 < k < len(m) - 1 else (0, 0, 0)
        shift = 0.5 * (a - c) / (a - 2 * b + c) if a - 2 * b + c < -1e-9 else 0.
        peaks.append(((k + max(-1, min(1, shift))) * sr / n, float(m[k])))
        # Remove the whole hump, out to where the level turns up again, or a quickly
        # fading partial would be reported many times over.
        for step in (1, -1):
            j, floor = k, float(m[k])
            while 0 <= j < len(m) and (float(m[j]) < 1.5 * floor or abs(j - k) * sr / n < 6):
                floor = min(floor, float(m[j]))
                left[j] = 0
                j += step
    if not peaks:
        return np.zeros((0, 3))
    freqs = [hz for hz, _ in peaks]
    amp, t60 = measure(x, sr, freqs)
    return np.stack([freqs, amp / max(1e-9, amp.max()), t60], 1)


def measure(x, sr, freqs):
    """Starting amplitude and T60 of partials at known frequencies."""
    size = 2048
    if len(x) < 2 * size:
        x = torch.nn.functional.pad(x, (0, 2 * size - len(x)))
    S = torch.stft(x, size, 256, window=torch.hann_window(size), return_complex=True).abs().numpy()
    curves = [20 * np.log10(S[min(round(hz * size / sr), size // 2)] + 1e-7) for hz in freqs]
    amp = np.array([10 ** (c.max() / 20) * 4 / size for c in curves])
    t60 = np.array([_slope_t60(c, 256 / sr) for c in curves])
    # That blurs partials closer than 40 Hz together, and gongs have many. Where one rings
    # long enough, compare two long windows instead, which separate neighbours 2 Hz apart.
    n = int(1.2 * sr)
    if len(x) >= 2 * n:
        w = torch.hann_window(n)
        early, late = (torch.fft.rfft(y * w, 4 * n).abs().numpy() for y in (x[:n], x[n:2 * n]))
        for i, hz in enumerate(freqs):
            k, r = round(hz * 4 * n / sr), 5
            e, l = (float(m[max(0, k - r):k + r + 1].max()) for m in (early, late))
            fall = 20 * math.log10((e + 1e-9) / (l + 1e-9))
            t = min(60 * 1.2 / fall, 30.) if fall > 1e-3 else 30.
            if t > 0.8:
                t60[i] = t
                amp[i] = 2 * e / float((w * torch.exp(-6.9078 / (t * sr) * torch.arange(n))).sum())
    return amp, t60


def bands(x, sr, count=10):
    """Level (0..1) and T60 in the frequency bands that NoiseBands uses."""
    size = 512
    x = torch.nn.functional.pad(x, (0, max(0, 4 * size - len(x))))
    S = torch.stft(x, size, 128, window=torch.hann_window(size), return_complex=True).abs().numpy() ** 2
    f = np.arange(size // 2 + 1) * sr / size
    centre = 60 * np.exp(np.arange(count) * 0.6206)
    level, t60 = [], []
    for c in centre:
        near = np.abs(f - c) <= max(c * 0.31, sr / size / 2)
        curve = 10 * np.log10(S[near].mean(0) + 1e-14) if near.any() else np.full(S.shape[1], -140.)
        level.append(curve.max())
        t60.append(_slope_t60(curve, 128 / sr))
    level = np.array(level)
    return 10 ** ((level - level.max()) / 20), np.array(t60)


def hardness(x, sr):
    """The mallet's spectrum in the first 20 ms, as the Hz over which level falls by a factor of e."""
    k = int(x.abs().gt(0.05 * x.abs().max()).float().argmax())
    y = torch.nn.functional.pad(x[max(0, k - 32):][:int(0.02 * sr)], (0, 4096))[:4096]
    m = torch.fft.rfft(y).abs().numpy()
    f = np.arange(len(m)) * sr / 4096
    edges = np.geomspace(300, min(12000, sr * 0.45), 12)
    level = [np.log(np.sqrt((m[(f >= a) & (f < b)] ** 2).mean()) + 1e-9) for a, b in zip(edges, edges[1:])]
    level, centre = np.array(level), (edges[1:] + edges[:-1]) / 2
    loud = level > level.max() - 4  # 35 dB; below that is the recording's noise floor
    slope = np.polyfit(centre[loud], level[loud], 1)[0] if loud.sum() > 2 else -1 / 300
    return float(np.clip(-1 / slope if slope < -1e-6 else 20000., 100, 20000))
