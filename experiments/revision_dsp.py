"""Explicit processing policies and independent FIR block-convolution baseline.

The legacy causal fallback remains available in dsp.py for reproducing the submitted
paper. Revision experiments use strict zero-phase filtering unless a named causal
policy is being measured. Even-length symmetric FIRs are Type II, not Type I.
"""
from __future__ import annotations

import numpy as np
from scipy import signal
from dsp import bandpass_coefficients


def coefficients(fs: float, taps: int = 202) -> np.ndarray:
    if taps < 2 or fs <= 60:
        raise ValueError("Need at least two coefficients and fs > 60 Hz")
    return signal.firwin(taps, [0.5, 30.0], fs=fs, window="hamming", pass_zero=False)


def notch_coefficients(fs: float, mains: float):
    # A notch at/above Nyquist is undefined; do not silently move 50 Hz to 49.5 Hz.
    if mains >= fs / 2:
        return None
    return signal.iirnotch(mains, 30 if mains < 60 else 40, fs=fs)


def strict_filter(x, fs: float, taps: int = 202, mains: float | None = None):
    x = np.asarray(x, dtype=float)
    b = coefficients(fs, taps)
    y = signal.filtfilt(b, [1.0], x, axis=-1, padtype="odd", padlen=3 * taps)
    if mains is not None:
        notch = notch_coefficients(fs, mains)
        if notch is not None:
            y = signal.filtfilt(*notch, y, axis=-1, padtype="odd", padlen=9)
    return y


def context_filter(x, fs: float, window_s: float, context_s: float,
                   taps: int = 202, mains: float | None = None):
    """Filter real neighboring samples and crop; never switch to a causal result.

    At actual record boundaries use all available one-sided context and the same
    odd-extension policy as the whole-record reference. A deficient slice raises.
    """
    x = np.asarray(x, dtype=float)
    w = max(1, round(window_s * fs))
    pad = max(0, round(context_s * fs))
    out = np.empty_like(x)
    for a in range(0, x.shape[-1], w):
        b = min(a + w, x.shape[-1])
        lo, hi = max(0, a - pad), min(x.shape[-1], b + pad)
        # Fetch extra one-sided real samples if the call would otherwise be invalid.
        need = 3 * taps + 1
        if hi - lo < need:
            if lo == 0:
                hi = min(x.shape[-1], max(hi, need))
            if hi == x.shape[-1]:
                lo = max(0, min(lo, hi - need))
        y = strict_filter(x[..., lo:hi], fs, taps, mains)
        out[..., a:b] = y[..., a - lo:b - lo]
    return out


def stateful_causal(x, b, block: int):
    """Contiguous causal FIR blocks with carried state; reference is one-pass lfilter."""
    x = np.asarray(x, dtype=float)
    state = np.zeros(len(b) - 1)
    out = np.empty_like(x)
    for a in range(0, len(x), block):
        y, state = signal.lfilter(b, [1.0], x[a:a + block], zi=state)
        out[a:a + len(y)] = y
    return out


def delay_compensated(x, b, block: int):
    """Align causal FIR by fractional delay using interpolation; needs future output.

    This retains the one-pass magnitude response. It is not equivalent to filtfilt,
    whose magnitude is squared. Undefined tail samples are returned as NaN.
    """
    y = stateful_causal(x, b, block)
    idx = np.arange(len(y), dtype=float)
    return np.interp(idx + (len(b) - 1) / 2, idx, y, right=np.nan)


def fir_overlap_add_zero_phase(x, b):
    """Equivalent FIR two-pass interior convolution using SciPy overlap-add.

    H(z)H(z^-1) has symmetric kernel conv(b, reversed(b)). Match filtfilt's
    odd extension at actual record edges, then retain the original samples.
    This baseline excludes the IIR notch and is evaluated in the FIR-only arm.
    """
    x = np.asarray(x, dtype=float)
    pad = 3 * len(b)
    if len(x) <= pad:
        raise ValueError("Input must exceed the reference padding length")
    ext = np.concatenate([2 * x[0] - x[1:pad + 1][::-1], x,
                          2 * x[-1] - x[-pad - 1:-1][::-1]])
    kernel = np.convolve(b, b[::-1])
    y = signal.oaconvolve(ext, kernel, mode="same")
    return y[pad:pad + len(x)]


BANDS = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30)}


def bandpower(x, fs: float):
    """Relative 0.5–30 Hz Welch powers; interpolate exact band endpoints.

    Shared endpoints have zero integration measure. Each band is integrated with
    its endpoints inserted, avoiding gaps caused by excluding FFT boundary bins.
    """
    n = min(len(x), round(2 * fs))
    f, p = signal.welch(x, fs=fs, window="hann", nperseg=n, noverlap=n // 2,
                        nfft=n, detrend="constant", scaling="density")
    vals = []
    for lo, hi in BANDS.values():
        ff = np.r_[lo, f[(f > lo) & (f < hi)], hi]
        vals.append(np.trapezoid(np.interp(ff, f, p), ff))
    vals = np.asarray(vals)
    return vals / max(vals.sum(), np.finfo(float).tiny)
