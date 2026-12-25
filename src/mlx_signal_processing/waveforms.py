"""Waveform generators on the GPU.

Phases are accumulated in double-float arithmetic (see ``_dd``), so long time
axes and high frequencies keep float32-accurate samples. ``t`` keeps its
float64 precision when it is a NumPy array. Logarithmic and hyperbolic chirps
need float64 ``pow``/``log`` and stay on the CPU.
"""

from __future__ import annotations

import math

import mlx.core as mx
import numpy as np
import scipy.signal as sps

from ._array import input_size, result_to_mlx, to_mlx, to_numpy
from ._config import capability_fallback, use_mlx
from ._dd import poly_cycles, to_pair

__all__ = ["chirp", "gausspulse", "sawtooth", "square", "sweep_poly", "unit_impulse"]

_TWO_PI = 2 * math.pi


def _gpu(t):
    return isinstance(t, mx.array | np.ndarray) and t.ndim > 0 and use_mlx(input_size(t))


def _host_t(t):
    # float32 time axes would drag scipy's phase computation down to float32
    t = to_numpy(t)
    return t.astype(np.float64) if t.dtype.kind in "fiu" else t


def chirp(t, f0, t1, f1, method="linear", phi=0, vertex_zero=True, *, complex=False):
    """Frequency-swept cosine (``complex=True``: complex exponential)."""
    f0, t1, f1 = float(f0), float(t1), float(f1)
    poly = None
    if method in ("linear", "lin", "li"):
        poly = [(f1 - f0) / t1 / 2, f0, 0.0]
    elif method in ("quadratic", "quad", "q"):
        b = (f1 - f0) / t1**2
        # vertex_zero=False: f1*t + b*((t1 - t)^3 - t1^3)/3, expanded
        poly = ([b / 3, 0.0, f0, 0.0] if vertex_zero
                else [-b / 3, b * t1, f1 - b * t1**2, 0.0])
    if poly is None or not _gpu(t):
        if poly is None and _gpu(t) and method in (
                "logarithmic", "log", "lo", "hyperbolic", "hyp"):
            capability_fallback("chirp", f"method={method!r}")
        kw = {"complex": True} if complex else {}
        return result_to_mlx(sps.chirp(_host_t(t), f0, t1, f1, method, phi, vertex_zero, **kw))
    poly[-1] += float(phi) / 360
    th = _TWO_PI * poly_cycles(to_pair(t), poly)
    if complex:
        return mx.cos(th) + mx.array(1j) * mx.sin(th)
    return mx.cos(th)


def sweep_poly(t, poly, phi=0):
    """Cosine whose instantaneous frequency is the polynomial ``poly``."""
    coeffs = poly.coeffs if isinstance(poly, np.poly1d) else np.asarray(to_numpy(poly), float)
    if not _gpu(t):
        return result_to_mlx(sps.sweep_poly(_host_t(t), coeffs, phi))
    c = np.polyint(coeffs)
    c[-1] += phi / 360
    return mx.cos(_TWO_PI * poly_cycles(to_pair(t), c))


def _unit_cycle(t):
    """t / (2*pi) reduced to [0, 1)."""
    c = poly_cycles(to_pair(t), [1 / _TWO_PI, 0.0])
    c = mx.where(c < 0, c + 1, c)
    return mx.where(c >= 1, mx.zeros_like(c), c)


def sawtooth(t, width=1):
    """Sawtooth or triangle wave of period 2*pi.

    Samples that fall on a jump (within float rounding) may land on either
    side of it, here and in scipy.
    """
    if not _gpu(t):
        return result_to_mlx(sps.sawtooth(_host_t(t), to_numpy(width)))
    c, w = _unit_cycle(t), to_mlx(width)
    # `where` guards keep the untaken branch finite
    up = 2 * c / mx.where(w > 0, w, mx.ones_like(w)) - 1
    down = (w + 1 - 2 * c) / mx.where(w < 1, 1 - w, mx.ones_like(w))
    return mx.where((w > 1) | (w < 0), mx.array(np.nan), mx.where(c < w, up, down))


def square(t, duty=0.5):
    """Square wave of period 2*pi (see :func:`sawtooth` about jumps)."""
    if not _gpu(t):
        return result_to_mlx(sps.square(_host_t(t), to_numpy(duty)))
    c, w = _unit_cycle(t), to_mlx(duty)
    y = mx.where(c < w, mx.array(1.0), mx.array(-1.0))
    return mx.where((w > 1) | (w < 0), mx.array(np.nan), y)


def gausspulse(t, fc=1000, bw=0.5, bwr=-6, tpr=-60, retquad=False, retenv=False):
    """Gaussian-modulated sinusoid; ``t="cutoff"`` returns the cutoff time."""
    if isinstance(t, str) or not _gpu(t) or fc < 0 or bw <= 0 or bwr >= 0:
        out = sps.gausspulse(t if isinstance(t, str) else _host_t(t), fc, bw, bwr, tpr,
                             retquad, retenv)
        if isinstance(t, str):
            return out
        return tuple(map(result_to_mlx, out)) if isinstance(out, tuple) else result_to_mlx(out)
    pair = to_pair(t)
    a = (math.pi * fc * bw) ** 2 / (4.0 * math.log(10.0 ** (bwr / 20.0)))
    env = mx.exp(-mx.square(pair[0] * math.sqrt(-a)))
    th = _TWO_PI * poly_cycles(pair, [fc, 0.0])
    out = (env * mx.cos(th),)
    if retquad:
        out += (env * mx.sin(th),)
    if retenv:
        out += (env,)
    return out if len(out) > 1 else out[0]


def unit_impulse(shape, idx=None, dtype=float):
    """Discrete unit impulse (float32, or complex64 for complex ``dtype``)."""
    shape = (int(shape),) if np.ndim(shape) == 0 else tuple(int(s) for s in shape)
    if idx is None:
        idx = (0,) * len(shape)
    elif isinstance(idx, str) and idx == "mid":
        idx = tuple(s // 2 for s in shape)
    elif np.ndim(idx) == 0:
        idx = (int(idx),) * len(shape)
    if len(idx) != len(shape) or any(not -s <= i < s for i, s in zip(idx, shape, strict=True)):
        raise IndexError(f"index {idx} is out of bounds for shape {shape}")
    out = mx.zeros(shape, dtype=mx.complex64 if np.dtype(dtype).kind == "c" else mx.float32)
    out[tuple(int(i) for i in idx)] = 1
    return out
