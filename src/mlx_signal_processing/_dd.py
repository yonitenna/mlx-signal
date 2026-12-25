"""Double-float (float32 pair) arithmetic in MLX ops.

Metal has no float64, but a phase such as ``f * t`` needs far more than 24
bits before it is reduced to one cycle. A pair of float32 values carries about
48 bits, which keeps the reduced phase accurate to float32 for up to ~1e6
cycles and to ~1e-4 cycles at 1e9. The error-free transforms below stay valid
when a compiler contracts them into fused multiply-adds, so they can run under
``mx.compile`` as a single kernel.
"""

from __future__ import annotations

import functools

import mlx.core as mx
import numpy as np

from ._array import to_mlx


def split(v) -> tuple[np.ndarray, np.ndarray]:
    """float64 -> (hi, lo) float32 arrays with hi + lo ~ v."""
    v = np.asarray(v, np.float64)
    hi = v.astype(np.float32)
    with np.errstate(invalid="ignore"):
        lo = np.where(np.isfinite(hi), v - hi, 0.0).astype(np.float32)
    return hi, lo


def to_pair(t) -> tuple[mx.array, mx.array]:
    """Samples as an MLX float32 pair; float32 and MLX inputs are already exact."""
    if isinstance(t, mx.array) or getattr(t, "dtype", None) == np.float32:
        hi = to_mlx(t)
        return hi, mx.zeros_like(hi)
    hi, lo = split(t)
    return mx.array(hi), mx.array(lo)


def _two_sum(a, b):
    s = a + b
    bb = s - a
    return s, (a - (s - bb)) + (b - bb)


def _two_prod(a, b):
    p = a * b
    c = a * 4097.0
    ah = c - (c - a)
    al = a - ah
    c = b * 4097.0
    bh = c - (c - b)
    bl = b - bh
    return p, ((ah * bh - p) + ah * bl + al * bh) + al * bl


def _mul(a, b):
    p, e = _two_prod(a[0], b[0])
    e = e + (a[0] * b[1] + a[1] * b[0])
    s = p + e
    return s, e - (s - p)


def _add(a, b):
    s, e = _two_sum(a[0], b[0])
    e = e + (a[1] + b[1])
    h = s + e
    return h, e - (h - s)


def _cycles(hi, lo, c):
    r = (mx.broadcast_to(c[0, 0], hi.shape), mx.broadcast_to(c[0, 1], hi.shape))
    for k in range(1, c.shape[0]):
        r = _add(_mul(r, (hi, lo)), (c[k, 0], c[k, 1]))
    f = (r[0] - mx.round(r[0])) + r[1]
    return f - mx.round(f)


@functools.lru_cache(maxsize=16)
def _compiled(order):
    return mx.compile(_cycles)


def poly_cycles(pair, coeffs) -> mx.array:
    """frac(polyval(coeffs, t)) in [-0.5, 0.5], with float64 ``coeffs``."""
    c = mx.array(np.stack(split(np.atleast_1d(coeffs)), axis=1))
    return _compiled(c.shape[0])(pair[0], pair[1], c)
