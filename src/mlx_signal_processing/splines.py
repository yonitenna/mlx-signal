"""B-spline filters and symmetric IIR filters on the GPU.

scipy runs these as a forward and a backward recursion. Their impulse
responses decay geometrically, so the same outputs come from short FIR
convolutions, which run in parallel: about 20 taps for the cubic and quadratic
spline prefilters. Boundary handling follows scipy's recursions exactly:
half-sample mirror symmetry at the start, and the matching state at the end.
"""

from __future__ import annotations

import math

import mlx.core as mx
import numpy as np
import scipy.signal as sps

from ._array import input_size, result_to_mlx, signal_np, to_mlx, to_numpy
from ._config import capability_fallback, use_mlx
from .convolution import oaconvolve
from .extras import _DIRECT_2D_MAX, _take_pad, sepfir2d

__all__ = ["cspline1d", "cspline1d_eval", "cspline2d", "qspline1d", "qspline1d_eval",
           "qspline2d", "spline_filter", "symiirorder1", "symiirorder2"]

_TAIL = 1e-10  # impulse responses are cut where they fall below this
_CUBIC, _QUADRATIC = -2 + math.sqrt(3), -3 + 2 * math.sqrt(2)


def _decay_len(r):
    return 1 if r == 0 else max(2, math.ceil(math.log(_TAIL) / math.log(r)))


def _fir_valid(x, taps):
    """Valid-mode convolution of the last axis of a 2-D array with host taps."""
    h = mx.array(taps.astype(np.complex64 if np.iscomplexobj(taps) else np.float32))
    if h.size <= min(64, _DIRECT_2D_MAX) and mx.complex64 not in (x.dtype, h.dtype):
        return mx.conv_general(x[:, :, None], h[None, :, None], flip=True)[:, :, 0]
    return oaconvolve(x, h[None, :], mode="valid", axes=[1])


def _order1(x, c0, z1):
    """symiirorder1 along the last axis of a 2-D array."""
    n = x.shape[-1]
    k = min(_decay_len(abs(z1)), 2 * n)
    powers = z1 ** np.arange(k)
    # forward pass over the start-mirrored signal; scipy mirrors at most n samples
    m = min(k - 1, n)
    left = x[:, :m][:, ::-1]
    if k - 1 > m:
        left = mx.concatenate([mx.zeros((x.shape[0], k - 1 - m), dtype=x.dtype), left], axis=1)
    y = _fir_valid(mx.concatenate([left, x], axis=1), powers)
    # backward pass: the end value continues as a constant, whose response is
    # known in closed form; the remainder is zero past the end
    end = y[:, -1:]
    k = min(k, n)
    rest = mx.concatenate([y - end, mx.zeros((x.shape[0], k - 1), dtype=y.dtype)], axis=1)
    out = _fir_valid(rest[:, ::-1], c0 * powers[:k])[:, ::-1]
    return out + end * mx.array(np.asarray(c0 / (1 - z1)).astype(
        np.complex64 if np.iscomplexobj(z1) or np.iscomplexobj(c0) else np.float32))


def _order2_taps(r, omega, k):
    """Two-sided impulse response of symiirorder2 at lags -k..k."""
    cs = 1 - 2 * r * math.cos(omega) + r * r
    lag = np.abs(np.arange(-k, k + 1))
    c0 = (cs * cs * (1 + r * r) / (1 - r * r)
          / (1 - 2 * r * r * math.cos(2 * omega) + r**4))
    gamma = (1 - r * r) / (1 + r * r) / math.tan(omega)
    return c0 * r**lag * (np.cos(omega * lag) + gamma * np.sin(omega * lag))


def _order2_len(r, omega):
    # the sin(omega*k)/tan(omega) term grows like k for small omega
    return _decay_len(r) + 8 if omega else 0


def _order2(x, r, omega):
    k = _order2_len(r, omega)
    return _fir_valid(_take_pad(x, k, k, 1, "symmetric"), _order2_taps(r, omega, k))


def _along(fn, a, axis, *args):
    a = mx.moveaxis(a, axis, -1)
    out = fn(a.reshape(-1, a.shape[-1]), *args).reshape(a.shape)
    return mx.moveaxis(out, -1, axis)


def _route(name, x, needed, shortest):
    """True for the GPU path; otherwise scipy (loudly if only the length forbids it)."""
    if not use_mlx(input_size(x)):
        return False
    if shortest < needed:
        capability_fallback(name, f"a signal shorter than the filter's {needed}-sample memory")
        return False
    return True


def symiirorder1(signal, c0, z1, precision=-1.0):
    """Mirror-symmetric first-order IIR filter along the last axis.

    ``precision`` is accepted for compatibility; boundary sums are always
    evaluated to float32 accuracy.
    """
    shape = np.shape(signal)
    if abs(z1) >= 1:
        raise ValueError("|z1| must be less than 1.0")
    if len(shape) not in (1, 2):
        raise ValueError("Input must be 1D or 2D")
    if not _route("symiirorder1", signal, min(_decay_len(abs(z1)), 1 << 20), shape[-1]):
        return result_to_mlx(sps.symiirorder1(_f64(signal), c0, z1, precision))
    return _along(_order1, to_mlx(signal), -1, c0, z1)


def symiirorder2(input, r, omega, precision=-1.0):
    """Mirror-symmetric second-order IIR filter along the last axis."""
    shape = np.shape(input)
    if r >= 1.0:
        raise ValueError("r must be less than 1.0")
    if len(shape) not in (1, 2):
        raise ValueError("Input must be 1D or 2D")
    if not _route("symiirorder2", input, _order2_len(r, omega) or math.inf, shape[-1]):
        return result_to_mlx(sps.symiirorder2(_f64(input), r, omega, precision))
    return _along(_order2, to_mlx(input), -1, r, omega)


def _f64(x):
    x = signal_np(x)
    return x.astype(np.complex128 if np.iscomplexobj(x) else np.float64)


def _smoothing_poles(lam):
    tmp = math.sqrt(3 + 144 * lam)
    xi = 1 - 96 * lam + 24 * lam * tmp
    omega = math.atan2(math.sqrt(144 * lam - 1), math.sqrt(xi))
    rho = (24 * lam - 1 - math.sqrt(xi)) / (24 * lam) * math.sqrt((48 * lam + 24 * lam * tmp) / xi)
    # below 1/24 the closed form gives the reciprocal, negated pole, with
    # which scipy's recursion diverges
    return (rho, omega) if rho > 0 else (-1 / rho, math.pi - omega)


def _smooth_host(x, lamb):
    """Float64 smoothing prefilter. scipy's own ``cspline1d(x, lamb)`` starts
    its recursion with two samples swapped, so its first outputs are off."""
    rho, omega = _smoothing_poles(lamb)
    k = _order2_len(rho, omega)
    x = np.asarray(x)
    pad = [(0, 0)] * (x.ndim - 1) + [(k, k)]
    return sps.oaconvolve(np.pad(x, pad, "symmetric"),
                          _order2_taps(rho, omega, k).reshape((1,) * (x.ndim - 1) + (-1,)),
                          "valid", axes=-1)


def _spline(name, signal, lamb, z, gain, ndim, precision=None):
    if len(np.shape(signal)) != ndim:
        raise ValueError(f"signal must be {ndim}-D")
    smooth = lamb > 1 / 144.0
    need = _order2_len(*_smoothing_poles(lamb)) if smooth else _decay_len(abs(z))
    if not _route(name, signal, need, min(np.shape(signal), default=0)):
        x = _f64(signal)
        if smooth and x.size:
            for axis in range(ndim):
                x = np.moveaxis(_smooth_host(np.moveaxis(x, axis, -1), lamb), -1, axis)
            return result_to_mlx(x)
        args = () if precision is None else (precision,)
        return result_to_mlx(getattr(sps, name)(x, lamb, *args))
    a = to_mlx(signal)
    for axis in range(-1, -ndim - 1, -1):
        if smooth:
            a = _along(_order2, a, axis, *_smoothing_poles(lamb))
        else:
            a = _along(_order1, a, axis, -z * gain, z)
    return a


def cspline1d(signal, lamb=0.0):
    """Cubic B-spline coefficients of a 1-D signal, optionally smoothing."""
    if lamb != 0.0 and lamb <= 1 / 144.0:
        raise ValueError("lamb must be 0 or greater than 1/144")
    return _spline("cspline1d", signal, lamb, _CUBIC, 6.0, 1)


def qspline1d(signal, lamb=0.0):
    """Quadratic B-spline coefficients of a 1-D signal."""
    if lamb != 0.0:
        raise ValueError("Smoothing quadratic splines not supported yet.")
    return _spline("qspline1d", signal, 0.0, _QUADRATIC, 8.0, 1)


def cspline2d(signal, lamb=0.0, precision=-1.0):
    """Cubic B-spline coefficients of an image, optionally smoothing."""
    return _spline("cspline2d", signal, lamb, _CUBIC, 6.0, 2, precision)


def qspline2d(signal, lamb=0.0, precision=-1.0):
    """Quadratic B-spline coefficients of an image."""
    if lamb > 0:
        raise ValueError("lambda must be negative or zero")
    return _spline("qspline2d", signal, 0.0, _QUADRATIC, 8.0, 2, precision)


def spline_filter(Iin, lmbda=5.0):
    """Smoothing cubic spline filter of an image."""
    third = np.array([1 / 6, 4 / 6, 1 / 6], np.float32)
    return sepfir2d(cspline2d(Iin, lmbda), third, third)


def _spline_eval(name, cj, newx, dx, x0):
    c = to_mlx(cj)
    n = c.shape[0] if c.ndim else 0
    if c.ndim != 1 or n < 2 or not use_mlx(input_size(newx)):
        return result_to_mlx(getattr(sps, name)(
            to_numpy(cj), np.asarray(to_numpy(newx), np.float64), dx, x0))
    # positions reduce to (index, fraction) before float32 rounds them
    if isinstance(newx, mx.array):
        pos, floor, where, mod, xp = to_mlx(newx), mx.floor, mx.where, mx.remainder, mx
    else:
        pos, floor, where, mod, xp = np.asarray(newx, np.float64), np.floor, np.where, np.mod, np
    if x0 != 0 or dx != 1:
        pos = (pos - x0) / float(dx)
    period = 2 * (n - 1)
    pos = mod(pos, period)  # whole-sample mirror about both ends
    pos = where(pos > n - 1, period - pos, pos)
    cubic = name == "cspline1d_eval"
    if not cubic:
        pos = pos - 0.5
    base = floor(pos)
    u = pos - base
    if xp is np:
        base, u = mx.array(base.astype(np.int32)), mx.array(u.astype(np.float32))
    else:
        base = base.astype(mx.int32)
    v = 1 - u
    if cubic:
        w = [v * v * v / 6, (3 * u - 6) * u * u / 6 + 2 / 3, (3 * v - 6) * v * v / 6 + 2 / 3,
             u * u * u / 6]
    else:
        w = [v * v / 2, 0.75 - mx.square(u - 0.5), u * u / 2]
    out = 0.0
    for i, wi in enumerate(w):
        # x = n-1 touches coefficients past the end; scipy clamps the index
        out = out + c[mx.clip(base + (i - 1 if cubic else i), 0, n - 1)] * wi
    return out


def cspline1d_eval(cj, newx, dx=1.0, x0=0):
    """Evaluate a cubic spline with coefficients ``cj`` at ``newx``."""
    return _spline_eval("cspline1d_eval", cj, newx, dx, x0)


def qspline1d_eval(cj, newx, dx=1.0, x0=0):
    """Evaluate a quadratic spline with coefficients ``cj`` at ``newx``."""
    return _spline_eval("qspline1d_eval", cj, newx, dx, x0)
