"""Deconvolution, linear-system simulation and vector strength on the GPU.

``deconvolve``, ``lsim`` and ``dlsim`` are recursions in scipy. When the
system is stable, its impulse response is computed once in float64 on the host
and applied by FFT convolution on the GPU. Systems whose response does not die
out (unstable, integrating, or extremely slow) have no accurate float32 form
and run in scipy.
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import scipy.signal as sps

from ._array import input_size, matmul, result_to_mlx, signal_np, to_mlx, to_numpy
from ._config import capability_fallback, use_mlx
from .convolution import oaconvolve

__all__ = ["deconvolve", "dlsim", "lsim", "vectorstrength"]

_TAIL = 1e-9
_MAX_RESPONSE = 1 << 17


def _inverse_response(den, n):
    """Impulse response of 1/den, cut where it has died out; None if it does not."""
    size = 1024
    while True:
        size = min(size, n)
        with np.errstate(over="ignore", invalid="ignore"):
            h = sps.lfilter([1.0], den, np.eye(1, size)[0])
        if not np.all(np.isfinite(h)):
            return None
        if size == n and n <= _MAX_RESPONSE and np.abs(h).max() < 1e3 * np.abs(h[0]):
            return h
        # a window of len(den)-1 negligible outputs means a negligible state
        tail = max(len(den) - 1, 64)
        if size > 2 * tail and np.abs(h[-tail:]).max() <= _TAIL * np.abs(h).max():
            live = np.flatnonzero(np.abs(h) > _TAIL * np.abs(h).max())[-1]
            return h[: live + 1]
        if size >= min(n, _MAX_RESPONSE):
            return None
        size *= 8


def deconvolve(signal, divisor):
    """Quotient and remainder of ``signal`` divided by ``divisor``."""
    num, den = np.atleast_1d(to_numpy(signal)), np.atleast_1d(to_numpy(divisor))
    big = num.ndim == den.ndim == 1 and 0 < den.size <= num.size and use_mlx(num.size)
    h = None
    if big and den[0] != 0:
        m = num.size - den.size + 1
        den64 = den.astype(np.result_type(den, np.float64))
        h = _inverse_response(den64, m)
    if h is None:
        if big:
            capability_fallback("deconvolve", "a divisor whose inverse does not decay")
        up = [v.astype(np.result_type(v, np.float64)) for v in (signal_np(num), den)]
        return tuple(result_to_mlx(np.asarray(o)) for o in sps.deconvolve(*up))
    x = to_mlx(signal)
    taps = result_to_mlx(h)
    quot = oaconvolve(x[:m], taps, mode="full")[:m]
    return quot, x - oaconvolve(quot, result_to_mlx(den64), mode="full")


def _simulate(A, B, C, D, u, x0):
    """x[k+1] = A x[k] + B u[k], y = C x + D u with float64 host matrices.

    Returns (y, x) as (n, outputs) and (n, states) MLX arrays, or None when
    the state's memory is too long.
    """
    n, ns = u.shape[0], A.shape[0]
    radius = np.abs(np.linalg.eigvals(A)).max() if ns else 0.0
    if radius >= 1:
        return None
    # impulse responses of every state to every input, and to the initial state
    inputs = np.concatenate([B, x0[:, None]], axis=1)
    k = 1 if radius == 0 else int(np.ceil(np.log(_TAIL) / np.log(radius)))
    k = min(n, max(k, 1) * 2 + ns)
    if k * inputs.size > 1 << 22:
        return None
    # doubling: rows [m, 2m) are A^m applied to rows [0, m)
    h, step = inputs[None], A
    while h.shape[0] < k:
        h = np.concatenate([h, np.einsum("ij,tjk->tik", step, h)])
        step = step @ step
    h = h[:k]
    x = mx.zeros((n, ns))
    ua = result_to_mlx(u)
    for j in range(B.shape[1]):
        resp = result_to_mlx(h[: max(1, n - 1), :, j])
        drive = ua[: n - 1, j : j + 1] if n > 1 else ua[:0, j : j + 1]
        if n > 1:
            part = oaconvolve(drive, resp, mode="full", axes=[0])[: n - 1]
            x = x + mx.concatenate([mx.zeros((1, ns)), part])
    if np.any(x0):
        free = np.zeros((n, ns), np.float32)
        free[:k] = h[:, :, -1]
        x = x + mx.array(free)
    y = matmul(x, result_to_mlx(C.T)) + matmul(ua, result_to_mlx(D.T))
    return y, x


def _squeeze_states(x):
    return x[:, 0] if x.shape[1] == 1 else x


def lsim(system, U, T, X0=None, interp=True):
    """Simulate a continuous-time LTI system; returns ``(T, yout, xout)``."""
    t = np.atleast_1d(np.asarray(to_numpy(T), np.float64))
    u = None if U is None else np.asarray(to_numpy(U), np.float64)
    if not isinstance(system, sps.lti):
        system = tuple(to_numpy(s) for s in system) if isinstance(system, tuple) else system
    x0 = None if X0 is None else np.asarray(to_numpy(X0), np.float64)
    if t.ndim == 1 and use_mlx(t.size) and u is not None and u.ndim and u.shape[0] == t.size:
        from scipy.linalg import expm

        sys = system if isinstance(system, sps.lti) else sps.lti(*system)
        ss = sys.to_ss()
        A, B, C, D = (np.atleast_2d(m).astype(float) for m in (ss.A, ss.B, ss.C, ss.D))
        dt = t[1] - t[0]
        u2 = u[:, None] if u.ndim == 1 else u
        ns, ni = B.shape
        start = np.zeros(ns) if x0 is None else np.broadcast_to(x0, (ns,)).copy()
        out = None
        if t[0] == 0 and dt > 0 and np.allclose(np.diff(t), dt) and u2.shape[1] == ni:
            if interp:  # first-order hold, scipy's block exponential
                M = np.zeros((ns + 2 * ni,) * 2)
                M[:ns, :ns], M[:ns, ns : ns + ni] = A * dt, B * dt
                M[ns : ns + ni, ns + ni :] = np.eye(ni)
                E = expm(M)
                Bd1 = E[:ns, ns + ni :]
                drive = np.zeros((t.size, 2 * ni))
                drive[:, :ni], drive[:-1, ni:] = u2, u2[1:]
                Bd = np.concatenate([E[:ns, ns : ns + ni] - Bd1, Bd1], axis=1)
                D2 = np.concatenate([D, np.zeros_like(D)], axis=1)
            else:  # zero-order hold
                M = np.zeros((ns + ni,) * 2)
                M[:ns, :ns], M[:ns, ns:] = A * dt, B * dt
                E = expm(M)
                Bd, drive, D2 = E[:ns, ns:], u2, D
            out = _simulate(E[:ns, :ns], Bd, C, D2, drive, start)
        if out is not None:
            y, x = out
            return result_to_mlx(t), _squeeze_states(y), _squeeze_states(x)
        capability_fallback("lsim", "a system whose response does not decay")
    return tuple(result_to_mlx(np.asarray(o)) for o in sps.lsim(system, u, t, x0, interp))


def dlsim(system, u, t=None, x0=None):
    """Simulate a discrete-time LTI system.

    Returns ``(tout, yout)``, plus ``xout`` for state-space systems.
    """
    u_np = np.asarray(to_numpy(u), np.float64)
    if not isinstance(system, sps.dlti):
        system = tuple(to_numpy(s) for s in system)
    if t is None and use_mlx(u_np.shape[0] if u_np.ndim else 1):
        sys = system if isinstance(system, sps.dlti) else sps.dlti(*system[:-1], dt=system[-1])
        is_ss = isinstance(sys, sps.StateSpace)
        ss = sys.to_ss()
        mats = [np.atleast_2d(m) for m in (ss.A, ss.B, ss.C, ss.D)]
        u2 = u_np[:, None] if u_np.ndim == 1 else u_np
        if not any(np.iscomplexobj(m) for m in mats) and u2.shape[1] == mats[1].shape[1]:
            ns = mats[0].shape[0]
            start = np.zeros(ns) if x0 is None else np.asarray(to_numpy(x0), float).reshape(ns)
            out = _simulate(*(m.astype(float) for m in mats), u2, start)
            if out is not None:
                dt = 1.0 if ss.dt is True else ss.dt
                tout = result_to_mlx(np.arange(u2.shape[0]) * dt)
                return (tout, *out) if is_ss else (tout, out[0])
        capability_fallback("dlsim", "a system whose response does not decay")
    out = sps.dlsim(system, u_np, None if t is None else to_numpy(t),
                    None if x0 is None else to_numpy(x0))
    return tuple(result_to_mlx(np.asarray(o)) for o in out)


def vectorstrength(events, period):
    """Vector strength and phase of ``events`` for each ``period`` (float64 NumPy)."""
    from .extras import _phase_sums

    ev = np.asarray(to_numpy(events), np.float64)
    per = np.asarray(to_numpy(period), np.float64)
    if ev.ndim != 1 or per.ndim > 1 or not use_mlx(input_size(ev) * max(1, per.size)):
        return sps.vectorstrength(ev, per)
    if np.any(per <= 0):
        raise ValueError("periods must be positive")
    c, s = _phase_sums(ev, 1 / np.atleast_1d(per), np.ones((ev.size, 1), np.float32),
                       harmonics=False)[:, :, 0] / ev.size
    strength, phase = np.hypot(c, s), np.arctan2(s, c)
    return (strength, phase) if per.ndim else (strength[0], phase[0])
