"""Recursive filters applied as convolutions with a float64 impulse response.

A float32 recursion is only as good as float32 coefficients and state allow.
That is fine for ordinary filters, but not for narrow ones: a 4th-order
Butterworth low-pass at 0.01 of Nyquist in ``(b, a)`` form is off by a third.
Here the host computes the impulse response in float64 from the original
coefficients, and the GPU convolves. The result keeps float32 accuracy for any
filter, and the same code covers complex coefficients and any order.

:func:`get` returns the cached :class:`System` for a filter. ``System.sensitive``
says whether the float32 recursion is measurably wrong for it.
"""

from __future__ import annotations

import functools

import mlx.core as mx
import numpy as np

from ._array import matmul, result_to_mlx, to_numpy

#: largest relative error allowed to the float32 recursion on the probe signal
_PROBE_TOL = 2e-5
_MAX_TAPS = 1 << 22
_MAX_STATE = 1 << 24  # taps * states held on the host for ``zi``
_HOST_ZI = 1 << 22  # samples of state response computed per host batch


class System:
    """One filter, as ``(b, a)`` or second-order sections, in float64."""

    def __init__(self, kind, coeffs):
        self.kind, self.coeffs = kind, coeffs
        if kind == "sos":
            self.ns = 2 * len(coeffs[0])
            dens = [s[3:] for s in coeffs[0]]
        else:
            b, a = coeffs
            self.ns = max(b.size, a.size) - 1
            dens = [a]
        self.complex = any(np.iscomplexobj(c) for c in coeffs)
        self.dtype = np.complex128 if self.complex else np.float64
        with np.errstate(all="ignore"):
            r = max((float(np.abs(np.roots(d)).max(initial=0)) for d in dens), default=0.0)
        self.radius = r
        # samples after which the response is below 1e-10 of its size; repeated
        # poles decay later than their radius says, hence the margin
        self.memory = (np.inf if not r < 1 else
                       self.ns + 2 if r == 0 else self.ns * 4 + 2 + 1.7 * np.log(1e-10) / np.log(r))
        self._taps = np.empty(0)
        self._free = np.empty((0, self.ns))
        self._reach = np.empty((0, self.ns))

    def host(self, x, zi=None, dtype=None, axis=-1):
        """scipy's recursion along ``axis``."""
        import scipy.signal as sps

        c = self.coeffs if dtype is None else [np.asarray(v, dtype) for v in self.coeffs]
        x = np.asarray(x, dtype or (np.complex128 if np.iscomplexobj(x) else np.float64))
        if self.kind == "sos":
            return sps.sosfilt(c[0], x, axis=axis, zi=zi)
        return sps.lfilter(c[0], c[1], x, axis=axis, zi=zi)

    def _float32_fails(self, x, zi):
        low = np.complex64 if self.complex else np.float32
        with np.errstate(all="ignore"):
            want = self.host(x, zi)[0]
            got = self.host(x, zi.astype(low), dtype=low)[0]
            peak = np.abs(want).max()
            # a filter that diverges in float64 too is not float32's fault
            return bool(np.isfinite(peak) and not np.abs(got - want).max() <= _PROBE_TOL * peak)

    def _probe(self):
        n = int(min(max(3 * self.memory, 1024), 1 << 16))
        return np.random.default_rng(0).standard_normal(n + self.ns).astype(np.float32)

    @functools.cached_property
    def sensitive(self):
        """True if the float32 recursion misses the float64 one by over 2e-5."""
        x = 1 + self._probe()[self.ns :]
        return self._float32_fails(x, np.zeros(self.zi_shape()))

    @functools.cached_property
    def sensitive_to_state(self):
        """The same, for the response to an arbitrary initial state."""
        zi = self._probe()[: self.ns].reshape(self.zi_shape())
        return self.sensitive or self._float32_fails(np.zeros(self._probe().size, np.float32), zi)

    def length(self, n):
        """Taps needed for ``n`` output samples."""
        return int(min(n, self.memory))

    def usable(self, n, with_state=False):
        k = self.length(n)
        if k > _MAX_TAPS or (with_state and k * self.ns > _MAX_STATE):
            return False
        h = self.taps(n)
        # a growing response would bury the early outputs in rounding noise
        return bool(np.isfinite(h).all() and (self.radius < 1.0001 or np.abs(h).max() < 1e4))

    def _padded(self, k):
        return min(max(256, 2 * self.ns, 1 << int(k - 1).bit_length()), max(k, _MAX_TAPS))

    def taps(self, n):
        k = self.length(n)
        if self._taps.size < k:
            delta = np.zeros(self._padded(k))
            delta[0] = 1
            with np.errstate(all="ignore"):
                self._taps = self.host(delta)
        return self._taps[:k]

    def zi_shape(self):
        return (self.ns // 2, 2) if self.kind == "sos" else (self.ns,)

    def free(self, n):
        """(k, states): output of each unit initial state with zero input."""
        k = self.length(n)
        if len(self._free) < k:
            zi = np.eye(self.ns).reshape((self.ns, *self.zi_shape()))
            if self.kind == "sos":
                zi = np.moveaxis(zi, 1, 0)
            with np.errstate(all="ignore"):
                self._free = self.host(np.zeros((self.ns, self._padded(k))), zi=zi)[0].T
        return self._free[:k]

    def reach(self, n):
        """(k, states): state ``j`` steps after a unit impulse."""
        import scipy.signal as sps

        k = self.length(n)
        if len(self._reach) < k:
            if self.kind == "sos":
                sections = [(c[:3], c[3:]) for c in self.coeffs[0]]
            else:
                b, a = self.coeffs
                sections = [tuple(np.pad(v, (0, self.ns + 1 - v.size)) / a[0] for v in (b, a))]
            u = np.zeros(self._padded(k), self.dtype)
            u[0] = 1
            cols = []
            for b, a in sections:
                v = sps.lfilter(b, a, u)
                # the delay line in terms of the section's input and output
                order = len(b) - 1
                for i in range(1, order + 1):
                    cols.append(sum(b[j] * np.r_[np.zeros(j - i), u[: u.size - (j - i)]]
                                    - a[j] * np.r_[np.zeros(j - i), v[: v.size - (j - i)]]
                                    for j in range(i, order + 1)))
                u = v
            self._reach = np.stack(cols, axis=1)
        return self._reach[:k]

    @functools.lru_cache(maxsize=8)  # noqa: B019 - systems live in a bounded cache
    def carry(self, n):
        """(states, states): state after ``n`` samples of zero input."""
        k = self.length(n)
        if k < n:
            return np.zeros((self.ns, self.ns))
        zi = np.eye(self.ns).reshape((self.ns, *self.zi_shape()))
        if self.kind == "sos":
            out = self.host(np.zeros((self.ns, n)), zi=np.moveaxis(zi, 1, 0))[1]
            return np.moveaxis(out, 0, 1).reshape(self.ns, self.ns).T
        return self.host(np.zeros((self.ns, n)), zi=zi)[1].T


@functools.lru_cache(maxsize=64)
def _cached(kind, *parts):
    return System(kind, [np.frombuffer(b, d).reshape(s).copy() for b, d, s in parts])


def get(kind, *coeffs):
    parts = []
    for c in coeffs:
        c = np.asarray(c)
        c = np.ascontiguousarray(c, np.complex128 if np.iscomplexobj(c) else np.float64)
        parts.append((c.tobytes(), c.dtype.str, c.shape))
    return _cached(kind, *parts)


def convolve(sys, x):
    """Zero-state output for ``x`` of shape (channels, samples)."""
    from .convolution import oaconvolve

    n = x.shape[-1]
    h = result_to_mlx(np.ascontiguousarray(sys.taps(n)))
    if h.size == 1:
        return x * h[0]
    return oaconvolve(x, h[None, :], mode="full", axes=[1])[:, :n]


def _pad_to(y, n):
    if y.shape[-1] == n:
        return y
    return mx.concatenate([y, mx.zeros((y.shape[0], n - y.shape[-1]), dtype=y.dtype)], axis=1)


def _free_response(sys, zi, n):
    free = sys.free(n)
    if isinstance(zi, np.ndarray):
        step = max(1, _HOST_ZI // max(1, len(free)))
        parts = [result_to_mlx(np.ascontiguousarray(zi[i : i + step] @ free.T))
                 for i in range(0, len(zi), step)]
        y = parts[0] if len(parts) == 1 else mx.concatenate(parts)
    else:
        y = matmul(zi, result_to_mlx(np.ascontiguousarray(free.T)))
    return _pad_to(y, n)


def apply(sys, x, zi):
    """Filter (channels, samples) from state ``zi`` (channels, states).

    Returns ``(y, zf)``. For a sensitive filter ``zf`` is a float64 NumPy array
    (and ``zi`` should be): rounding the state to float32 once would undo the
    accuracy of everything before it.
    """
    n = x.shape[-1]
    y = convolve(sys, x) + _free_response(sys, zi, n)
    reach, carry = sys.reach(n), sys.carry(n).T
    tail = x[:, n - len(reach):][:, ::-1]
    if sys.sensitive:
        return y, np.asarray(to_numpy(tail)).astype(
            np.result_type(to_numpy(tail), np.float64)) @ reach + to_numpy(zi) @ carry
    zf = matmul(tail, result_to_mlx(np.ascontiguousarray(reach)))
    zi = result_to_mlx(zi) if isinstance(zi, np.ndarray) else zi
    return y, zf + matmul(zi, result_to_mlx(np.ascontiguousarray(carry)))


def apply_steady(sys, x, zi):
    """Filter from state ``zi * x[:, :1]`` where ``zi`` is a float64 vector."""
    n = x.shape[-1]
    y = convolve(sys, x)
    start = result_to_mlx(np.ascontiguousarray(sys.free(n) @ zi))
    return y + _pad_to(x[:, :1] * start[None, :], n)
