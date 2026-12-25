"""scipy.fft-compatible transforms on the GPU (the ``cupyx.scipy.fft`` surface).

Results are float32/complex64 MLX arrays. All lengths are safe: transforms that
MLX's Metal FFT cannot run correctly go through this library's four-step
decomposition (see ``_fft_core``), including inside n-d transforms.

``workers``, ``plan`` and ``overwrite_x`` are accepted and ignored. ``fht`` and
``ifht`` run on the CPU in float64.
"""

from __future__ import annotations

import math

import mlx.core as mx
import numpy as np
import scipy.fft as _spfft

from . import _fft_core as _core
from ._array import input_size, result_to_mlx, signal_np, to_mlx
from ._cache import TWIDDLES
from ._config import capability_fallback, use_mlx
from ._fft import next_fast_len

__all__ = [
    "dct", "dctn", "dst", "dstn", "fft", "fft2", "fftfreq", "fftn", "fftshift", "fht",
    "hfft", "hfft2", "hfftn", "idct", "idctn", "idst", "idstn", "ifft", "ifft2", "ifftn",
    "ifftshift", "ifht", "ihfft", "ihfft2", "ihfftn", "irfft", "irfft2", "irfftn",
    "next_fast_len", "rfft", "rfft2", "rfftfreq", "rfftn",
]

_NORMS = (None, "backward", "ortho", "forward")


def _check_norm(norm):
    if norm not in _NORMS:
        raise ValueError(f'Invalid norm value {norm!r}, should be "backward", "ortho" or "forward"')
    return norm or "backward"


def _scale(x, n, norm, inverse):
    """Apply ``norm`` to a transform that is unscaled forward and 1/n inverse."""
    if norm == "ortho":
        f = math.sqrt(n) if inverse else 1.0 / math.sqrt(n)
    elif norm == "forward":
        f = float(n) if inverse else 1.0 / n
    else:
        return x
    return x * mx.array(f, dtype=mx.float32)


def _real_input(x, name):
    a = to_mlx(x)
    if a.dtype == mx.complex64:
        raise TypeError(f"{name}: x must be a real sequence")
    return a


def _length(a, n, axis):
    if a.ndim == 0 or not -a.ndim <= axis < a.ndim:
        raise ValueError("axes exceeds dimensionality of input")
    n = a.shape[axis] if n is None else int(n)
    if n < 1:
        raise ValueError(f"invalid number of data points ({n}) specified")
    return n


def _slice_axis(a, axis, *args):
    sl = [slice(None)] * a.ndim
    sl[axis] = slice(*args)
    return a[tuple(sl)]


def _fit(a, n, axis):
    """Crop or zero-pad ``axis`` to length ``n``."""
    cur = a.shape[axis]
    if cur > n:
        return _slice_axis(a, axis, n)
    if cur < n:
        shape = list(a.shape)
        shape[axis] = n - cur
        a = mx.concatenate([a, mx.zeros(shape, dtype=a.dtype)], axis=axis)
    return a


def _hermitian(a, n, axis):
    """One-sided spectrum fitted to n//2+1 bins, with DC and Nyquist made real.

    numpy ignores those imaginary parts; MLX's Metal irfft does not.
    """
    a = _fit(a.astype(mx.complex64), n // 2 + 1, axis)
    parts = [mx.real(_slice_axis(a, axis, 0, 1)).astype(mx.complex64)]
    last = a.shape[axis] - (n % 2 == 0)
    if last > 1:
        parts.append(_slice_axis(a, axis, 1, last))
    if n % 2 == 0:
        parts.append(mx.real(_slice_axis(a, axis, n // 2, n // 2 + 1)).astype(mx.complex64))
    return mx.concatenate(parts, axis=axis)


def _host(name, x, *args, **kwargs):
    return result_to_mlx(getattr(_spfft, name)(signal_np(x), *args, **kwargs))


# ---------------------------------------------------------------------------
# 1-D
# ---------------------------------------------------------------------------


def fft(x, n=None, axis=-1, norm=None, overwrite_x=False, *, workers=None, plan=None):
    norm = _check_norm(norm)
    if not use_mlx(max(input_size(x), n or 0)):
        return _host("fft", x, n, axis, norm)
    a = to_mlx(x)
    n = _length(a, n, axis)
    return _scale(_core.fft(a, n=n, axis=axis), n, norm, False)


def ifft(x, n=None, axis=-1, norm=None, overwrite_x=False, *, workers=None, plan=None):
    norm = _check_norm(norm)
    if not use_mlx(max(input_size(x), n or 0)):
        return _host("ifft", x, n, axis, norm)
    a = to_mlx(x)
    n = _length(a, n, axis)
    return _scale(_core.ifft(a, n=n, axis=axis), n, norm, True)


def rfft(x, n=None, axis=-1, norm=None, overwrite_x=False, *, workers=None, plan=None):
    norm = _check_norm(norm)
    if not use_mlx(max(input_size(x), n or 0)):
        return _host("rfft", x, n, axis, norm)
    a = _real_input(x, "rfft")
    n = _length(a, n, axis)
    return _scale(_core.rfft(a, n=n, axis=axis), n, norm, False)


def irfft(x, n=None, axis=-1, norm=None, overwrite_x=False, *, workers=None, plan=None):
    norm = _check_norm(norm)
    if not use_mlx(max(input_size(x), n or 0)):
        return _host("irfft", x, n, axis, norm)
    a = to_mlx(x)
    n = 2 * (_length(a, None, axis) - 1) if n is None else n
    n = _length(a, n, axis)
    return _scale(_core.irfft(_hermitian(a, n, axis), n=n, axis=axis), n, norm, True)


_SWAP = {"backward": "forward", "forward": "backward", "ortho": "ortho"}


def hfft(x, n=None, axis=-1, norm=None, overwrite_x=False, *, workers=None, plan=None):
    """FFT of a signal with Hermitian symmetry: a real spectrum."""
    norm = _check_norm(norm)
    a = to_mlx(x)
    return irfft(mx.conj(a) if a.dtype == mx.complex64 else a, n, axis, _SWAP[norm])


def ihfft(x, n=None, axis=-1, norm=None, overwrite_x=False, *, workers=None, plan=None):
    norm = _check_norm(norm)
    return mx.conj(rfft(_real_input(x, "ihfft"), n, axis, _SWAP[norm]))


# ---------------------------------------------------------------------------
# n-D
# ---------------------------------------------------------------------------


def _shape_axes(a, s, axes):
    if s is not None:
        s = [int(s)] if np.isscalar(s) else [int(v) for v in s]
    if axes is None:
        if s is not None and len(s) > a.ndim:
            raise ValueError("shape requires more axes than are present")
        axes = range(a.ndim) if s is None else range(a.ndim - len(s), a.ndim)
    axes = [int(axes)] if np.isscalar(axes) else [int(v) for v in axes]
    if any(not -a.ndim <= ax < a.ndim for ax in axes):
        raise ValueError("axes exceeds dimensionality of input")
    axes = [ax % a.ndim for ax in axes]
    if len(set(axes)) != len(axes):
        raise ValueError("all axes must be unique")
    if s is None:
        s = [a.shape[ax] for ax in axes]
    if len(s) != len(axes):
        raise ValueError("when given, axes and shape arguments have to be of the same length")
    s = [a.shape[ax] if v == -1 else v for v, ax in zip(s, axes, strict=True)]
    if any(v < 1 for v in s):
        raise ValueError(f"invalid number of data points ({s}) specified")
    return s, axes


def _nd_work(x, s):
    return max(input_size(x), int(np.prod(np.abs(s))) if s is not None else 0)


def fftn(x, s=None, axes=None, norm=None, overwrite_x=False, *, workers=None, plan=None):
    norm = _check_norm(norm)
    if not use_mlx(_nd_work(x, s)):
        return _host("fftn", x, s, axes, norm)
    a = to_mlx(x)
    s, axes = _shape_axes(a, s, axes)
    a = a.astype(mx.complex64)
    for n, ax in zip(s, axes, strict=True):
        a = _core.fft(a, n=n, axis=ax)
    return _scale(a, math.prod(s), norm, False)


def ifftn(x, s=None, axes=None, norm=None, overwrite_x=False, *, workers=None, plan=None):
    norm = _check_norm(norm)
    if not use_mlx(_nd_work(x, s)):
        return _host("ifftn", x, s, axes, norm)
    a = to_mlx(x)
    s, axes = _shape_axes(a, s, axes)
    a = a.astype(mx.complex64)
    for n, ax in zip(s, axes, strict=True):
        a = _core.ifft(a, n=n, axis=ax)
    return _scale(a, math.prod(s), norm, True)


def rfftn(x, s=None, axes=None, norm=None, overwrite_x=False, *, workers=None, plan=None):
    norm = _check_norm(norm)
    if not use_mlx(_nd_work(x, s)):
        return _host("rfftn", x, s, axes, norm)
    a = _real_input(x, "rfftn")
    s, axes = _shape_axes(a, s, axes)
    if not axes:
        raise ValueError("at least 1 axis must be transformed")
    a = _core.rfft(a, n=s[-1], axis=axes[-1])
    for n, ax in zip(s[:-1], axes[:-1], strict=True):
        a = _core.fft(a, n=n, axis=ax)
    return _scale(a, math.prod(s), norm, False)


def irfftn(x, s=None, axes=None, norm=None, overwrite_x=False, *, workers=None, plan=None):
    norm = _check_norm(norm)
    if not use_mlx(_nd_work(x, s)):
        return _host("irfftn", x, s, axes, norm)
    a = to_mlx(x)
    default_last = s is None
    s, axes = _shape_axes(a, s, axes)
    if not axes:
        raise ValueError("at least 1 axis must be transformed")
    if default_last:
        s[-1] = 2 * (a.shape[axes[-1]] - 1) or 1  # scipy keeps a length-1 axis
    a = _fit(a.astype(mx.complex64), s[-1] // 2 + 1, axes[-1])
    for n, ax in zip(s[:-1], axes[:-1], strict=True):
        a = _core.ifft(a, n=n, axis=ax)
    a = _core.irfft(_hermitian(a, s[-1], axes[-1]), n=s[-1], axis=axes[-1])
    return _scale(a, math.prod(s), norm, True)


def hfftn(x, s=None, axes=None, norm=None, overwrite_x=False, *, workers=None, plan=None):
    norm = _check_norm(norm)
    a = to_mlx(x)
    return irfftn(mx.conj(a) if a.dtype == mx.complex64 else a, s, axes, _SWAP[norm])


def ihfftn(x, s=None, axes=None, norm=None, overwrite_x=False, *, workers=None, plan=None):
    norm = _check_norm(norm)
    return mx.conj(rfftn(_real_input(x, "ihfftn"), s, axes, _SWAP[norm]))


def _two_d(fn, name):
    def f2(x, s=None, axes=(-2, -1), norm=None, overwrite_x=False, *, workers=None, plan=None):
        return fn(x, s, axes, norm)

    f2.__name__ = f2.__qualname__ = name
    f2.__doc__ = f"2-D :func:`{fn.__name__}`."
    return f2


fft2, ifft2 = _two_d(fftn, "fft2"), _two_d(ifftn, "ifft2")
rfft2, irfft2 = _two_d(rfftn, "rfft2"), _two_d(irfftn, "irfft2")
hfft2, ihfft2 = _two_d(hfftn, "hfft2"), _two_d(ihfftn, "ihfft2")


# ---------------------------------------------------------------------------
# cosine and sine transforms
# ---------------------------------------------------------------------------


def _phase(num, den, count, offset=0.0):
    """exp(-i*pi*num*(k+offset)/den) for k < count, from float64 phases."""
    key = ("dct", num, den, count, offset)
    t = TWIDDLES.get(key)
    if t is None:
        th = -np.pi * num * (np.arange(count) + offset) / den
        t = mx.array(np.exp(1j * th).astype(np.complex64))
        TWIDDLES.put(key, t, t.size * 8)
    return t


def _alternate(n):
    return mx.array(np.where(np.arange(n) % 2, -1.0, 1.0).astype(np.float32))


def _rev(a):
    return a[..., ::-1]


# Unnormalized transforms of real arrays along the last axis, scipy's definitions.


def _dct1(a):
    ext = mx.concatenate([a, _rev(a[..., 1:-1])], axis=-1)
    return mx.real(_core.rfft(ext, axis=-1))


def _dct2(a):
    n = a.shape[-1]
    v = mx.concatenate([a[..., ::2], _rev(a[..., 1::2])], axis=-1)  # Makhoul reordering
    return 2 * mx.real(_core.fft(v, axis=-1) * _phase(1, 2 * n, n))


def _dct3(a):
    n = a.shape[-1]
    tail = mx.concatenate([mx.zeros(a.shape[:-1] + (1,)), _rev(a[..., 1:])], axis=-1)
    spec = (a.astype(mx.complex64) - mx.array(1j) * tail) * mx.conj(_phase(1, 2 * n, n))
    v = mx.real(_core.ifft(spec, axis=-1)) * n
    half = (n + 1) // 2
    even, odd = v[..., :half], _rev(v[..., half:])
    if n % 2:
        odd = mx.concatenate([odd, mx.zeros(a.shape[:-1] + (1,))], axis=-1)
    return mx.stack([even, odd], axis=-1).reshape(a.shape[:-1] + (2 * half,))[..., :n]


def _dct4(a):
    n = a.shape[-1]
    spec = _core.fft(a * _phase(1, 2 * n, n), n=2 * n, axis=-1)[..., :n]
    return 2 * mx.real(spec * _phase(1, 2 * n, n, 0.5))


def _dst1(a):
    z = mx.zeros(a.shape[:-1] + (1,))
    ext = mx.concatenate([z, a, z, -_rev(a)], axis=-1)
    return -mx.imag(_core.rfft(ext, axis=-1))[..., 1 : a.shape[-1] + 1]


def _dst2(a):
    return _rev(_dct2(a * _alternate(a.shape[-1])))


def _dst3(a):
    return _dct3(_rev(a)) * _alternate(a.shape[-1])


def _dst4(a):
    return _dct4(_rev(a)) * _alternate(a.shape[-1])


_R2R = {("dct", 1): _dct1, ("dct", 2): _dct2, ("dct", 3): _dct3, ("dct", 4): _dct4,
        ("dst", 1): _dst1, ("dst", 2): _dst2, ("dst", 3): _dst3, ("dst", 4): _dst4}
_INVERSE_TYPE = {1: 1, 2: 3, 3: 2, 4: 4}


def _edge_scale(a, first, last, f):
    w = np.ones(a.shape[-1], np.float32)
    if first:
        w[0] *= f
    if last:
        w[-1] *= f
    return a * mx.array(w)


def _r2r_last(a, kind, type, norm, orthogonalize):
    n = a.shape[-1]
    if kind == "dct" and type == 1 and n < 2:
        raise ValueError("DCT-I is not defined for size < 2")
    logical = {("dct", 1): 2 * (n - 1), ("dst", 1): 2 * (n + 1)}.get((kind, type), 2 * n)
    ends = {("dct", 1): (True, True), ("dct", 2): (True, False), ("dct", 3): (True, False),
            ("dst", 2): (False, True), ("dst", 3): (False, True)}.get((kind, type))
    if orthogonalize and ends and type in (1, 3):
        a = _edge_scale(a, *ends, math.sqrt(2))
    y = _R2R[kind, type](a)
    if orthogonalize and ends and type in (1, 2):
        y = _edge_scale(y, *ends, math.sqrt(0.5))
    if norm != "backward":
        f = 1 / logical if norm == "forward" else 1 / math.sqrt(logical)
        y = y * mx.array(f, dtype=mx.float32)
    return y


def _r2r(name, x, type, s, axes, norm, orthogonalize, one_d):
    norm = _check_norm(norm)
    if type not in (1, 2, 3, 4):
        raise ValueError(f"invalid transform type {type!r}")
    if not use_mlx(max(input_size(x), int(np.prod(np.abs(s))) if s is not None else 0)):
        xn = signal_np(x)
        if np.iscomplexobj(xn):  # scipy 1.18 drops ``orthogonalize`` for complex input
            f = getattr(_spfft, name)
            re, im = (f(p, type, s, axes, norm, orthogonalize=orthogonalize)
                      for p in (xn.real, xn.imag))
            return result_to_mlx(re + 1j * im)
        return _host(name, xn, type, s, axes, norm, orthogonalize=orthogonalize)
    a = to_mlx(x)
    if orthogonalize is None:
        orthogonalize = norm == "ortho"
    if one_d:
        s, axes = [_length(a, s, axes)], [axes]
    else:
        s, axes = _shape_axes(a, s, axes)
    kind = name.removeprefix("i")[:3]
    if name.startswith("i"):
        type, norm = _INVERSE_TYPE[type], _SWAP[norm]

    def run(p):
        for n, ax in zip(s, axes, strict=True):
            p = mx.moveaxis(_fit(p, n, ax), ax, -1)
            p = mx.moveaxis(_r2r_last(p, kind, type, norm, orthogonalize), -1, ax)
        return p

    if a.dtype == mx.complex64:  # linear: transform the two parts separately
        return run(mx.real(a)) + mx.array(1j) * run(mx.imag(a))
    return run(a)


def _make_r2r(name):
    if name.endswith("n"):
        def f(x, type=2, s=None, axes=None, norm=None, overwrite_x=False, workers=None,
              *, orthogonalize=None):
            return _r2r(name, x, type, s, axes, norm, orthogonalize, False)
    else:
        def f(x, type=2, n=None, axis=-1, norm=None, overwrite_x=False, workers=None,
              *, orthogonalize=None):
            return _r2r(name, x, type, n, axis, norm, orthogonalize, True)
    f.__name__ = f.__qualname__ = name
    f.__doc__ = f"scipy.fft.{name}: types 1-4, real or complex input."
    return f


dct, idct, dst, idst = map(_make_r2r, ("dct", "idct", "dst", "idst"))
dctn, idctn, dstn, idstn = map(_make_r2r, ("dctn", "idctn", "dstn", "idstn"))


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def fftfreq(n, d=1.0) -> mx.array:
    return result_to_mlx(np.fft.fftfreq(n, d))


def rfftfreq(n, d=1.0) -> mx.array:
    return result_to_mlx(np.fft.rfftfreq(n, d))


def _shift(x, axes, sign):
    a = x if isinstance(x, mx.array) else to_mlx(x)
    axes = range(a.ndim) if axes is None else ([axes] if np.isscalar(axes) else axes)
    for ax in axes:
        n = a.shape[ax]
        k = (n // 2 if sign > 0 else n - n // 2) % n if n else 0
        if k:
            parts = [_slice_axis(a, ax, n - k, None), _slice_axis(a, ax, n - k)]
            a = mx.concatenate(parts, axis=ax)
    return a


def fftshift(x, axes=None) -> mx.array:
    return _shift(x, axes, 1)


def ifftshift(x, axes=None) -> mx.array:
    return _shift(x, axes, -1)


def _fht(name, x, *args, **kwargs):
    if use_mlx(input_size(x)):
        capability_fallback(f"fft.{name}", "the fast Hankel transform")
    return _host(name, x, *args, **kwargs)


def fht(a, dln, mu, offset=0.0, bias=0.0):
    return _fht("fht", a, dln, mu, offset=offset, bias=bias)


def ifht(A, dln, mu, offset=0.0, bias=0.0):
    return _fht("ifht", A, dln, mu, offset=offset, bias=bias)
