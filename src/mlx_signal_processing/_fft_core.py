"""Safe FFT wrappers working around broken Metal FFT lengths in MLX 0.32.

Empirically (M4 Max, macOS 26.2, mlx 0.32.0), the Metal FFT backend has two
distinct failure modes for large 1-D transform lengths:

- lengths in (2^19, 2^21] other than 2^20, and exactly 2^22, fail to load
  their four-step sub-kernels and raise
  ("Unable to load function four_step_mem_...");
- every other length above 2^20 runs but returns silently incorrect values
  (relative error ~1.0 versus a float64 reference).

Separately, arrays that are not contiguous along the transform axis can return
wrong values at any length; see ``_last_axis``.

Lengths at or below 2^19, and exactly 2^20, are verified accurate (~1e-6
relative, forward and inverse). These wrappers therefore trust the GPU only in
that verified region and route every other length through the MLX CPU stream:
same lazy graph, same unified memory, correct results — just slower for that
one op. Higher-level code additionally avoids big single FFTs where an
algorithm choice can (fftconvolve switches to blocked overlap-add), which
keeps long-signal filtering on the GPU.

If a future MLX release fixes the Metal FFT, relaxing ``metal_fft_broken`` is
the only change needed to reclaim full GPU performance.
"""

from __future__ import annotations

import mlx.core as mx

_SAFE_MAX = 1 << 19
_SAFE_EXACT = 1 << 20


def metal_fft_broken(n: int) -> bool:
    """True if MLX's Metal FFT cannot be *trusted* for a length-``n`` transform."""
    if not mx.metal.is_available():
        return False
    n = int(n)
    return not (n <= _SAFE_MAX or n == _SAFE_EXACT)


def _kw(n: int) -> dict:
    return {"stream": mx.cpu} if metal_fft_broken(int(n)) else {}


def _one_point(a: mx.array, axis: int) -> mx.array:
    """First element along ``axis`` (zero if the axis is empty), length-1 axis kept."""
    ax = axis % a.ndim
    if a.shape[ax] >= 1:
        sl = [slice(None)] * a.ndim
        sl[ax] = slice(0, 1)
        return a[tuple(sl)]
    shape = tuple(1 if i == ax else d for i, d in enumerate(a.shape))
    return mx.zeros(shape, dtype=a.dtype)


def _last_axis(fn, a, n, length, axis, keep=None):
    """Run a 1-D transform on contiguous data along the last axis.

    MLX 0.33's Metal FFT reads other layouts through a strided path that
    returns wrong values, without an error, at scattered lengths (866, 915,
    1016, 1154, 1270, ...) once there are two or more signals. Cropping to
    ``n`` creates such a layout too, so it happens here: ``keep`` input samples.
    """
    if not mx.metal.is_available():
        return fn(a, n=n, axis=axis)
    keep = length if keep is None else keep
    if a.shape[axis] > keep:
        crop = [slice(None)] * a.ndim
        crop[axis] = slice(0, keep)
        a = a[tuple(crop)]
    if axis % a.ndim == a.ndim - 1:
        return fn(mx.contiguous(a), n=n, axis=-1, **_kw(length))
    out = fn(mx.contiguous(mx.moveaxis(a, axis, -1)), n=n, axis=-1, **_kw(length))
    return mx.moveaxis(out, -1, axis)


def rfft(a, n=None, axis=-1):
    length = int(a.shape[axis] if n is None else n)
    if length == 1:  # MLX's Metal length-1 batched rfft returns garbage
        return _one_point(a, axis).astype(mx.complex64)
    if metal_fft_broken(length):
        from . import _fourstep

        out = _fourstep.rfft_large(a, length, axis)
        if out is not None:
            return out
    return _last_axis(mx.fft.rfft, a, n, length, axis)


def irfft(a, n=None, axis=-1):
    length = int(2 * (a.shape[axis] - 1) if n is None else n)
    if length == 1:  # irfft to one sample is the real part of bin 0
        return mx.real(_one_point(a, axis)).astype(mx.float32)
    if metal_fft_broken(length):
        from . import _fourstep

        out = _fourstep.irfft_large(a, length, axis)
        if out is not None:
            return out
    return _last_axis(mx.fft.irfft, a, length, length, axis, length // 2 + 1)


def fft(a, n=None, axis=-1):
    length = int(a.shape[axis] if n is None else n)
    if length == 1:  # a one-point DFT is the identity
        return _one_point(a, axis).astype(mx.complex64)
    if metal_fft_broken(length):
        from . import _fourstep

        out = _fourstep.fft_large(a, length, axis)
        if out is not None:
            return out
    return _last_axis(mx.fft.fft, a, n, length, axis)


def ifft(a, n=None, axis=-1):
    length = int(a.shape[axis] if n is None else n)
    if length == 1:  # a one-point inverse DFT is the identity
        return _one_point(a, axis).astype(mx.complex64)
    if metal_fft_broken(length):
        from . import _fourstep

        out = _fourstep.ifft_large(a, length, axis)
        if out is not None:
            return out
    return _last_axis(mx.fft.ifft, a, n, length, axis)


def _axes(a, s, axes):
    """(axis, length) pairs with numpy's defaults for ``s`` and ``axes``."""
    if axes is None:
        axes = range(a.ndim) if s is None else range(a.ndim - len(s), a.ndim)
    axes = list(axes)
    return list(zip(axes, [a.shape[ax] for ax in axes] if s is None else s, strict=True))


# N-d transforms run one axis at a time, so every length gets the 1-D guards.
def rfftn(a, s=None, axes=None):
    *rest, (axis, n) = _axes(a, s, axes)
    a = rfft(a, n, axis)
    for axis, n in reversed(rest):
        a = fft(a, n, axis)
    return a


def irfftn(a, s=None, axes=None):
    pairs = _axes(a, s, axes)
    if s is None:
        pairs[-1] = (pairs[-1][0], 2 * (pairs[-1][1] - 1))
    for axis, n in pairs[:-1]:
        a = ifft(a, n, axis)
    return irfft(a, pairs[-1][1], pairs[-1][0])


def fftn(a, s=None, axes=None):
    for axis, n in reversed(_axes(a, s, axes)):
        a = fft(a, n, axis)
    return a


def ifftn(a, s=None, axes=None):
    for axis, n in reversed(_axes(a, s, axes)):
        a = ifft(a, n, axis)
    return a
