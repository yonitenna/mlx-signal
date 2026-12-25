"""Signal tools beyond the original mlx-signal set, on the GPU through MLX ops.

2-D convolution, detrending, rank/median filters, Savitzky-Golay, Wiener,
chirp-z and zoom FFTs, Lomb-Scargle, 2-D analytic signals, separable filters
and the continuous wavelet transform. Everything mirrors scipy.signal (cwt and
the wavelets mirror cupyx.scipy.signal, because scipy removed them in 1.15).
"""

from __future__ import annotations

import functools
import itertools
import math
import warnings

import mlx.core as mx
import numpy as np

from . import _fft_core as _sfft
from ._array import check_strict, input_size, matmul, result_to_mlx, signal_np, to_mlx, to_numpy
from ._config import use_mlx
from ._fft import next_fast_len
from .convolution import _inputs_swap_needed, correlate, fftconvolve, oaconvolve

__all__ = [
    "CZT", "ZoomFFT", "convolve2d", "correlate2d", "cwt", "czt", "czt_points", "detrend",
    "hilbert2", "lombscargle", "medfilt", "medfilt2d", "morlet", "morlet2", "order_filter",
    "qmf", "ricker", "savgol_filter", "sepfir2d", "wiener", "zoom_fft",
]


def _axis(a, axis):
    if a.ndim == 0 or not -a.ndim <= axis < a.ndim:
        raise ValueError(f"axis {axis} is out of range for an input with {a.ndim} dimension(s)")
    return axis % a.ndim


def _take_pad(a, before, after, axis, mode):
    """Pad one axis with a NumPy pad mode, by gathering indices."""
    if not (before or after):
        return a
    idx = np.pad(np.arange(a.shape[axis]), (before, after), mode=mode)
    return mx.take(a, mx.array(idx.astype(np.int32)), axis=axis)


def _const_pad(a, widths, value=0.0):
    return mx.pad(a, widths, constant_values=mx.array(value).astype(a.dtype))


# ---------------------------------------------------------------------------
# 2-D convolution
# ---------------------------------------------------------------------------

#: up to this many kernel elements, direct GPU convolution beats padded 2-D FFTs
_DIRECT_2D_MAX = 1024


def _conv2_valid(a, k):
    """Valid-mode 2-D convolution; ``k`` fits inside ``a``."""
    if mx.complex64 in (a.dtype, k.dtype):
        if k.size > _DIRECT_2D_MAX:
            return fftconvolve(a, k, mode="valid")
        ar, ai = (mx.real(a), mx.imag(a)) if a.dtype == mx.complex64 else (a, None)
        kr, ki = (mx.real(k), mx.imag(k)) if k.dtype == mx.complex64 else (k, None)
        re, im = _conv2_valid(ar, kr), None
        if ai is not None and ki is not None:
            re = re - _conv2_valid(ai, ki)
            im = _conv2_valid(ar, ki) + _conv2_valid(ai, kr)
        else:
            im = _conv2_valid(ar, ki) if ai is None else _conv2_valid(ai, kr)
        return re + mx.array(1j) * im
    if k.size > _DIRECT_2D_MAX:
        return fftconvolve(a, k, mode="valid")
    out = mx.conv_general(a[None, :, :, None], k[None, :, :, None], flip=True)
    return out[0, :, :, 0]


_PAD_MODES = {"fill": None, "pad": None, "wrap": "wrap", "circular": "wrap",
              "symm": "symmetric", "symmetric": "symmetric"}


def _conv2d(name, in1, in2, mode, boundary, fillvalue):
    if mode not in ("full", "same", "valid"):
        raise ValueError("Acceptable mode flags are 'valid', 'same', or 'full'.")
    if boundary not in _PAD_MODES:
        raise ValueError("Acceptable boundary flags are 'fill', 'circular' (or 'wrap'), "
                         "and 'symmetric' (or 'symm').")
    shape1, shape2 = np.shape(in1), np.shape(in2)
    if not len(shape1) == len(shape2) == 2:
        raise ValueError(f"{name} inputs must both be 2-D arrays")
    if 0 in shape1 + shape2 or not use_mlx(math.prod(shape1) * min(math.prod(shape2), 64)):
        import scipy.signal as sps

        return result_to_mlx(getattr(sps, name)(
            signal_np(in1), signal_np(in2), mode=mode, boundary=boundary, fillvalue=fillvalue))
    a, k = to_mlx(in1), to_mlx(in2)
    corr = name == "correlate2d"
    swapped = _inputs_swap_needed(mode, a.shape, k.shape)
    if swapped:
        a, k = k, a
    if corr:
        k = k[::-1, ::-1]
        if k.dtype == mx.complex64:
            k = mx.conj(k)
    if mode != "valid":
        if np.iscomplexobj(fillvalue) and a.dtype != mx.complex64:
            a = a.astype(mx.complex64)
        pads = []
        for n in k.shape:
            if mode == "full":
                pads.append((n - 1, n - 1))
            else:  # the output is centered on in1; correlation centers the other way
                lo = n // 2 if not corr else (n - 1) // 2
                pads.append((lo, n - 1 - lo))
        if _PAD_MODES[boundary] is None:
            a = _const_pad(a, pads, fillvalue)
        else:
            for ax, (lo, hi) in enumerate(pads):
                a = _take_pad(a, lo, hi, ax, _PAD_MODES[boundary])
    out = _conv2_valid(a, k)
    return out[::-1, ::-1] if corr and swapped else out


def convolve2d(in1, in2, mode="full", boundary="fill", fillvalue=0):
    """Convolve two 2-D arrays, with fill, wrap or symmetric boundaries."""
    return _conv2d("convolve2d", in1, in2, mode, boundary, fillvalue)


def correlate2d(in1, in2, mode="full", boundary="fill", fillvalue=0):
    """Cross-correlate two 2-D arrays, with fill, wrap or symmetric boundaries."""
    return _conv2d("correlate2d", in1, in2, mode, boundary, fillvalue)


def sepfir2d(input, hrow, hcol):
    """Separable FIR filter with mirror-symmetric boundaries.

    ``hrow`` runs along the rows (last axis) and ``hcol`` along the columns.
    """
    a = to_mlx(input)
    taps = [to_mlx(hrow), to_mlx(hcol)]
    if a.ndim != 2 or any(h.ndim != 1 for h in taps):
        raise ValueError("input must be 2-D and the filters 1-D")
    if any(h.shape[0] % 2 != 1 for h in taps):
        raise ValueError("hrow and hcol must be odd length")
    for h, ax in zip(taps, (1, 0), strict=True):
        half = h.shape[0] // 2
        shape = (1, -1) if ax else (-1, 1)
        a = _conv2_valid(_take_pad(a, half, half, ax, "symmetric"), h.reshape(shape))
    return a


# ---------------------------------------------------------------------------
# detrend
# ---------------------------------------------------------------------------


def detrend(data, axis=-1, type="linear", bp=0, overwrite_data=False):
    """Remove a constant or piecewise linear trend along ``axis``."""
    if type not in ("linear", "l", "constant", "c"):
        raise ValueError("Trend type must be 'linear' or 'constant'.")
    if not use_mlx(input_size(data)):
        import scipy.signal as sps

        return result_to_mlx(sps.detrend(signal_np(data), axis=axis, type=type, bp=to_numpy(bp)))
    a = to_mlx(data)
    ax = _axis(a, axis)
    if type in ("constant", "c"):
        return a - mx.mean(a, axis=ax, keepdims=True)
    n = a.shape[ax]
    edges = np.unique(np.concatenate([[0, n], np.atleast_1d(to_numpy(bp)).astype(np.int64)]))
    if edges[-1] > n:
        raise ValueError("Breakpoints must be less than length of data along given axis.")
    a = mx.moveaxis(a, ax, -1)
    parts = []
    for lo, hi in itertools.pairwise(int(e) for e in edges):
        seg = a[..., lo:hi]
        seg = seg - mx.mean(seg, axis=-1, keepdims=True)
        if hi - lo > 1:
            # orthonormal centered ramp: well conditioned in float32 at any length
            t = np.arange(hi - lo) - (hi - lo - 1) / 2
            t = mx.array((t / np.sqrt(np.sum(t * t))).astype(np.float32))
            seg = seg - mx.sum(seg * t, axis=-1, keepdims=True) * t
        parts.append(seg)
    return mx.moveaxis(mx.concatenate(parts, axis=-1), -1, ax)


# ---------------------------------------------------------------------------
# rank filters
# ---------------------------------------------------------------------------

#: window samples sorted per launch, which bounds the memory a filter needs
_RANK_CHUNK = 1 << 26


def _rank_filter(a, offsets, pads, rank):
    """``rank``-th smallest of a[p + offsets] with zeros outside the array."""
    shape = a.shape
    padded = _const_pad(a, [(p, p) for p in pads])
    strides = np.cumprod([1, *padded.shape[:0:-1]])[::-1]
    flat = padded.reshape(-1)
    base = np.zeros((1,) * a.ndim, np.int64)
    for i, (n, s) in enumerate(zip(shape, strides, strict=True)):
        base = base + (np.arange(n) * s).reshape([-1 if j == i else 1 for j in range(a.ndim)])
    base = base.reshape(-1)
    rel = mx.array((offsets @ strides).astype(np.int32))
    step = max(1, _RANK_CHUNK // len(offsets))
    out = []
    for i in range(0, base.size, step):
        idx = mx.array(base[i : i + step].astype(np.int32))
        part = mx.sort(flat[idx[:, None] + rel], axis=-1)[:, rank]
        if base.size > step:
            mx.eval(part)  # release each chunk's windows before the next
        out.append(part)
    return mx.concatenate(out).reshape(shape)


def _real_only(a, name):
    if a.dtype == mx.complex64:
        raise ValueError(f"dtype=complex64 is not supported by {name}")
    return a


def order_filter(a, domain, rank):
    """N-d order filter: the ``rank``-th smallest value under ``domain``.

    scipy 1.18 ignores gaps in a 1-D ``domain``; this function honors them.
    """
    dom = to_numpy(domain) != 0
    if any(d % 2 != 1 for d in dom.shape):
        raise ValueError("Each dimension of domain argument should have an odd number of elements.")
    offsets = np.argwhere(dom)
    if np.ndim(a) != dom.ndim or not len(offsets) or not -len(offsets) <= rank < len(offsets) or (
        not use_mlx(input_size(a) * len(offsets))
    ):
        import scipy.signal as sps

        x, d = signal_np(a), to_numpy(domain)
        if x.ndim == d.ndim == 1:  # scipy's 1-D path ignores gaps in the domain
            return result_to_mlx(sps.order_filter(x[:, None], d[:, None], rank)[:, 0])
        return result_to_mlx(sps.order_filter(x, d, rank))
    x = _real_only(to_mlx(a), "order_filter")
    if x.size == 0:
        return x
    return _rank_filter(x, offsets, [d // 2 for d in dom.shape], rank % len(offsets))


def medfilt(volume, kernel_size=None):
    """N-d median filter with zero padding."""
    x = _real_only(to_mlx(volume), "medfilt")
    if x.ndim == 0:
        x = x.reshape(1)
    size = np.asarray(3 if kernel_size is None else to_numpy(kernel_size))
    size = [int(k) for k in (np.repeat(size, x.ndim) if size.ndim == 0 else size)]
    if len(size) != x.ndim:
        raise ValueError("kernel_size must be a scalar or have one entry per dimension")
    if any(k % 2 != 1 for k in size):
        raise ValueError("Each element of kernel_size should be odd.")
    if any(k > s for k, s in zip(size, x.shape, strict=True)):
        warnings.warn("kernel_size exceeds volume extent: the volume will be zero-padded.",
                      stacklevel=2)
    if x.size == 0:
        return x
    if not use_mlx(x.size * math.prod(size)):
        import scipy.signal as sps

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # already warned above
            return result_to_mlx(sps.medfilt(signal_np(volume), size))
    offsets = np.indices(size).reshape(len(size), -1).T
    return _rank_filter(x, offsets, [k // 2 for k in size], len(offsets) // 2)


def medfilt2d(input, kernel_size=3):
    """Median filter of a 2-D array."""
    if np.ndim(input) != 2:
        raise ValueError("medfilt2d input must be a 2-D array")
    return medfilt(input, kernel_size)


def wiener(im, mysize=None, noise=None):
    """Wiener filter with a local ``mysize`` window."""
    x = _real_only(to_mlx(im), "wiener")
    size = [3] * x.ndim if mysize is None else to_numpy(mysize)
    size = [int(size)] * x.ndim if np.ndim(size) == 0 else [int(s) for s in size]
    if not use_mlx(x.size):
        import scipy.signal as sps

        with np.errstate(divide="ignore", invalid="ignore"):
            return result_to_mlx(sps.wiener(signal_np(im), size, noise))
    box, count = mx.ones(size), float(math.prod(size))
    mean = correlate(x, box, "same") / count
    var = correlate(x * x, box, "same") / count - mean * mean
    noise = mx.mean(var) if noise is None else mx.array(noise)
    return mx.where(var < noise, mean, mean + (x - mean) * (1 - noise / var))


# ---------------------------------------------------------------------------
# Savitzky-Golay
# ---------------------------------------------------------------------------


def savgol_filter(x, window_length, polyorder, deriv=0, delta=1.0, axis=-1, mode="interp",
                  cval=0.0):
    """Savitzky-Golay smoothing or differentiation along ``axis``."""
    if mode not in ("mirror", "constant", "nearest", "interp", "wrap"):
        raise ValueError("mode must be 'mirror', 'constant', 'nearest' 'wrap' or 'interp'.")
    import scipy.signal as sps

    if not use_mlx(input_size(x)):
        return result_to_mlx(sps.savgol_filter(
            signal_np(x), window_length, polyorder, deriv, delta, axis, mode, cval))
    a = to_mlx(x)
    ax = _axis(a, axis)
    coeffs = sps.savgol_coeffs(window_length, polyorder, deriv=deriv, delta=delta)
    w = int(window_length)
    if mode == "interp" and w > a.shape[ax]:
        raise ValueError("If mode is 'interp', window_length must be less than or equal to the "
                         "size of x.")
    a = mx.moveaxis(a, ax, -1)
    n = a.shape[-1]
    lo, hi = w - 1 - w // 2, w // 2  # ndimage.convolve1d's centering for even windows
    if mode in ("interp", "constant"):
        pad = [(0, 0)] * (a.ndim - 1) + [(lo, hi)]
        p = _const_pad(a, pad, cval if mode == "constant" else 0.0)
    else:
        p = _take_pad(a, lo, hi, a.ndim - 1,
                      {"mirror": "reflect", "nearest": "edge", "wrap": "wrap"}[mode])
    taps = mx.array(coeffs.astype(np.float32)).reshape((1,) * (a.ndim - 1) + (w,))
    y = oaconvolve(p, taps, mode="valid", axes=[a.ndim - 1])
    half = w // 2
    if mode == "interp" and half:
        # least-squares polynomial through the first/last window, as one matrix
        t = (np.arange(w) - (w - 1) / 2) / max(1.0, (w - 1) / 2)
        scale = max(1.0, (w - 1) / 2) * delta
        fit = np.linalg.pinv(np.vander(t, polyorder + 1))
        rows = [np.polyder(np.poly1d(fit[:, j]), deriv)(t) if deriv else np.polyval(fit[:, j], t)
                for j in range(w)]
        m = np.stack(rows, axis=1) / scale**deriv
        head = matmul(a[..., :w], mx.array(m[:half].T.astype(np.float32)))
        tail = matmul(a[..., n - w :], mx.array(m[w - half :].T.astype(np.float32)))
        if n - half > half:
            y = mx.concatenate([head, y[..., half : n - half], tail], axis=-1)
        else:  # window spans the signal; scipy lets the right edge win
            y = mx.concatenate([head, y[..., half:]], axis=-1)[..., : n - half]
            y = mx.concatenate([y, tail], axis=-1)
    return mx.moveaxis(y, -1, ax)


# ---------------------------------------------------------------------------
# 2-D analytic signal
# ---------------------------------------------------------------------------


def hilbert2(x, N=None, axes=(-2, -1)):
    """2-D analytic signal."""
    if not hasattr(x, "ndim"):
        x = np.asarray(x)
    if x.ndim < 2 or len(axes) != 2 or not use_mlx(input_size(x)):
        import scipy.signal as sps

        kw = {} if tuple(axes) == (-2, -1) else {"axes": axes}  # axes: scipy >= 1.16
        return result_to_mlx(sps.hilbert2(signal_np(x), N, **kw))
    a = to_mlx(x)
    if a.dtype == mx.complex64:
        raise ValueError("x must be real.")
    ax = [_axis(a, v) for v in axes]
    if ax[0] == ax[1]:
        raise ValueError("axes must contain 2 distinct axes")
    N = [a.shape[v] for v in ax] if N is None else [N, N] if np.ndim(N) == 0 else list(N)
    if len(N) != 2 or any(n <= 0 for n in N):
        raise ValueError("When given as a tuple, N must hold exactly two positive integers")
    for n, v in zip(N, ax, strict=True):
        a = _sfft.fft(a, n=n, axis=v)
        w = np.zeros(n, np.float32)
        w[0], w[1 : (n + 1) // 2] = 1, 2
        a = a * mx.array(w).reshape([-1 if i == v else 1 for i in range(a.ndim)])
    for n, v in zip(N, ax, strict=True):
        a = _sfft.ifft(a, n=n, axis=v)
    return a


# ---------------------------------------------------------------------------
# chirp z-transform
# ---------------------------------------------------------------------------


class _Chirp:
    """Bluestein convolution with chirps computed by scipy in float64."""

    def _setup(self, ref):
        self.m, self.n, self.w, self.a = ref.m, ref.n, ref.w, ref.a
        self._ref = ref
        self._nfft = next_fast_len(self.n + self.m - 1)
        k = np.fft.ifft(ref._Fwk2)[: self.n + self.m - 1]
        with np.errstate(over="ignore", invalid="ignore"):
            self._pre = mx.array(np.asarray(ref._Awk2).astype(np.complex64))
            self._post = mx.array(np.asarray(ref._wk2).astype(np.complex64))
            self._kernel = mx.array(np.fft.fft(k, self._nfft).astype(np.complex64))
        # off the unit circle the chirps span a huge range that float32 loses
        mags = np.abs(np.concatenate([ref._Awk2, ref._wk2]))
        self._unit = bool(np.all(np.isfinite(mags)) and mags.max() < 4 * mags.min())

    def __call__(self, x, *, axis=-1):
        if np.shape(x)[axis] != self.n:
            raise ValueError(f"CZT defined for length {self.n}, not {np.shape(x)[axis]}")
        if not self._unit or not use_mlx(input_size(x)):
            return result_to_mlx(self._ref(signal_np(x), axis=axis))
        a = mx.moveaxis(to_mlx(x), axis, -1) * self._pre
        y = _sfft.ifft(_sfft.fft(a, n=self._nfft, axis=-1) * self._kernel, axis=-1)
        return mx.moveaxis(y[..., self.n - 1 : self.n + self.m - 1] * self._post, -1, axis)

    def points(self):
        """The z-plane points of the transform (float64 NumPy)."""
        return self._ref.points()


class CZT(_Chirp):
    """Callable chirp z-transform (scipy.signal.CZT).

    Spiral contours (``|w| != 1`` or ``|a| != 1`` by a wide margin) exceed
    float32 range and are evaluated by scipy in float64.
    """

    def __init__(self, n, m=None, w=None, a=1 + 0j):
        import scipy.signal as sps

        self._setup(sps.CZT(n, m, w, a))


class ZoomFFT(_Chirp):
    """Callable zoom FFT (scipy.signal.ZoomFFT)."""

    def __init__(self, n, fn, m=None, *, fs=2, endpoint=False):
        import scipy.signal as sps

        ref = sps.ZoomFFT(n, to_numpy(fn), m, fs=fs, endpoint=endpoint)
        self.f1, self.f2, self.fs = ref.f1, ref.f2, ref.fs
        self._setup(ref)


# building the chirps costs more than applying them
_czt_plan = functools.lru_cache(maxsize=16)(CZT)
_zoom_plan = functools.lru_cache(maxsize=16)(ZoomFFT)


def czt(x, m=None, w=None, a=1 + 0j, *, axis=-1):
    """Chirp z-transform along ``axis``."""
    w, a = (v.item() if isinstance(v, np.ndarray | mx.array) else v for v in (w, a))
    return _czt_plan(np.shape(x)[axis], m=m, w=w, a=a)(x, axis=axis)


def zoom_fft(x, fn, m=None, *, fs=2, endpoint=False, axis=-1):
    """DFT of ``x`` at ``m`` points over the frequency range ``fn`` only."""
    fn = to_numpy(fn)
    fn = float(fn) if np.ndim(fn) == 0 else tuple(np.asarray(fn, np.float64).tolist())
    return _zoom_plan(np.shape(x)[axis], fn, m=m, fs=fs, endpoint=endpoint)(x, axis=axis)


def czt_points(m, w=None, a=1 + 0j):
    """Z-plane points of a chirp z-transform (float64 NumPy)."""
    import scipy.signal as sps

    return sps.czt_points(m, w, a)


# ---------------------------------------------------------------------------
# Lomb-Scargle
# ---------------------------------------------------------------------------


def _split12(v, count):
    """float64 values as ``count`` float32 parts of at most 12 significant bits.

    Products of two parts are exact in float32, which is what lets the GPU
    reduce ``freq * time`` modulo one cycle without float64.
    """
    v = np.asarray(v, np.float64)
    parts = []
    for _ in range(count):
        m, e = np.frexp(v)
        p = np.ldexp(np.round(m * 4096), e - 12)
        parts.append(p)
        v = v - p
    return parts


def _phase_kernel(fp, xp, cols, harmonics):
    """cos/sin sums over samples of 2*pi*frac(f * x), for one chunk of f."""
    total, count = 0.0, len(xp)
    for i, j in itertools.product(range(count), repeat=2):
        if i + j < count:  # later products are below float32 resolution
            p = fp[i][:, None] * xp[j][None, :]
            total = total + (p - mx.round(p))
    th = 2 * np.pi * (total - mx.round(total))
    c, s = mx.cos(th), mx.sin(th)
    out = [matmul(c, cols), matmul(s, cols)]
    if harmonics:
        out += [matmul(c * c - s * s, cols), matmul(c * s, cols)]
    return mx.stack(out)


_phase_kernel_fused = mx.compile(_phase_kernel)


def _phase_sums(x, fcyc, cols, harmonics):
    """Exact-phase sums, float64 array (2 or 4, freqs, columns).

    Rows: sum(cos*col), sum(sin*col), sum(cos2*col), sum(sin*cos*col).
    """
    cycles = max(1.0, float(np.abs(x).max() * np.abs(fcyc).max()))
    count = min(5, math.ceil((math.log2(cycles) + 26) / 12))
    cols = mx.array(cols)
    xp = [mx.array(p.astype(np.float32)) for p in _split12(x, count)]
    fp = [mx.array(p.astype(np.float32)) for p in _split12(fcyc, count)]
    step = max(1, (1 << 24) // x.size)
    out = []
    for i in range(0, fcyc.size, step):
        part = _phase_kernel_fused([p[i : i + step] for p in fp], xp, cols, harmonics)
        mx.eval(part)
        out.append(np.array(part).astype(np.float64))
    return np.concatenate(out, axis=1)


def _lomb_sums_host(x, y, w, freqs):
    out = np.empty((6, freqs.size))
    wy = w * y
    for i in range(0, freqs.size, 256):
        th = freqs[i : i + 256, None] * x
        c, s = np.cos(th), np.sin(th)
        out[:, i : i + 256] = c @ w, c @ wy, s @ w, s @ wy, (c * c - s * s) @ w, (c * s) @ w
    return out


def _lomb_sums_gpu(x, y, w, freqs):
    if freqs.size == 0:
        return np.empty((6, 0))
    yscale = float(np.abs(y).max()) or 1.0
    cols = np.stack([w * x.size, w * y * x.size / yscale], 1).astype(np.float32)
    c, s, c2, cs = _phase_sums(x, freqs / (2 * np.pi), cols, True) / x.size
    return np.stack([c[:, 0], c[:, 1] * yscale, s[:, 0], s[:, 1] * yscale, c2[:, 0], cs[:, 0]])


def lombscargle(x, y, freqs, precenter=False, normalize=False, *, weights=None,
                floating_mean=False):
    """Generalized Lomb-Scargle periodogram (scipy.signal.lombscargle).

    The phases are reduced exactly, so long time bases and high frequencies
    keep float32 accuracy.
    """
    for v in (x, y, freqs, weights):
        check_strict(v)
    x, y, freqs = (np.asarray(to_numpy(v), np.float64) for v in (x, y, freqs))
    w = np.ones_like(y) if weights is None else np.asarray(to_numpy(weights), np.float64)
    if not (x.ndim == 1 and x.size > 0 and x.shape == y.shape == w.shape):
        raise ValueError("Parameters x, y, weights must be 1-D arrays of equal non-zero length!")
    if not (freqs.ndim == 1 and freqs.size > 0):
        raise ValueError("Parameter freqs must be a 1-D array of non-zero length!")
    if not (np.all(w >= 0) and np.sum(w) > 0):
        raise ValueError("Parameter weights must have only non-negative entries which sum to a "
                         "positive value!")
    if isinstance(normalize, bool | np.bool_):
        normalize = "normalize" if normalize else "power"
    if normalize not in ("power", "normalize", "amplitude"):
        raise ValueError("Normalize must be: False (or 'power'), True (or 'normalize'), or "
                         "'amplitude'.")
    if precenter:
        y = y - y.mean()
    w = w / w.sum()

    # Sums over time run on the GPU; the 2x2 algebra per frequency runs in
    # float64 on the host. Frequencies with under two cycles in the data make
    # that algebra ill-conditioned, so their few sums also stay in float64.
    sums = np.empty((6, freqs.size))
    host = np.ones(freqs.size, bool)
    if use_mlx(x.size * freqs.size):
        host = np.abs(freqs) * np.ptp(x) < 4 * np.pi
        sums[:, ~host] = _lomb_sums_gpu(x, y, w, freqs[~host])
    sums[:, host] = _lomb_sums_host(x, y, w, freqs[host])
    C, YC, S, YS, C2, CS = sums

    CC = (1 + C2) / 2
    SS = 1 - CC
    Y = float(w @ y)
    if floating_mean:
        CC, SS, CS = CC - C * C, SS - S * S, CS - C * S
        YC, YS = YC - Y * C, YS - Y * S
    tau = 0.5 * np.arctan2(2 * CS, CC - SS)
    ct, st = np.cos(tau), np.sin(tau)
    # rotate the sums by tau instead of a second pass over the samples
    YCt, YSt = YC * ct + YS * st, YS * ct - YC * st
    CCt = CC * ct**2 + 2 * CS * ct * st + SS * st**2
    SSt = CC * st**2 - 2 * CS * ct * st + SS * ct**2
    eps = np.finfo(np.float64).epsneg
    # scipy squeezes: a single frequency gives a 0-d result
    a, b = YCt / np.maximum(CCt, eps), YSt / np.maximum(SSt, eps)
    if normalize == "amplitude":
        return result_to_mlx(np.squeeze((a + 1j * b) * np.exp(1j * tau)))
    p = 2 * (a * YCt + b * YSt)
    if normalize == "power":
        p = p * x.size / 4
    else:
        p = p * 0.5 / (float(w @ (y * y)) - (Y * Y if floating_mean else 0.0))
    return result_to_mlx(np.squeeze(p))


# ---------------------------------------------------------------------------
# wavelets (removed from scipy in 1.15, still in cupyx.scipy.signal)
# ---------------------------------------------------------------------------


def morlet(M, w=5.0, s=1.0, complete=True):
    """Complex Morlet wavelet sampled from -2*pi*s to 2*pi*s."""
    x = np.linspace(-s * 2 * np.pi, s * 2 * np.pi, M)
    out = np.exp(1j * w * x)
    if complete:
        out -= np.exp(-0.5 * w**2)
    return result_to_mlx(out * np.exp(-0.5 * x**2) * np.pi**-0.25)


def morlet2(M, s, w=5):
    """Complex Morlet wavelet of width ``s``, for use with :func:`cwt`."""
    x = (np.arange(M) - (M - 1.0) / 2) / s
    return result_to_mlx(
        np.sqrt(1 / s) * np.exp(1j * w * x) * np.exp(-0.5 * x**2) * np.pi**-0.25)


def ricker(points, a):
    """Ricker ("Mexican hat") wavelet."""
    xsq = (np.arange(points) - (points - 1.0) / 2) ** 2
    amp = 2 / (np.sqrt(3 * a) * np.pi**0.25)
    return result_to_mlx(amp * (1 - xsq / a**2) * np.exp(-xsq / (2 * a**2)))


def qmf(hk):
    """High-pass quadrature mirror filter from a low-pass filter."""
    h = to_mlx(hk)
    sign = mx.array(np.where(np.arange(h.shape[0]) % 2, -1.0, 1.0).astype(np.float32))
    return h[::-1] * sign


def cwt(data, wavelet, widths, **kwargs):
    """Continuous wavelet transform, shape ``(len(widths), len(data))``.

    ``wavelet(length, width, **kwargs)`` may return NumPy or MLX arrays. All
    widths are transformed in one batch.
    """
    a = to_mlx(data)
    if a.ndim != 1:
        raise ValueError("data must be 1-D")
    n = a.shape[0]
    rows = []
    for width in to_numpy(widths):
        size = int(min(10 * width, n))
        rows.append(np.conj(to_numpy(wavelet(size, width, **kwargs)))[::-1])
    if not rows:
        return mx.zeros((0, n))
    longest = max(r.size for r in rows)
    # offset every wavelet so that all 'same' windows start at one shared sample
    dtype = np.complex64 if any(np.iscomplexobj(r) for r in rows) else np.float32
    bank = np.zeros((len(rows), longest), dtype)
    start = (longest - 1) // 2
    for i, r in enumerate(rows):
        off = start - (r.size - 1) // 2
        bank[i, off : off + r.size] = r
    out = fftconvolve(a[None, :], mx.array(bank), mode="full", axes=[1])
    return out[:, start : start + n]


