"""Peak finding: GPU local-maxima prefilter + prominence scan, host refinement.

The prominence stage — scipy's dominant cost in ``find_peaks(prominence=...)``
(75% of its runtime: a sequential Cython walk from every peak) — runs on the
GPU through a per-peak two-level block-skip Metal kernel (``_peaks_metal``)
for float32 sources, bit-identical to scipy. The remaining index logic
(plateau resolution, distance/width filtering) is bandwidth-bound bookkeeping
and runs vectorized on the host, matching scipy.signal results exactly.

Unlike the rest of the library, peak indices and properties are returned as
NumPy arrays: they are host-side metadata (indices into your signal), not GPU
tensors. Routing here is quiet by design (no capability fallbacks): scipy is
the reference implementation and always available, the GPU path is an exact
accelerator for the case that dominates in practice.
"""

from __future__ import annotations

import math
import warnings

import mlx.core as mx
import numpy as np

from ._array import to_numpy
from ._config import use_mlx

__all__ = ["argrelextrema", "argrelmax", "argrelmin", "find_peaks", "peak_prominences",
           "peak_widths"]


def _as_1d_f64(x) -> np.ndarray:
    arr = np.asarray(to_numpy(x), order="C", dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError("`x` must be a 1-D array")
    return arr


def _local_maxima(x: np.ndarray):
    """Exact scipy `_local_maxima_1d` semantics, vectorized on the host.

    A maximum is a sample (or plateau) with a strict rise before and a strict
    fall after; plateaus report their midpoint plus left/right edges.
    """
    if x.size < 3:
        e = np.array([], dtype=np.intp)
        return e, e, e
    left, right = x[:-1], x[1:]
    unordered = np.isnan(left) | np.isnan(right)
    d = np.where(
        unordered, 2, np.where(right > left, 1, np.where(right < left, -1, 0))
    ).astype(np.int8)
    nz = np.nonzero(d)[0]
    if nz.size < 2:
        e = np.array([], dtype=np.intp)
        return e, e, e
    s = d[nz]
    trans = np.nonzero((s[:-1] == 1) & (s[1:] == -1))[0]
    left_edges = (nz[trans] + 1).astype(np.intp)
    right_edges = nz[trans + 1].astype(np.intp)
    midpoints = (left_edges + right_edges) // 2
    return midpoints, left_edges, right_edges


def _apply_keep(
    peaks: np.ndarray, properties: dict[str, np.ndarray], keep: np.ndarray
) -> tuple[np.ndarray, dict[str, np.ndarray], bool]:
    """Filter ``peaks`` and ``properties`` by boolean mask ``keep``.

    Packing surviving indices once with ``np.flatnonzero`` avoids repeated
    branch-mispredicted boolean-mask scans across every property array.
    Returns ``(peaks, properties, modified)``.
    """
    if keep.all():
        return peaks, properties, False
    idx = np.flatnonzero(keep)
    return peaks[idx], {key: array[idx] for key, array in properties.items()}, True


def _unpack_condition_args(interval, x, peaks):
    try:
        imin, imax = interval
    except (TypeError, ValueError):
        imin, imax = (interval, None)
    if isinstance(imin, np.ndarray):
        if imin.size != x.size:
            raise ValueError("array size of lower interval border must match x")
        imin = imin[peaks]
    if isinstance(imax, np.ndarray):
        if imax.size != x.size:
            raise ValueError("array size of upper interval border must match x")
        imax = imax[peaks]
    return imin, imax


def _select_by_property(peak_properties, pmin, pmax):
    keep = np.ones(peak_properties.size, dtype=bool)
    if pmin is not None:
        keep &= pmin <= peak_properties
    if pmax is not None:
        keep &= peak_properties <= pmax
    return keep


def _select_by_peak_threshold(x, peaks, tmin, tmax):
    stacked_thresholds = np.vstack([x[peaks] - x[peaks - 1], x[peaks] - x[peaks + 1]])
    keep = np.ones(peaks.size, dtype=bool)
    if tmin is not None:
        keep &= tmin <= np.min(stacked_thresholds, axis=0)
    if tmax is not None:
        keep &= np.max(stacked_thresholds, axis=0) <= tmax
    return keep, stacked_thresholds[0], stacked_thresholds[1]


def _select_by_peak_distance(peaks, priority, distance):
    """Greedy highest-priority-first suppression (scipy's exact semantics).

    The loop is inherently sequential (each survival depends on every
    higher-priority decision within range), so it belongs on the CPU —
    compiled. scipy ships this exact loop as Cython; delegate to it when
    importable (the pure-Python port below, written from that loop, is ~7x
    slower at 200k peaks and seconds at millions). Both use np.argsort on the
    same priority array, so tie ordering is identical on either route.
    """
    try:
        from scipy.signal._peak_finding_utils import (
            _select_by_peak_distance as _cy_select,
        )
    except ImportError:  # pragma: no cover - future scipy reorganizations
        _cy_select = None
    if _cy_select is not None:
        return np.asarray(
            _cy_select(
                np.ascontiguousarray(peaks, dtype=np.intp),
                np.ascontiguousarray(priority, dtype=np.float64),
                float(distance),
            ),
            dtype=bool,
        )

    # fallback-only divergence: a non-finite distance follows scipy's C cast
    # on the Cython route (NaN keeps everything) but raises in math.ceil here;
    # every finite distance produces identical keep masks on both routes
    peaks_size = peaks.shape[0]
    distance_ = math.ceil(distance)
    keep = np.ones(peaks_size, dtype=bool)
    priority_to_position = np.argsort(priority)
    for i in range(peaks_size - 1, -1, -1):
        j = priority_to_position[i]
        if not keep[j]:
            continue
        k = j - 1
        while 0 <= k and peaks[j] - peaks[k] < distance_:
            keep[k] = False
            k -= 1
        k = j + 1
        while k < peaks_size and peaks[k] - peaks[j] < distance_:
            keep[k] = False
            k += 1
    return keep


def _f32_source(x):
    """The 1-D float32 array behind ``x`` when the GPU exactness precondition
    holds (float32 values embed exactly in the float64 scipy computes with),
    else None."""
    if isinstance(x, mx.array) and x.dtype == mx.float32 and x.ndim == 1:
        return x
    if isinstance(x, np.ndarray) and x.dtype == np.float32 and x.ndim == 1:
        return x
    return None


def _has_f32_denormals(x64: np.ndarray) -> bool:
    """Whether an exactly embedded float32 signal contains a denormal value.

    Metal flushes float32 denormals during comparison, so these rare signals
    retain scipy's CPU path.  Scan in chunks to keep temporaries cache-sized.
    """
    tiny = np.finfo(np.float32).tiny
    step = 1 << 21
    for start in range(0, x64.size, step):
        a = np.abs(x64[start : start + step])
        if bool(np.any((a > 0) & (a < tiny))):
            return True
    return False


def _peaks_as_intp(peaks):
    """scipy's peaks canonicalization: same casts, same errors."""
    peaks = np.asarray(peaks)
    if peaks.size == 0:
        peaks = np.array([], dtype=np.intp)
    try:
        peaks = peaks.astype(np.intp, casting="safe")
    except TypeError as e:
        raise TypeError("cannot safely cast `peaks` to dtype('intp')") from e
    if peaks.ndim != 1:
        raise ValueError("`peaks` must be a 1-D array")
    return peaks


def _to_f32_mlx(f32_src) -> mx.array:
    """Convert a 1-D float32 NumPy/MLX source to a contiguous float32 MLX array."""
    if isinstance(f32_src, mx.array):
        return f32_src
    # A reversed float32 view (including a 1-element view) is ordinary NumPy;
    # mx.array refuses negative-stride DLPack exports, so copy those first.
    src = f32_src.copy() if any(s < 0 for s in f32_src.strides) else f32_src
    return mx.array(np.ascontiguousarray(src))


def _prominences(
    x64,
    f32_src,
    peaks,
    wlen,
    *,
    x32_verified: mx.array | None = None,
    peaks_u32: mx.array | None = None,
):
    """(prominences, left_bases, right_bases), scipy-exact on every route.

    GPU route (float32 source, no wlen, Metal, above the size threshold): the
    kernel finds base indices with float32 comparisons — each predicate
    decides identically to scipy's float64 walk because f32 embeds exactly in
    f64 — and the prominences are one vectorized float64 subtraction, so the
    triple bit-matches scipy. Everything else delegates to scipy. The
    zero-prominence warning carries the same class and message on both
    routes; only its frame attribution differs (the GPU route warns from the
    caller's frame like scipy-direct, the delegation from this module).
    """
    import scipy.signal as sps

    from . import _peaks_metal

    if (
        (f32_src is None and x32_verified is None)
        or wlen is not None
        or not mx.metal.is_available()
        or not use_mlx(x64.size)
        or x64.size >= _peaks_metal.MAX_N
    ):
        return sps.peak_prominences(x64, peaks, wlen=wlen)

    if x32_verified is not None:
        x32 = x32_verified
    else:
        # Metal compares denormals as zero (measured: 1e-40 == 0.0 is true
        # on-GPU), which would corrupt base decisions in a signal scaled into
        # the float32-denormal range; such signals keep scipy's exact CPU walk.
        x32 = _to_f32_mlx(f32_src)
        has_denorm = (
            _peaks_metal.has_f32_denormals_gpu(x32)
            if hasattr(mx, "view")
            else _has_f32_denormals(x64)
        )
        if has_denorm:
            return sps.peak_prominences(x64, peaks, wlen=wlen)

    if peaks_u32 is not None:
        peaks_i = peaks
        if peaks_u32.size == 0:
            return (np.array([], dtype=np.float64), np.array([], dtype=np.intp),
                    np.array([], dtype=np.intp))
        lb, rb = _peaks_metal.prominence_bases(x32, peaks_u32)
    else:
        peaks_i = _peaks_as_intp(peaks)
        if peaks_i.size == 0:
            return (np.array([], dtype=np.float64), np.array([], dtype=np.intp),
                    np.array([], dtype=np.intp))
        invalid = (peaks_i < 0) | (peaks_i >= x64.size)
        if invalid.any():
            first = peaks_i[int(np.flatnonzero(invalid)[0])]
            raise ValueError(f"peak {first} is not a valid index for `x`")
        lb, rb = _peaks_metal.prominence_bases(x32, peaks_i)

    prominences = x64[peaks_i] - np.maximum(x64[lb], x64[rb])
    if np.any(prominences == 0):
        try:  # scipy keeps the class in a private module (subclasses RuntimeWarning)
            from scipy.signal._peak_finding_utils import PeakPropertyWarning
        except ImportError:  # pragma: no cover - future scipy reorganization
            PeakPropertyWarning = RuntimeWarning
        warnings.warn("some peaks have a prominence of 0",
                      PeakPropertyWarning, stacklevel=3)
    return prominences, lb, rb


def peak_prominences(x, peaks, wlen=None):
    """Prominence of each peak (scipy.signal.peak_prominences, bit-exact).

    For float32 sources the base search runs on the GPU (one thread per peak,
    two-level block skipping for the heavy-tailed scan lengths); ``wlen`` and
    other dtypes delegate to scipy.
    """
    x64 = _as_1d_f64(x)
    return _prominences(x64, _f32_source(x), np.asarray(peaks), wlen)


def peak_widths(x, peaks, rel_height=0.5, prominence_data=None, wlen=None):
    """Width of each peak (scipy.signal.peak_widths; host-side interpolation).

    When ``prominence_data`` is not supplied it is computed first — on the GPU
    for float32 sources — and handed to scipy, which then only does the
    per-peak width interpolation.
    """
    import scipy.signal as sps

    x64 = _as_1d_f64(x)
    if prominence_data is None:
        prominence_data = _prominences(x64, _f32_source(x), np.asarray(peaks), wlen)
    return sps.peak_widths(
        x64, np.asarray(peaks), rel_height=rel_height,
        prominence_data=prominence_data, wlen=wlen,
    )


def find_peaks(
    x,
    height=None,
    threshold=None,
    distance=None,
    prominence=None,
    width=None,
    wlen=None,
    rel_height=0.5,
    plateau_size=None,
):
    """Find peaks inside a signal based on peak properties (scipy-compatible).

    Returns ``(peaks, properties)`` with NumPy arrays; conditions are evaluated
    in scipy's order: plateau_size, height, threshold, distance, prominence,
    width.
    """
    from . import _peaks_metal

    orig = x
    x = _as_1d_f64(x)
    if distance is not None and distance < 1:
        raise ValueError("`distance` must be greater or equal to 1")

    f32_src = _f32_source(orig)
    x32_verified: mx.array | None = None
    peaks_u32: mx.array | None = None
    left_edges: np.ndarray | None = None
    right_edges: np.ndarray | None = None

    if (
        f32_src is not None
        and 3 <= x.size < _peaks_metal.MAX_N
        and mx.metal.is_available()
        and hasattr(mx, "view")
        and use_mlx(x.size)
    ):
        x32 = _to_f32_mlx(f32_src)
        need_edges = plateau_size is not None
        gpu_res = _peaks_metal.local_maxima_gpu(x32, need_edges=need_edges)
        if gpu_res is None:
            # Float32 denormal detected: keep exact CPU float64 for both
            # candidate detection and any downstream prominence search.
            f32_src = None
            peaks, left_edges, right_edges = _local_maxima(x)
        else:
            peaks_u32, left_u32, right_u32 = gpu_res
            x32_verified = x32
            if need_edges:
                mx.eval(peaks_u32, left_u32, right_u32)
                left_edges = np.array(left_u32).astype(np.intp)
                right_edges = np.array(right_u32).astype(np.intp)
            peaks = np.array(peaks_u32).astype(np.intp)
    else:
        peaks, left_edges, right_edges = _local_maxima(x)
    properties: dict[str, np.ndarray] = {}

    if plateau_size is not None:
        plateau_sizes = right_edges - left_edges + 1
        pmin, pmax = _unpack_condition_args(plateau_size, x, peaks)
        keep = _select_by_property(plateau_sizes, pmin, pmax)
        properties["plateau_sizes"] = plateau_sizes
        properties["left_edges"] = left_edges
        properties["right_edges"] = right_edges
        peaks, properties, changed = _apply_keep(peaks, properties, keep)
        if changed:
            peaks_u32 = None

    if height is not None:
        peak_heights = x[peaks]
        hmin, hmax = _unpack_condition_args(height, x, peaks)
        keep = _select_by_property(peak_heights, hmin, hmax)
        properties["peak_heights"] = peak_heights
        peaks, properties, changed = _apply_keep(peaks, properties, keep)
        if changed:
            peaks_u32 = None

    if threshold is not None:
        tmin, tmax = _unpack_condition_args(threshold, x, peaks)
        keep, left_thresholds, right_thresholds = _select_by_peak_threshold(
            x, peaks, tmin, tmax
        )
        properties["left_thresholds"] = left_thresholds
        properties["right_thresholds"] = right_thresholds
        peaks, properties, changed = _apply_keep(peaks, properties, keep)
        if changed:
            peaks_u32 = None

    if distance is not None:
        keep = _select_by_peak_distance(peaks, x[peaks], distance)
        peaks, properties, changed = _apply_keep(peaks, properties, keep)
        if changed:
            peaks_u32 = None

    if prominence is not None or width is not None:
        properties.update(
            zip(
                ["prominences", "left_bases", "right_bases"],
                _prominences(
                    x,
                    f32_src,
                    peaks,
                    wlen,
                    x32_verified=x32_verified,
                    peaks_u32=peaks_u32,
                ),
                strict=True,
            )
        )

    if prominence is not None:
        pmin, pmax = _unpack_condition_args(prominence, x, peaks)
        keep = _select_by_property(properties["prominences"], pmin, pmax)
        peaks, properties, _ = _apply_keep(peaks, properties, keep)

    if width is not None:
        import scipy.signal as sps

        properties.update(
            zip(
                ["widths", "width_heights", "left_ips", "right_ips"],
                sps.peak_widths(
                    x,
                    peaks,
                    rel_height=rel_height,
                    prominence_data=(
                        properties["prominences"],
                        properties["left_bases"],
                        properties["right_bases"],
                    ),
                ),
                strict=True,
            )
        )
        wmin, wmax = _unpack_condition_args(width, x, peaks)
        keep = _select_by_property(properties["widths"], wmin, wmax)
        peaks, properties, _ = _apply_keep(peaks, properties, keep)

    return peaks, properties


_COMPARE = {np.greater: mx.greater, np.greater_equal: mx.greater_equal,
            np.less: mx.less, np.less_equal: mx.less_equal}


def argrelextrema(data, comparator, axis=0, order=1, mode="clip"):
    """Indices of relative extrema, as a tuple of NumPy arrays (scipy-exact).

    float32 data and NumPy's ordering comparators run on the GPU; float64 data
    keeps scipy's exact comparisons on the CPU.
    """
    import scipy.signal as sps

    from . import _peaks_metal

    f32 = getattr(data, "dtype", None) in (np.float32, mx.float32)
    if (not f32 or comparator not in _COMPARE or mode not in ("clip", "wrap") or data.ndim == 0
            or int(order) != order or not 1 <= order <= 256 or not use_mlx(data.size * order)):
        return sps.argrelextrema(to_numpy(data), comparator, axis, order, mode)
    x = data if isinstance(data, mx.array) else mx.array(np.array(data, order="C"))
    if mx.metal.is_available() and _peaks_metal.has_f32_denormals_gpu(x.reshape(-1)):
        return sps.argrelextrema(to_numpy(data), comparator, axis, order, mode)
    x = mx.moveaxis(x, axis, -1)
    n, order = x.shape[-1], int(order)
    cmp = _COMPARE[comparator]
    idx = np.arange(-order, n + order)
    idx = np.clip(idx, 0, n - 1) if mode == "clip" else idx % n
    p = mx.take(x, mx.array(idx.astype(np.int32)), axis=-1)
    if order <= 4:
        keep = mx.ones(x.shape, dtype=mx.bool_)
        for k in (*range(order), *range(order + 1, 2 * order + 1)):
            keep = keep & cmp(x, p[..., k : k + n])
    else:
        # compare with the extreme of each side's window; doubling windows
        # needs log2(order) passes. NaNs never satisfy a comparison in scipy
        # and must not vanish inside max/min.
        best = mx.maximum if comparator in (np.greater, np.greater_equal) else mx.minimum
        bad = mx.isnan(p).astype(mx.float32)
        span = 1
        win, nan = p, bad
        while span < order:
            step = min(span, order - span)
            win = best(win[..., : win.shape[-1] - step], win[..., step:])
            nan = mx.maximum(nan[..., : nan.shape[-1] - step], nan[..., step:])
            span += step
        lo, hi = slice(0, n), slice(order + 1, order + 1 + n)
        keep = cmp(x, win[..., lo]) & cmp(x, win[..., hi])
        keep = keep & (nan[..., lo] == 0) & (nan[..., hi] == 0)
    return np.nonzero(np.array(mx.moveaxis(keep, -1, axis)))


def argrelmax(data, axis=0, order=1, mode="clip"):
    """Indices of relative maxima."""
    return argrelextrema(data, np.greater, axis, order, mode)


def argrelmin(data, axis=0, order=1, mode="clip"):
    """Indices of relative minima."""
    return argrelextrema(data, np.less, axis, order, mode)
