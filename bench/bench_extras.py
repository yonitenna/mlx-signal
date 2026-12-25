"""Time the functions this fork adds: scipy float32 vs MLX (same rules as bench.py).

    python bench/bench_extras.py [--only name,name] [--repeat 7]
"""

from __future__ import annotations

import argparse

import mlx.core as mx
import numpy as np
import scipy.fft
import scipy.signal as sps

import mlx_signal_processing as sig
from bench import _eval_all, _median_time, _to_np_all

R = np.random.default_rng(0)


def f32(*shape):
    return R.standard_normal(shape).astype(np.float32)


def cases():
    x20, x22, b = f32(1 << 20), f32(1 << 22), f32(64, 1 << 16)
    i1, i2 = f32(1024, 1024), f32(4096, 4096)
    k5 = sps.windows.gaussian(5, 1).astype(np.float32)
    t = np.sort(R.uniform(0, 1e4, 20000))
    y = np.sin(t).astype(np.float32)
    w = np.linspace(0.01, 5, 20000)
    grid = np.arange(1 << 22) / 48000.0
    ss = sps.tf2ss(*sps.butter(4, 0.2))
    lti = ([[-1.0, 2], [-2, -1]], [[1.0], [0]], [[1.0, 0]], [[0.0]])
    yield "convolve2d 5x5 4096^2", "convolve2d", (i2, np.outer(k5, k5)), {}
    yield "convolve2d 31x31 1024^2", "convolve2d", (i1, f32(31, 31)), {}
    yield "correlate2d 15x15 1024^2 wrap", "correlate2d", (i1, f32(15, 15), "same", "wrap"), {}
    yield "sepfir2d 5,5 4096^2", "sepfir2d", (i2, k5, k5), {}
    for bp, tag in ((0, "linear"), ([1 << 14, 1 << 15], "3 pieces")):
        yield f"detrend {tag} 64x65536", "detrend", (b,), dict(bp=bp)
    yield "medfilt 5 2^20", "medfilt", (x20, 5), {}
    yield "medfilt 31 2^20", "medfilt", (x20, 31), {}
    yield "medfilt2d 3 1024^2", "medfilt2d", (i1, 3), {}
    yield "medfilt2d 5 1024^2", "medfilt2d", (i1, 5), {}
    yield "medfilt2d 9 1024^2", "medfilt2d", (i1, 9), {}
    yield "order_filter 5x5 1024^2", "order_filter", (i1, np.ones((5, 5)), 3), {}
    yield "wiener 5 4096^2", "wiener", (i2, 5), {}
    yield "savgol 51,3 2^22", "savgol_filter", (x22, 51, 3), {}
    yield "savgol 11,3 64x65536", "savgol_filter", (b, 11, 3), {}
    yield "hilbert2 1024^2", "hilbert2", (i1,), {}
    yield "czt 2^18", "czt", (x20[: 1 << 18],), {}
    yield "zoom_fft 64x65536 m=4096", "zoom_fft", (b, [0.1, 0.2], 4096), {}
    yield "lombscargle 20k x 20k", "lombscargle", (t, y, w), {}
    yield "chirp linear 2^22", "chirp", (grid, 100.0, 60.0, 9000.0), {}
    yield "sweep_poly 2^22", "sweep_poly", (grid, [0.05, 3.0, 20.0]), {}
    yield "sawtooth 2^22", "sawtooth", (grid * 1000, 0.3), {}
    yield "square 2^22", "square", (grid * 1000, 0.3), {}
    yield "gausspulse 2^22", "gausspulse", (grid - 40, 5), {}
    yield "cspline1d 2^20", "cspline1d", (x20,), {}
    yield "cspline1d smooth 2^20", "cspline1d", (x20, 1.0), {}
    yield "qspline1d 2^20", "qspline1d", (x20,), {}
    yield "cspline2d 4096^2", "cspline2d", (i2,), {}
    yield "spline_filter 1024^2", "spline_filter", (i1,), {}
    yield "cspline1d_eval 2^20", "cspline1d_eval", (x20, R.uniform(0, 1 << 20, 1 << 20)), {}
    yield "symiirorder1 2^20", "symiirorder1", (x20, 1.0, 0.7), {}
    yield "symiirorder2 2^20", "symiirorder2", (x20, 0.8, 0.5), {}
    yield "deconvolve 2^15/64", "deconvolve", (
        x20[: 1 << 15], np.r_[1, 0.5 * R.dirichlet(np.ones(63))]), {}
    yield "dlsim 4 states 2^18", "dlsim", ((*ss, 1), x20[: 1 << 18]), {}
    yield "lsim 2 states 2^18", "lsim", (lti, x20[: 1 << 18], np.arange(1 << 18) * 0.05), {}
    yield "vectorstrength 2^20 x 16", "vectorstrength", (
        np.sort(R.uniform(0, 1e4, 1 << 20)), R.uniform(0.1, 2, 16)), {}
    yield "argrelmax order 1 2^22", "argrelmax", (x22,), {}
    yield "argrelmax order 50 2^22", "argrelmax", (x22,), dict(order=50)
    yield "hilbert axis0 1016x4096", "hilbert", (f32(1016, 4096),), dict(axis=0)
    yield "fft.ihfft2 4096^2", "fft.ihfft2", (i2,), {}
    yield "fft.dct 64x65536", "fft.dct", (b,), {}
    yield "fft.dct type 4 64x65536", "fft.dct", (b, 4), {}
    yield "fft.dctn 1024^2", "fft.dctn", (i1,), {}
    yield "fft.dst 64x65536", "fft.dst", (b,), {}
    yield "fft.fht 64x65536", "fft.fht", (b, 0.01, 0.5), {}
    ba, narrow = sps.butter(4, 0.2), sps.butter(4, 0.01)
    sos, thin = sps.butter(8, 0.2, output="sos"), sps.butter(4, 1e-3, output="sos")
    turn = np.exp(0.5j * np.arange(5))
    zi = np.zeros(4)
    for tag, v in (("2^22", x22), ("64x65536", b), ("2^14", x20[: 1 << 14])):
        yield f"lfilter {tag}", "lfilter", (*ba, v), {}
        yield f"lfilter narrow {tag}", "lfilter", (*narrow, v), {}
        yield f"lfilter complex {tag}", "lfilter", (ba[0] * turn, ba[1] * turn, v), {}
        yield f"sosfilt {tag}", "sosfilt", (sos, v), {}
        yield f"sosfilt narrow {tag}", "sosfilt", (thin, v), {}
        yield f"sosfiltfilt narrow {tag}", "sosfiltfilt", (thin, v), {}
        yield f"filtfilt gust {tag}", "filtfilt", (*ba, v), dict(method="gust", irlen=200)
    yield "lfilter narrow zi 2^22", "lfilter", (*narrow, x22), dict(zi=zi)
    # stay on the CPU by design; listed to show how small the work is
    yield "design: butter(8) sos", "butter", (8, 0.2), dict(output="sos")
    yield "design: firwin 1001", "firwin", (1001, 0.2), {}
    yield "design: freqz 8192", "freqz", (sps.firwin(101, 0.2), 1, 8192), {}


def _device(v):
    # float64 stays on the host: positions and times lose accuracy in float32
    return mx.array(v) if isinstance(v, np.ndarray) and v.dtype == np.float32 else v


def _time(fn, args, kw, finish, repeat, warmup=2):
    return _median_time(lambda: finish(fn(*args, **kw)), warmup, repeat) * 1e3


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--only", default="")
    p.add_argument("--repeat", type=int, default=5)
    a = p.parse_args()
    print("| case | scipy ms | e2e ms | device ms | e2e speedup | device speedup |")
    print("|---|---|---|---|---|---|")
    for label, name, args, kw in cases():
        if a.only and not any(o in label for o in a.only.split(",")):
            continue
        fft = name.startswith("fft.")
        theirs = getattr(scipy.fft if fft else sps, name.removeprefix("fft."))
        ours = getattr(sig.fft if fft else sig, name.removeprefix("fft."))
        dev = tuple(_device(v) for v in args)
        mx.eval([v for v in dev if isinstance(v, mx.array)])
        try:
            ref = _time(theirs, args, kw, lambda out: out, 2, 0)
            if label.startswith("design"):
                e2e = on = _time(ours, args, kw, lambda out: out, a.repeat)
            else:
                e2e = _time(ours, args, kw, _to_np_all, a.repeat)
                on = _time(ours, dev, kw, _eval_all, a.repeat)
        except Exception as e:  # noqa: BLE001 - report and carry on
            print(f"| {label} | failed: {e!r} |", flush=True)
            continue
        print(f"| {label} | {ref:.2f} | {e2e:.2f} | {on:.2f} | {ref / e2e:.1f}x "
              f"| {ref / on:.1f}x |", flush=True)


if __name__ == "__main__":
    main()
