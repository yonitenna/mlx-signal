"""Randomized differential testing against scipy.signal.

    python tests/fuzz_scipy.py [--seconds 60] [--seed 0] [--only welch,stft]

Every case draws random shapes, axes, dtypes and options, runs both libraries,
and compares shape, dtype kind and values, or that both raise. With a Metal GPU
the MLX path is pinned (dispatch="mlx"), so kernels are what gets tested;
without one, the MLX CPU backend runs. Failures print a one-line reproducer.
"""

import argparse
import sys
import time
import traceback
import warnings

import mlx.core as mx
import numpy as np
import scipy.fft
import scipy.linalg
import scipy.signal as sps

import mlx_signal_processing as sig
from mlx_signal_processing import _fft_core

CASES = {}


def case(fn):
    CASES[fn.__name__] = fn
    return fn


class Draw:
    def __init__(self, seed):
        self.r = np.random.default_rng(seed)

    def pick(self, *o):
        return o[int(self.r.integers(len(o)))]

    def int(self, a, b):
        return int(self.r.integers(a, b + 1))

    def length(self, lo=1, hi=3000):
        k = self.pick("small", "any", "any", "pow2", "log")
        if k == "small":
            return self.int(lo, max(lo, min(hi, 20)))
        if k == "pow2":
            return int(np.clip(2 ** self.int(0, 12) + self.int(-1, 1), lo, hi))
        if k == "log":
            return int(np.exp(self.r.uniform(np.log(lo), np.log(hi))))
        return self.int(lo, hi)

    def arr(self, shape, cplx=None):
        cplx = self.pick(False, False, True) if cplx is None else cplx
        x = self.r.standard_normal(shape)
        if cplx:
            return (x + 1j * self.r.standard_normal(shape)).astype(np.complex64)
        return x.astype(np.float32)

    def signal(self, lo=1, hi=3000, cplx=None):
        """(x, axis) with 1-3 dims and the analysis axis anywhere."""
        nd = self.int(1, 3)
        shape = [self.int(1, 4) for _ in range(nd)]
        ax = self.int(0, nd - 1)
        shape[ax] = self.length(lo, hi)
        x = self.arr(shape, cplx)
        return x, self.pick(ax, ax - nd)


@case
def convolve(d):
    nd = d.int(1, 3)
    hi = {1: 3000, 2: 40, 3: 9}[nd]
    s1, s2 = ([d.length(1, hi) for _ in range(nd)] for _ in range(2))
    name = d.pick("convolve", "correlate", "fftconvolve", "oaconvolve")
    a, b = d.arr(s1), d.arr(s2)
    if d.int(0, 5) == 0:
        b = a
    return name, (a, b), dict(mode=d.pick("full", "same", "valid"))


@case
def convolve_axes(d):
    nd = d.int(2, 3)
    ax = d.int(0, nd - 1)
    s1 = [d.int(1, 4) for _ in range(nd)]
    s2 = [s if d.int(0, 1) else 1 for s in s1]
    s1[ax], s2[ax] = d.length(), d.length()
    return (d.pick("fftconvolve", "oaconvolve"), (d.arr(s1), d.arr(s2)),
            dict(mode=d.pick("full", "same", "valid"), axes=d.pick(ax, [ax - nd])))


@case
def convolve_long(d):
    a, b = d.arr(d.int(5000, 90000)), d.arr(d.length(1, 6000))
    if d.int(0, 1):
        a, b = b, a
    return (d.pick("convolve", "correlate", "fftconvolve", "oaconvolve"), (a, b),
            dict(mode=d.pick("full", "same", "valid")))


def _segs(d, n):
    nps = d.pick(d.length(1, max(1, n)), 2 ** d.int(1, 11), 256)
    kw = dict(nperseg=nps, fs=d.pick(1.0, 48000.0, 10))
    if d.int(0, 1):
        kw["noverlap"] = d.int(0, max(0, min(nps, n) - 1))
    if d.int(0, 2) == 0:
        kw["nfft"] = nps + d.int(0, 300)
    kw["window"] = d.pick("hann", "boxcar", ("kaiser", 7.0), ("tukey", 0.25), "flattop")
    return kw


@case
def psd(d):
    x, ax = d.signal(4)
    n = x.shape[ax]
    kw = _segs(d, n) | dict(axis=ax, detrend=d.pick(False, "constant", "linear"),
                            scaling=d.pick("density", "spectrum"),
                            return_onesided=d.pick(True, True, False))
    name = d.pick("welch", "csd", "spectrogram", "periodogram", "coherence")
    if name in ("csd", "coherence"):
        args = (x, d.arr(x.shape, np.iscomplexobj(x)))
    else:
        args = (x,)
    if name in ("welch", "csd"):
        kw["average"] = d.pick("mean", "median")
    if name == "spectrogram":
        kw["mode"] = d.pick("psd", "complex", "magnitude")
    if name == "periodogram":
        for k in ("nperseg", "noverlap"):
            kw.pop(k, None)
    if name == "coherence":
        kw.pop("scaling"), kw.pop("return_onesided")
        kw["window"] = "hann"
        kw["detrend"] = "constant"
        # few averages over a null make the ratio ill-conditioned
        kw["nperseg"] = max(8, min(64, n // 4))
        kw.pop("noverlap", None), kw.pop("nfft", None)
    return name, args, kw


@case
def stft(d):
    x, ax = d.signal(4)
    kw = _segs(d, x.shape[ax]) | dict(
        axis=ax, detrend=d.pick(False, "constant", "linear"),
        boundary=d.pick("zeros", "even", "odd", "constant", None),
        padded=d.pick(True, False), scaling=d.pick("spectrum", "psd"),
        return_onesided=d.pick(True, True, False))
    return "stft", (x,), kw


@case
def istft(d):
    nps = d.pick(2 ** d.int(1, 9), d.int(2, 300))
    one = d.pick(True, True, False)
    nov = d.pick(None, nps // 2, nps * 3 // 4)
    nf = nps // 2 + 1 if one else nps
    shape = [d.int(1, 3)] * d.int(0, 1) + [nf, d.int(2, 30)]
    z = d.arr(shape, True)  # arbitrary spectrum: imaginary DC/Nyquist included
    return "istft", (z,), dict(nperseg=nps, noverlap=nov, input_onesided=one,
                               window=d.pick("hann", "hamming"), boundary=d.pick(True, True, False))


@case
def hilbert(d):
    x, ax = d.signal(cplx=False)
    kw = dict(axis=ax)
    if d.int(0, 1):
        kw["N"] = d.length()
    return "hilbert", (x,), kw


@case
def resample(d):
    x, ax = d.signal(2)
    kw = dict(axis=ax, window=d.pick(None, None, "hann", ("kaiser", 5.0)))
    if d.int(0, 3) == 0:
        kw["domain"] = "freq"
    return "resample", (x, d.length()), kw


PADS = ("constant", "wrap", "edge", "smooth", "symmetric", "reflect",
        "antisymmetric", "antireflect", "line")


@case
def resample_poly(d):
    x, ax = d.signal(2)
    return "resample_poly", (x, d.int(1, 20), d.int(1, 20)), dict(
        axis=ax, padtype=d.pick(*PADS, "mean", "median", "maximum", "minimum"))


@case
def upfirdn(d):
    x, ax = d.signal(2)
    return "upfirdn", (d.arr(d.length(1, 200)), x), dict(
        up=d.int(1, 9), down=d.int(1, 9), axis=ax, mode=d.pick(*PADS))


@case
def decimate(d):
    x, ax = d.signal(300)
    return "decimate", (x, d.int(1, 9)), dict(
        axis=ax, ftype=d.pick("iir", "fir"), zero_phase=d.pick(True, False))


def _iir(d, out):
    btype = d.pick("low", "high", "bandpass")
    wn = [0.2, d.r.uniform(0.4, 0.8)] if btype == "bandpass" else d.r.uniform(0.15, 0.8)
    return sps.butter(d.int(1, 3), wn, btype, output=out)


@case
def iir_hard(d):
    """Filters a float32 recursion gets wrong or cannot run at all."""
    kind = d.pick("narrow", "narrow", "complex", "high order")
    out = d.pick("ba", "sos")
    if kind == "high order":
        poles = 0.7 * d.r.uniform(0, 1, 10) * np.exp(1j * d.r.uniform(0.1, 3, 10))
        zeros = np.exp(1j * d.r.uniform(0.1, 3, 10))
        zpk = [np.r_[v, v.conj()] for v in (zeros, poles)]
        c = [sps.zpk2sos(*zpk, 0.1)] if out == "sos" else list(sps.zpk2tf(*zpk, 0.1))
        if out == "sos":
            c = [np.tile(c[0], (2, 1))]
    else:
        wn = 10 ** d.r.uniform(-3.5, -0.8)
        btype = d.pick("low", "high", "bandpass")
        low_order = out == "ba" and (wn < 0.01 or btype == "bandpass")
        c = sps.butter(d.int(1, 2 if low_order else 4),
                       [wn, wn * d.r.uniform(1.3, 4)] if btype == "bandpass" else wn,
                       btype, output=out)
        c = [c] if out == "sos" else list(c)
        if kind == "complex":
            c[0] = c[0].astype(complex)
            if out == "sos":
                c[0][0, :3] *= np.exp(0.7j)
            else:  # shift the band: poles become complex, unpaired
                turn = np.exp(1j * d.r.uniform(-2, 2) * np.arange(len(c[0])))
                c = [v * turn for v in c]
    edge = 3 * max(len(c[0]), len(c[-1])) if out == "ba" else 6 * len(c[0]) + 3
    x, ax = d.signal(edge + 2)
    if d.int(0, 3) == 0:
        x, ax = d.arr([d.int(1, 3), d.int(10000, 40000)]), -1
    if d.int(0, 2) == 0:
        return "filtfilt" if out == "ba" else "sosfiltfilt", (*c, x), dict(axis=ax)
    kw = dict(axis=ax)
    if d.int(0, 1):
        s = list(x.shape)
        s[ax] = 2 if out == "sos" else max(map(len, c)) - 1
        if s[ax] > 4 and kind != "high order":
            return "lfilter", (*c, x), kw  # float64 itself loses such states
        kw["zi"] = d.arr([len(c[0]), *s] if out == "sos" else s)
    return "lfilter" if out == "ba" else "sosfilt", (*c, x), kw


@case
def gust(d):
    x, ax = d.signal(60)
    b, a = _iir(d, "ba") if d.int(0, 3) else (d.arr(d.int(1, 5), False), np.float32([1.0]))
    return "filtfilt", (np.asarray(b), np.asarray(a), x), dict(
        axis=ax, method="gust", irlen=d.pick(None, None, 200) if len(a) > 1 else None)


@case
def lfilter(d):
    x, ax = d.signal()
    if d.int(0, 1):
        b, a = _iir(d, "ba")
    else:
        b, a = d.arr(d.length(1, 300)), np.float32([d.pick(1.0, 2.5)])
    kw = dict(axis=ax)
    order = max(len(a), len(b)) - 1
    if d.int(0, 1):
        s = list(x.shape)
        s[ax] = order
        kw["zi"] = d.arr(s)
    return "lfilter", (np.asarray(b), np.asarray(a), x), kw


@case
def filtfilt(d):
    x, ax = d.signal(40)
    b, a = _iir(d, "ba") if d.int(0, 1) else (d.arr(d.int(1, 40)), np.float32([1.0]))
    kw = dict(axis=ax, padtype=d.pick("odd", "even", "constant", None))
    if d.int(0, 1):
        kw["padlen"] = d.int(0, 50)
    return "filtfilt", (np.asarray(b), np.asarray(a), x), kw


@case
def sosfilt(d):
    x, ax = d.signal()
    s = _iir(d, "sos")
    kw = dict(axis=ax)
    if d.int(0, 1):
        zs = list(x.shape)
        zs[ax] = 2
        kw["zi"] = d.arr([len(s)] + zs)
    return "sosfilt", (s, x), kw


@case
def sosfiltfilt(d):
    x, ax = d.signal(40)
    return "sosfiltfilt", (_iir(d, "sos"), x), dict(
        axis=ax, padtype=d.pick("odd", "even", "constant", None))


@case
def peaks(d):
    x = d.arr(d.length(1, 5000), False)
    if d.int(0, 1):
        x = np.round(x * 2) / 2  # plateaus
    kw = {}
    for k, v in dict(height=0.2, threshold=0.1, distance=d.int(1, 20), prominence=0.5,
                     width=1, plateau_size=1, wlen=d.int(3, 99)).items():
        if d.int(0, 2) == 0:
            kw[k] = v
    return "find_peaks", (x,), kw


@case
def conv2d(d):
    s1, s2 = ([d.length(1, 45) for _ in range(2)] for _ in range(2))
    if d.int(0, 1):
        s2 = [d.int(1, 7), d.int(1, 7)]
    return d.pick("convolve2d", "correlate2d"), (d.arr(s1), d.arr(s2)), dict(
        mode=d.pick("full", "same", "valid"), boundary=d.pick("fill", "wrap", "symm"),
        fillvalue=d.pick(0, 0, 1.5))


@case
def detrend(d):
    x, ax = d.signal()
    kw = dict(axis=ax, type=d.pick("linear", "constant"))
    if d.int(0, 1):
        kw["bp"] = np.sort(d.r.integers(0, x.shape[ax] + 1, d.int(1, 4)))
    return "detrend", (x + np.float32(d.pick(0, 50)),), kw


@case
def rank(d):
    nd = d.int(1, 3)
    x = d.arr([d.length(1, {1: 800, 2: 40, 3: 10}[nd]) for _ in range(nd)], False)
    k = [2 * d.int(0, 3) + 1 for _ in range(nd)]
    if d.int(0, 1):
        return "medfilt", (x,), dict(kernel_size=d.pick(k, 3, None))
    dom = d.r.integers(0, 2, k)
    dom.flat[0] = 1
    return "order_filter", (x, dom, d.int(0, int(dom.sum()) - 1)), {}


@case
def medfilt2d(d):
    return "medfilt2d", (d.arr([d.length(1, 60), d.length(1, 60)], False),), dict(
        kernel_size=d.pick(3, 5, [3, 7]))


@case
def savgol(d):
    x, ax = d.signal(1, cplx=False)
    w = d.int(1, 41)
    p = d.int(0, min(5, w - 1))
    return "savgol_filter", (x, w, p), dict(
        deriv=d.int(0, min(2, p)), delta=d.pick(1.0, 0.5), axis=ax, cval=d.pick(0.0, 2.0),
        mode=d.pick("interp", "interp", "mirror", "constant", "nearest", "wrap"))


@case
def wiener(d):
    nd = d.int(1, 2)
    x = d.arr([d.length(5, 60) for _ in range(nd)], False)
    return "wiener", (x,), dict(mysize=d.pick(None, 5, [2 * d.int(1, 4) + 1] * nd),
                                noise=d.pick(None, 0.3))


@case
def hilbert2(d):
    kw = dict(N=d.pick(None, None, 16, (d.int(1, 50), d.int(1, 50))))
    return "hilbert2", (d.arr([d.length(1, 60), d.length(1, 60)], False),), kw


@case
def sepfir2d(d):
    x = d.arr([d.int(12, 60), d.int(12, 60)], False)
    return "sepfir2d", (x, *(d.arr(2 * d.int(0, 5) + 1, False) for _ in range(2))), {}


@case
def czt(d):
    x, ax = d.signal()
    kw = dict(m=d.pick(None, d.length()), axis=ax)
    if d.int(0, 1):
        return "zoom_fft", (x, [d.r.uniform(0, 0.4), d.r.uniform(0.5, 1)]), kw
    if d.int(0, 1):
        kw |= dict(w=np.exp(-1j * d.r.uniform(1e-4, 0.1)), a=np.exp(1j * d.r.uniform(0, 6)))
    return "czt", (x,), kw


@case
def lombscargle(d):
    n = d.length(8, 800)
    t = np.sort(d.r.uniform(0, d.pick(10, 1e6), n)) + d.pick(0, 1e9)
    f = d.r.uniform(0.05, 30, d.length(1, 200))
    kw = dict(normalize=d.pick(False, True, "amplitude"), floating_mean=d.pick(False, True))
    if d.int(0, 1):
        kw["weights"] = d.r.uniform(0.1, 1, n)
    return "lombscargle", (t, d.arr(n, False), f), kw


def _fft_kwargs(d, x, ax):
    kw = dict(axis=ax, norm=d.pick(None, "ortho", "forward", "backward"))
    if d.int(0, 1):
        kw["n"] = d.length()
    return kw


@case
def fft_core(d):  # private: what the library itself uses in place of mx.fft
    name = d.pick("fft", "ifft", "rfft", "irfft")
    x, ax = d.signal(1, cplx=False if name == "rfft" else None)
    if name == "irfft":  # a valid one-sided spectrum
        x = scipy.fft.rfft(x.real, axis=ax).astype(np.complex64)
        return "core.irfft", (x,), dict(axis=ax, n=max(1, 2 * x.shape[ax] - d.int(1, 2)))
    return "core." + name, (x,), dict(axis=ax, n=d.pick(None, d.length()))


@case
def hfftn(d):
    name = d.pick("hfftn", "ihfftn", "hfft2", "ihfft2")
    nd = d.int(1 if name[-1] == "n" else 2, 3)
    x = d.arr([d.length(1, 30) for _ in range(nd)], False if name[0] == "i" else None)
    k = d.int(1, nd)
    axes = [int(a) - d.pick(0, nd) for a in d.r.permutation(nd)[:k]]
    return "fft." + name, (x,), dict(
        axes=axes, s=d.pick(None, [d.int(1, 30) for _ in range(k)]),
        norm=d.pick(None, "ortho", "forward"))


@case
def dct(d):
    x, ax = d.signal()
    kw = dict(type=d.int(1, 4), orthogonalize=d.pick(None, None, True, False))
    if d.int(0, 3):
        return ("fft." + d.pick("dct", "idct", "dst", "idst"), (x,),
                kw | _fft_kwargs(d, x, ax))
    x = d.arr([d.length(1, 30) for _ in range(d.int(1, 3))])
    return ("fft." + d.pick("dctn", "idctn", "dstn", "idstn"), (x,),
            kw | dict(norm=d.pick(None, "ortho", "forward")))


@case
def splines(d):
    name = d.pick("cspline1d", "qspline1d", "cspline2d", "qspline2d", "spline_filter")
    nd = 1 if name.endswith("1d") else 2
    x = d.arr([d.int(30, 3000 if nd == 1 else 90) for _ in range(nd)], False)
    kw = {}
    if name[0] == "c" and d.int(0, 1):
        kw["lamb"] = d.r.uniform(0.02, 3)
    if name == "spline_filter":
        kw["lmbda"] = d.r.uniform(0.02, 3)
    if name in ("cspline2d", "qspline2d"):
        kw["precision"] = 1e-9
    return name, (x,), kw


@case
def spline_eval(d):
    n = d.int(2, 500)
    dx, x0 = d.pick(1.0, 0.1), d.pick(0, 1e5)
    x = x0 + dx * d.r.uniform(-1.5 * n, 2.5 * n, d.length())
    if d.int(0, 1):
        x = x0 + dx * np.round((x - x0) / dx * 2) / 2  # knots and midpoints
    return d.pick("cspline1d_eval", "qspline1d_eval"), (d.arr(n, False), x), dict(dx=dx, x0=x0)


@case
def symiir(d):
    x = d.arr([d.int(1, 4), d.int(700, 2000)], False)
    x = x[0] if d.int(0, 1) else x
    if d.int(0, 1):
        return "symiirorder1", (x, d.r.uniform(0.1, 2), d.r.uniform(-0.9, 0.9)), dict(
            precision=1e-9)
    return "symiirorder2", (x, d.r.uniform(0.05, 0.85), d.r.uniform(0.1, 3)), dict(precision=1e-30)


@case
def deconvolve(d):
    n = d.length(1, 3000)
    if d.int(0, 1):
        den = np.poly(d.r.uniform(-0.9, 0.9, d.int(0, 6))) * d.pick(1, 2.5)
    else:  # long minimum-phase-like divisor
        den = np.r_[1, 0.8 * d.r.dirichlet(np.ones(d.int(1, 200)))]
    return "deconvolve", (d.arr(n), np.asarray(den)), {}


@case
def lti(d):
    ni, no, ns = d.int(1, 2), d.int(1, 2), d.int(1, 4)
    n = d.length(3, 2000)
    A = d.r.standard_normal((ns, ns))
    B, C = d.r.standard_normal((ns, ni)), d.r.standard_normal((no, ns))
    D = d.r.standard_normal((no, ni))
    u = d.r.standard_normal((n, ni))
    x0 = d.r.standard_normal(ns)
    rho = np.abs(np.linalg.eigvals(A)).max()
    if d.int(0, 1):
        A = A * d.r.uniform(0.2, 0.97) / rho
        return "dlsim", ((A, B, C, D, 0.5), u), dict(x0=d.pick(None, x0))
    A = A - (rho + d.r.uniform(0.2, 2)) * np.eye(ns)
    t = np.arange(n) * d.pick(0.05, 0.2)
    return "lsim", ((A, B, C, D), u, t), dict(X0=d.pick(None, x0), interp=d.pick(True, False))


@case
def vectorstrength(d):
    ev = d.r.uniform(0, d.pick(10, 1e5), d.length())
    return "vectorstrength", (ev, d.pick(0.37, d.r.uniform(0.1, 3, d.int(1, 60)))), {}


@case
def argrel(d):
    x, ax = d.signal(1, cplx=False)
    if d.int(0, 1):
        x = np.round(x * 2) / 2
    kw = dict(axis=ax, order=d.pick(1, 2, d.int(1, 40)), mode=d.pick("clip", "wrap"))
    if d.int(0, 1):
        return d.pick("argrelmax", "argrelmin"), (x,), kw
    if d.int(0, 3) == 0:
        x.flat[d.int(0, x.size - 1)] = np.nan
    return "argrelextrema", (x, d.pick(np.greater, np.less_equal, np.greater_equal)), kw


@case
def waveforms(d):
    n = d.length(2, 3000)
    t = d.pick(0, 1e3, -50) + np.arange(n) / d.pick(1000.0, 48000.0)
    name = d.pick("chirp", "chirp", "sweep_poly", "sawtooth", "square", "gausspulse")
    if name == "chirp":
        kw = dict(f0=d.r.uniform(1, 500), t1=d.r.uniform(1, 100), f1=d.r.uniform(1, 500),
                  phi=d.pick(0, 30), method=d.pick("linear", "quadratic", "log", "hyp"))
        kw["vertex_zero"] = d.pick(True, False)
        return name, (np.abs(t) % 60,), kw
    if name == "sweep_poly":
        return name, (t % 60, [d.r.uniform(-1, 1), 3.0, 20.0]), dict(phi=d.pick(0, 45))
    if name == "gausspulse":
        return name, (t - t.mean(),), dict(fc=d.r.uniform(1, 200), retquad=d.pick(True, False),
                                           retenv=d.pick(True, False))
    w = d.pick(0.0, 0.3, 0.5, 1.0) if name == "sawtooth" else d.pick(0.3, 0.5)
    th = 2 * np.pi * d.r.uniform(1, 50) * t
    # keep away from the jumps, where one rounding error flips the sample
    c = (th / (2 * np.pi)) % 1
    th = th[np.minimum(np.abs(c - w), np.minimum(c, 1 - c)) > 1e-3]
    return name, (th, w), {}


@case
def hankel(d):
    x = d.arr([d.int(1, 3), d.length(2, 500)], False)
    return d.pick("fft.fht", "fft.ifht"), (x,), dict(
        dln=d.r.uniform(0.01, 0.1), mu=d.pick(0.0, 0.5, 2.0), offset=d.pick(0.0, 0.3),
        bias=d.pick(0.0, 0.1, -0.2))


#: relative tolerance on the peak-scaled error
TOL = {"spectrogram": 3e-4, "coherence": 2e-3, "filtfilt": 1e-3, "sosfiltfilt": 1e-3,
       "decimate": 1e-3, "savgol_filter": 1e-3, "lombscargle": 2e-3, "wiener": 1e-3, "lsim": 1e-3,
       "dlsim": 1e-3, "symiirorder1": 1e-3, "symiirorder2": 1e-3, "fft.ifht": 1e-3}


#: calls the pinned GPU path declined, by function
REFUSED = {}


def _flat(out):
    if isinstance(out, tuple | list) and len(out):
        return [z for o in out for z in _flat(o)]
    if isinstance(out, dict):
        return [z for k in sorted(out) for z in _flat(out[k])]
    return [np.array(out) if isinstance(out, mx.array) else np.asarray(out)]


def _call(fn, args, kw):
    try:
        return _flat(fn(*args, **kw)), None
    except NotImplementedError:
        raise
    except Exception as e:  # noqa: BLE001 - errors are part of the comparison
        return None, e


def _smooth(x, lamb):
    """Solve the smoothing-spline system along the last axis (half-sample mirror)."""
    n = x.shape[-1]
    b = [lamb, 1 / 6 - 4 * lamb, 2 / 3 + 6 * lamb, 1 / 6 - 4 * lamb, lamb]
    ab = np.repeat(np.array(b)[:, None], n, axis=1)
    ab[2, [0, -1]] += b[1]
    ab[1, 1] += lamb
    ab[3, 0] += lamb
    ab[3, -2] += lamb
    ab[1, -1] += lamb
    return scipy.linalg.solve_banded((2, 2), ab, x.reshape(-1, n).T).T.reshape(x.shape)


def _correct(fname, fn):
    """Work around scipy 1.18 bugs, so the reference is the right answer."""
    if fname in ("cspline1d", "cspline2d"):  # wrong start; diverges for lamb < 1/24
        def spline(x, lamb=0.0, *a, **kw):
            if not lamb:
                return fn(x, lamb, *a, **kw)
            for ax in range(x.ndim):
                x = np.moveaxis(_smooth(np.moveaxis(x, ax, -1), lamb), -1, ax)
            return x
        return spline
    if fname == "spline_filter":
        third = np.array([1.0, 4.0, 1.0]) / 6
        return lambda x, lmbda: sps.sepfir2d(
            _correct("cspline2d", None)(x, lmbda), third, third)
    if fname == "order_filter":  # gaps in a 1-D domain are ignored
        return lambda a, d, r: (fn(a[:, None], d[:, None], r)[:, 0] if a.ndim == 1
                                else fn(a, d, r))
    if fname[4:] in ("dct", "idct", "dst", "idst", "dctn", "idctn", "dstn", "idstn"):
        # ``orthogonalize`` is dropped for complex input
        return lambda x, **kw: (fn(x.real, **kw) + 1j * fn(x.imag, **kw)
                                if np.iscomplexobj(x) else fn(x, **kw))
    return fn


def run_one(name, seed):
    """None if both libraries agree, else a description of the disagreement."""
    fname, args, kw = CASES[name](Draw([seed, sum(map(ord, name))]))
    up = [a.astype(np.result_type(a, np.float64))
          if isinstance(a, np.ndarray) and a.dtype.kind in "fc" else a for a in args]
    kw64 = {k: v.astype(np.result_type(v, np.float64))
            if isinstance(v, np.ndarray) and v.dtype.kind in "fc" else v for k, v in kw.items()}
    shapes = [a.shape if isinstance(a, np.ndarray) else a for a in args]
    show = {k: v.shape if isinstance(v, np.ndarray) else v for k, v in kw.items()}
    dts = "/".join(a.dtype.name for a in args if isinstance(a, np.ndarray))
    head = f"{name} seed={seed}: {fname}{shapes} {dts} {show}"
    if fname.startswith("core."):
        theirs = getattr(scipy.fft, fname[5:])
        core = getattr(_fft_core, fname[5:])
        ours = lambda x, **k: core(mx.array(x), **k)  # noqa: E731
    elif fname.startswith("fft."):
        theirs, ours = getattr(scipy.fft, fname[4:]), getattr(sig.fft, fname[4:])
    else:
        theirs, ours = getattr(sps, fname), getattr(sig, fname)
    ref, err = _call(_correct(fname, theirs), up, kw64)
    try:
        got, gerr = _call(ours, args, kw)
    except NotImplementedError:  # documented: pinned MLX path refuses, no fallback
        REFUSED[fname] = REFUSED.get(fname, 0) + 1
        return None
    if err is not None or gerr is not None:
        if (err is None) != (gerr is None):
            return f"{head}\n    scipy: {err!r}\n    ours:  {gerr!r}"
        return None
    if fname == "istft" and args[0].ndim > 2:
        ref, got = ref[1:], got[1:]  # scipy's N-d time vector is wrong (documented)
    if len(ref) != len(got):
        return f"{head}\n    {len(ref)} outputs vs {len(got)}"
    for i, (r, g) in enumerate(zip(ref, got, strict=True)):
        if r.shape != g.shape:
            return f"{head}\n    output {i}: shape {r.shape} vs {g.shape}"
        if np.iscomplexobj(r) != np.iscomplexobj(g):
            return f"{head}\n    output {i}: dtype {r.dtype} vs {g.dtype}"
        if not r.size:
            continue
        fin = np.isfinite(r)
        if not np.array_equal(fin, np.isfinite(g)):
            return f"{head}\n    output {i}: NaN/Inf mask differs"
        if not fin.any():
            continue
        # outputs that cancel to ~0 carry float32 noise proportional to the input
        size = [np.abs(a).max() for a in args
                if isinstance(a, np.ndarray) and a.size and a.dtype.kind in "fc"]
        floor = max(1.0, *size) if fname != "lombscargle" else 1.0
        if "convolve" in fname or "correlate" in fname:  # FFT noise: |x| * |h|
            floor = max(floor, np.prod([np.linalg.norm(a) for a in args[:2]]))
        scale = max(np.abs(r[fin]).max(), 1e-2 * floor)
        if i and fname in ("lfilter", "sosfilt"):  # the state is a sum of terms like y
            scale = max(scale, np.abs(ref[0]).max(initial=0))
        e = np.abs(r[fin] - g[fin]).max() / scale
        if e > TOL.get(fname, 1e-4):
            return f"{head}\n    output {i}: error {e:.2e} of peak {scale:.2e}"
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seconds", type=float, default=60)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--only", default="")
    p.add_argument("--show", type=int, default=4, help="failures printed per case")
    a = p.parse_args()
    gpu = mx.metal.is_available()
    if gpu:
        sig.set_config(dispatch="mlx", warn_on_downcast=False)
    else:
        mx.set_default_device(mx.cpu)
        mx.disable_compile()  # the CPU backend shells out to a compiler per shape
        sig.set_config(gpu_min_size=0, warn_on_downcast=False, warn_on_fallback=False)
    warnings.simplefilter("ignore")
    names = a.only.split(",") if a.only else list(CASES)
    total = bad = 0
    for name in names:
        t0, n, fails, seed = time.time(), 0, [], a.seed
        while time.time() - t0 < a.seconds / len(names):
            try:
                msg = run_one(name, seed)
            except Exception:  # noqa: BLE001
                msg = f"{name} seed={seed}: harness error\n{traceback.format_exc()}"
            fails += [msg] if msg else []
            n += 1
            seed += 1
        print(f"{name:16s} {n:6d} cases  {len(fails)} disagree")
        for m in fails[: a.show]:
            print("  " + m)
        total += n
        bad += len(fails)
    print(f"{'Metal GPU' if gpu else 'MLX CPU'}: {total} cases, {bad} disagree")
    if REFUSED:
        print("no GPU path (NotImplementedError):", REFUSED)
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())
