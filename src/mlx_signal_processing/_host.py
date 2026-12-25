"""scipy.signal functions that stay on the CPU, by design.

Three kinds of function live here:

- **Design and analysis** (``butter``, ``zpk2sos``, ``freqz``, ``lti``, ...).
  Their inputs are a handful of coefficients and float32 would damage them, so
  scipy computes them in float64 and the result stays a float64 NumPy array.
  Pass it straight to :func:`sosfilt`, :func:`lfilter` and friends.
- **Waveforms** (``chirp``, ``square``, ...). The phase needs float64 to stay
  accurate over long time axes; the finished samples are returned as float32
  MLX arrays, ready for the GPU.
- **Sequential signal algorithms** (``deconvolve``, spline filters). These have
  no GPU version yet, and follow the library's fallback policy: large inputs
  emit a FallbackWarning, and ``dispatch="mlx"`` raises.

Names the installed scipy does not have are skipped.
"""

from __future__ import annotations

import functools

import mlx.core as mx
import numpy as np
import scipy.signal as sps

from ._array import check_strict, input_size, result_to_mlx, to_numpy
from ._config import capability_fallback, use_mlx

_DESIGN = """
abcd_normalize band_stop_obj bilinear bilinear_zpk bode buttap butter buttord cheb1ap cheb1ord
cheb2ap cheb2ord cheby1 cheby2 check_COLA check_NOLA choose_conv_method cont2discrete dbode
dfreqresp dimpulse dlsim dstep ellip ellipap ellipord findfreqs firls freqresp freqs freqs_zpk
freqz freqz_sos freqz_zpk gammatone gauss_spline group_delay iircomb iirdesign iirfilter iirnotch
iirpeak impulse invres invresz kaiser_atten kaiser_beta kaiserord lfilter_zi lfiltic lp2bp
lp2bp_zpk lp2bs lp2bs_zpk lp2hp lp2hp_zpk lp2lp lp2lp_zpk lsim max_len_seq minimum_phase normalize
place_poles residue residuez savgol_coeffs sos2tf sos2zpk sosfilt_zi sosfreqz ss2tf ss2zpk step
tf2sos tf2ss tf2zpk unique_roots vectorstrength zpk2sos zpk2ss zpk2tf
argrelextrema argrelmax argrelmin
""".split()
_CLASSES = "BadCoefficients StateSpace TransferFunction ZerosPolesGain dlti lti".split()
_WAVEFORMS = "chirp gausspulse sawtooth square sweep_poly unit_impulse".split()
_SEQUENTIAL = """
cspline1d cspline1d_eval cspline2d deconvolve qspline1d qspline1d_eval qspline2d spline_filter
symiirorder1 symiirorder2
""".split()


def _np_args(args, kwargs):
    """MLX arrays (also inside tuples such as (b, a) systems) to NumPy."""

    def conv(v):
        if isinstance(v, mx.array):
            return to_numpy(v)
        if type(v) in (tuple, list):
            return type(v)(conv(i) for i in v)
        return v

    return [conv(a) for a in args], {k: conv(v) for k, v in kwargs.items()}


def _to_mlx_tree(out):
    if isinstance(out, tuple):
        return tuple(_to_mlx_tree(o) for o in out)
    return result_to_mlx(out) if isinstance(out, np.ndarray) else out


def _wrap(name, kind):
    fn = getattr(sps, name)

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        if kind == "sequential":
            for a in args:
                check_strict(a)
            if use_mlx(max((input_size(a) for a in args if hasattr(a, "shape")), default=0)):
                capability_fallback(name, "a sequential algorithm")
        args, kwargs = _np_args(args, kwargs)
        out = fn(*args, **kwargs)
        return out if kind == "design" else _to_mlx_tree(out)

    del wrapper.__wrapped__  # keep the policy above discoverable via inspect.getsource
    return wrapper


__all__ = []
for _names, _kind in ((_DESIGN, "design"), (_WAVEFORMS, "waveform"), (_SEQUENTIAL, "sequential")):
    for _n in _names:
        if hasattr(sps, _n):
            globals()[_n] = _wrap(_n, _kind)
            __all__.append(_n)
for _n in _CLASSES:
    if hasattr(sps, _n):
        globals()[_n] = getattr(sps, _n)
        __all__.append(_n)
if "freqz_sos" not in __all__:  # named sosfreqz before scipy 1.15
    freqz_sos = globals()["sosfreqz"]
    __all__.append("freqz_sos")
