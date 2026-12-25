"""scipy.signal design and analysis functions, which stay on the CPU.

Filter design, conversions, frequency responses and LTI helpers work on a
handful of coefficients. float32 would damage them (a stable filter can become
unstable), and launching a GPU kernel costs more than the whole computation.
scipy computes them in float64 and the result stays a float64 NumPy array:
pass it straight to :func:`sosfilt`, :func:`lfilter` and friends.

Names the installed scipy does not have are skipped.
"""

from __future__ import annotations

import functools

import mlx.core as mx
import scipy.signal as sps

from ._array import to_numpy

_DESIGN = """
abcd_normalize band_stop_obj bilinear bilinear_zpk bode buttap butter buttord cheb1ap cheb1ord
cheb2ap cheb2ord cheby1 cheby2 check_COLA check_NOLA choose_conv_method cont2discrete dbode
dfreqresp dimpulse dstep ellip ellipap ellipord findfreqs firls freqresp freqs freqs_zpk
freqz freqz_sos freqz_zpk gammatone gauss_spline group_delay iircomb iirdesign iirfilter iirnotch
iirpeak impulse invres invresz kaiser_atten kaiser_beta kaiserord lfilter_zi lfiltic lp2bp
lp2bp_zpk lp2bs lp2bs_zpk lp2hp lp2hp_zpk lp2lp lp2lp_zpk max_len_seq minimum_phase normalize
place_poles residue residuez savgol_coeffs sos2tf sos2zpk sosfilt_zi sosfreqz ss2tf ss2zpk step
tf2sos tf2ss tf2zpk unique_roots zpk2sos zpk2ss zpk2tf
""".split()
_CLASSES = "BadCoefficients StateSpace TransferFunction ZerosPolesGain dlti lti".split()


def _np_args(args, kwargs):
    """MLX arrays (also inside tuples such as (b, a) systems) to NumPy."""

    def conv(v):
        if isinstance(v, mx.array):
            return to_numpy(v)
        if type(v) in (tuple, list):
            return type(v)(conv(i) for i in v)
        return v

    return [conv(a) for a in args], {k: conv(v) for k, v in kwargs.items()}


def _wrap(name):
    fn = getattr(sps, name)

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        args, kwargs = _np_args(args, kwargs)
        return fn(*args, **kwargs)

    return wrapper


__all__ = []
for _n in _DESIGN:
    if hasattr(sps, _n):
        globals()[_n] = _wrap(_n)
        __all__.append(_n)
for _n in _CLASSES:
    if hasattr(sps, _n):
        globals()[_n] = getattr(sps, _n)
        __all__.append(_n)
if "freqz_sos" not in __all__:  # named sosfreqz before scipy 1.15
    freqz_sos = globals()["sosfreqz"]
    __all__.append("freqz_sos")
