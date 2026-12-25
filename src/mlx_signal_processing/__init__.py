"""mlx-signal: Metal/MLX-accelerated signal processing for Apple Silicon.

A scipy.signal-compatible API where the heavy lifting (batched FFTs, polyphase
resampling, FFT convolution) runs on the GPU through MLX. Inputs can be NumPy
or MLX arrays; outputs are MLX arrays in unified memory, so ``np.array(result)``
is cheap and feeding an MLX model requires zero copies.
"""

from . import _host, fft, splines, systems, waveforms, windows
from ._config import (
    Config,
    DowncastWarning,
    FallbackWarning,
    config_context,
    get_config,
    set_config,
)
from ._fft import next_fast_len
from ._host import *  # noqa: F403 - names depend on the installed scipy
from .convolution import convolve, correlate, correlation_lags, fftconvolve, oaconvolve
from .extras import (
    CZT,
    ZoomFFT,
    convolve2d,
    correlate2d,
    cwt,
    czt,
    czt_points,
    detrend,
    hilbert2,
    lombscargle,
    medfilt,
    medfilt2d,
    morlet,
    morlet2,
    order_filter,
    qmf,
    ricker,
    savgol_filter,
    sepfir2d,
    wiener,
    zoom_fft,
)
from .filtering import filtfilt, firwin, firwin2, hilbert, lfilter, sosfilt, sosfiltfilt
from .peaks import (
    argrelextrema,
    argrelmax,
    argrelmin,
    find_peaks,
    peak_prominences,
    peak_widths,
)
from .resampling import decimate, resample, resample_poly, upfirdn
from .spectral import coherence, csd, istft, periodogram, spectrogram, stft, welch
from .splines import *  # noqa: F403
from .systems import *  # noqa: F403
from .waveforms import *  # noqa: F403
from .windows import get_window

__version__ = "0.1.1"

__all__ = [
    "CZT",
    "ZoomFFT",
    "convolve2d",
    "correlate2d",
    "cwt",
    "czt",
    "czt_points",
    "detrend",
    "fft",
    "hilbert2",
    "lombscargle",
    "medfilt",
    "medfilt2d",
    "morlet",
    "morlet2",
    "order_filter",
    "qmf",
    "ricker",
    "savgol_filter",
    "sepfir2d",
    "wiener",
    "windows",
    "zoom_fft",
    "Config",
    "DowncastWarning",
    "FallbackWarning",
    "argrelextrema",
    "argrelmax",
    "argrelmin",
    "coherence",
    "convolve",
    "config_context",
    "correlate",
    "decimate",
    "correlation_lags",
    "csd",
    "filtfilt",
    "fftconvolve",
    "firwin",
    "firwin2",
    "find_peaks",
    "get_config",
    "get_window",
    "hilbert",
    "istft",
    "lfilter",
    "next_fast_len",
    "oaconvolve",
    "peak_prominences",
    "peak_widths",
    "periodogram",
    "resample",
    "resample_poly",
    "set_config",
    "sosfilt",
    "sosfiltfilt",
    "spectrogram",
    "stft",
    "upfirdn",
    "welch",
]
__all__ += _host.__all__ + splines.__all__ + systems.__all__ + waveforms.__all__
