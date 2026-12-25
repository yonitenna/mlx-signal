"""Functions added on top of the original library: parity, edge cases, large sizes."""

import mlx.core as mx
import numpy as np
import pytest
import scipy.fft
import scipy.signal as sps

import mlx_signal_processing as sig
from _utils import as_np, assert_close
from fuzz_scipy import CASES, run_one
from mlx_signal_processing import _fft_core


@pytest.mark.skipif(
    tuple(int(v) for v in scipy.__version__.split(".")[:2]) < (1, 17),
    reason="older scipy lacks some options and differs in edge cases",
)
@pytest.mark.parametrize("name", list(CASES))
def test_random_cases_match_scipy(name):
    for seed in range(40):
        msg = run_one(name, seed)
        assert msg is None, msg


# ---- FFT lengths that MLX's Metal backend cannot run directly ----


@pytest.mark.parametrize("n", [(1 << 19) + 1, 1_000_000, (1 << 20) + 2, 1 << 21])
def test_large_fft_lengths(rng, n):
    x = rng.standard_normal(n).astype(np.float32)
    z = (x + 1j * rng.standard_normal(n)).astype(np.complex64)
    assert_close(_fft_core.fft(mx.array(z)), scipy.fft.fft(z.astype(complex)))
    assert_close(_fft_core.rfft(mx.array(x)), scipy.fft.rfft(x.astype(float)))
    spec = z[: n // 2 + 1]
    assert_close(_fft_core.irfft(mx.array(spec), n), scipy.fft.irfft(spec.astype(complex), n))
    assert_close(sig.fft.dct(x), scipy.fft.dct(x.astype(float)), atol_frac=2e-5)


def test_large_axis_inside_nd_fft(rng):
    x = rng.standard_normal((2, (1 << 19) + 2)).astype(np.float32)
    assert_close(sig.fft.ihfft2(x), scipy.fft.ihfft2(x.astype(float)))
    assert_close(sig.fft.hfft2(sig.fft.ihfft2(x), s=x.shape), x)


def test_fft_rejects_bad_arguments():
    x = np.ones(8, np.float32)
    with pytest.raises(ValueError):
        sig.fft.hfft2(x[None], norm="nope")
    with pytest.raises(ValueError):
        sig.fft.dct(x, n=0)
    with pytest.raises(ValueError):
        sig.fft.hfftn(x, axes=[0, 0])
    with pytest.raises(TypeError):
        sig.fft.ihfftn(x.astype(np.complex64))
    with pytest.raises(ValueError):
        sig.fft.dct(x[:1], type=1)


def test_istft_ignores_imaginary_dc_and_nyquist(rng):
    z = (rng.standard_normal((129, 20)) + 1j * rng.standard_normal((129, 20))).astype(np.complex64)
    for nperseg in (256, 250):
        zz = z[: nperseg // 2 + 1]
        assert_close(sig.istft(zz, nperseg=nperseg)[1], sps.istft(zz, nperseg=nperseg)[1])


# ---- extras ----


def test_order_filter_honors_gaps_in_1d(rng):
    x = rng.standard_normal(50).astype(np.float32)
    dom = np.array([1, 0, 0, 1, 1])
    p = np.pad(x, 2)
    want = [np.sort(p[i : i + 5][dom > 0])[1] for i in range(50)]
    np.testing.assert_array_equal(as_np(sig.order_filter(x, dom, 1)), want)


def test_medfilt_chunks_agree(rng, monkeypatch):
    from mlx_signal_processing import extras

    x = rng.standard_normal((40, 50)).astype(np.float32)
    whole = as_np(sig.medfilt2d(x, 5))
    monkeypatch.setattr(extras, "_RANK_CHUNK", 1000)
    np.testing.assert_array_equal(as_np(sig.medfilt2d(x, 5)), whole)


def test_convolve2d_large_kernel_uses_fft(rng):
    x = rng.standard_normal((90, 80)).astype(np.float32)
    k = rng.standard_normal((41, 37)).astype(np.float32)
    for boundary in ("fill", "wrap", "symm"):
        assert_close(sig.convolve2d(x, k, "same", boundary), sps.convolve2d(x, k, "same", boundary))


def test_lombscargle_exact_phase_at_epoch_seconds(rng):
    t = 1.7e9 + np.sort(rng.uniform(0, 1e5, 400))
    y = np.sin(2 * np.pi * 3.7 * t).astype(np.float32)
    f = 2 * np.pi * np.linspace(3.69999, 3.70001, 201)
    assert_close(sig.lombscargle(t, y, f), sps.lombscargle(t, y, f), rtol=1e-3, atol_frac=1e-4)


def test_czt_spiral_contour(rng):
    x = rng.standard_normal(300).astype(np.float32)
    kw = dict(m=200, w=0.99 * np.exp(-0.01j), a=1.01)
    assert_close(sig.czt(x, **kw), sps.czt(x.astype(float), **kw))
    assert sig.CZT(8).points().dtype == np.complex128


@pytest.mark.parametrize("wavelet", ["ricker", "morlet2"])
def test_cwt_matches_definition(rng, wavelet):
    x = rng.standard_normal(301).astype(np.float32)
    fn = getattr(sig, wavelet)
    widths = [1, 2, 7, 31, 60]
    out = as_np(sig.cwt(x, fn, widths))
    for row, w in zip(out, widths, strict=True):
        h = np.conj(as_np(fn(min(10 * w, 301), w)))[::-1]
        assert_close(row, np.convolve(x, h, "same"))


def test_wavelets():
    np.testing.assert_allclose(as_np(sig.qmf([1.0, 2.0, 3.0])), [3, -2, 1])
    assert as_np(sig.ricker(101, 4.0)).argmax() == 50
    assert as_np(sig.morlet(64)).dtype == np.complex64


# ---- CPU functions ----


def test_design_stays_float64_and_feeds_the_gpu_filters(rng):
    sos = sig.butter(4, 0.2, output="sos")
    assert isinstance(sos, np.ndarray) and sos.dtype == np.float64
    x = rng.standard_normal(5000).astype(np.float32)
    assert_close(sig.sosfiltfilt(sos, x), sps.sosfiltfilt(sos, x.astype(float)))
    w, h = sig.freqz(mx.array([1.0, 0.5]), worN=16)
    np.testing.assert_allclose(h, sps.freqz([1, 0.5], worN=16)[1])
    assert sig.freqz_sos(sos)[1].dtype == np.complex128


def test_waveforms_keep_phase_on_long_time_axes():
    t = np.arange(3_000_000, 3_001_000) / 1000.0
    got = sig.chirp(t, 1.0, 4000.0, 200.0)
    assert isinstance(got, mx.array)
    np.testing.assert_allclose(as_np(got), sps.chirp(t, 1, 4000, 200), atol=1e-6)


def test_unrepresentable_systems_fall_back_loudly(rng):
    x = rng.standard_normal(4000).astype(np.float32)
    unstable = np.array([1.0, -1.5])
    with sig.config_context(dispatch="mlx"), pytest.raises(NotImplementedError):
        sig.deconvolve(x, unstable)
    cfg = dict(dispatch="auto", gpu_min_size=1, warn_on_fallback=True)
    with sig.config_context(**cfg), pytest.warns(sig.FallbackWarning):
        sig.dlsim(([[1.0]], [[1.0]], [[1.0]], [[0.0]], 1), x)
    with sig.config_context(**cfg), pytest.warns(sig.FallbackWarning):
        assert_close(sig.cspline1d(x[:9]), sps.cspline1d(x[:9].astype(float)))


@pytest.mark.parametrize("fn", ["fft", "ifft", "rfft", "irfft"])
def test_fft_off_the_last_axis(rng, fn):
    # lengths where MLX 0.33's strided Metal FFT returns garbage, and neighbours
    import scipy.fft

    for n in (512, 866, 915, 1016, 1154, 1270, 1308, 1544, 1016 + 150, 1203 + 150, 1281 + 150):
        x = rng.standard_normal((2, n, 3))
        if fn == "irfft":
            x = scipy.fft.rfft(x, axis=1)
        elif fn[0] != "r":
            x = x + 1j * rng.standard_normal(x.shape)
        x32 = x.astype(np.complex64 if np.iscomplexobj(x) else np.float32)
        for size in (None, n):  # irfft's default length is 2 * (n // 2)
            want = getattr(scipy.fft, fn)(x, size, axis=1)
            assert_close(getattr(_fft_core, fn)(mx.array(x32), size, axis=1), want)
        want = getattr(scipy.fft, fn)(x, n - 150, axis=1)  # cropped input
        assert_close(getattr(_fft_core, fn)(mx.array(x32), n - 150, axis=1), want)


@pytest.mark.parametrize("cols", [1, 2, 4, 5, 64])
def test_matmul_is_full_precision(rng, cols):
    from mlx_signal_processing._array import matmul

    a, b = rng.random((70, 90)), rng.random((90, cols))
    got = as_np(matmul(mx.array(a.astype(np.float32)), mx.array(b.astype(np.float32))))
    np.testing.assert_allclose(got, a @ b, rtol=2e-6)


def test_unit_impulse():
    np.testing.assert_array_equal(as_np(sig.unit_impulse(7, "mid")), sps.unit_impulse(7, "mid"))
    np.testing.assert_array_equal(as_np(sig.unit_impulse((3, 4), 1)), sps.unit_impulse((3, 4), 1))


def test_chirp_phase_after_a_million_cycles():
    t = 1000 + np.arange(5000) / 48000.0
    want = sps.chirp(t, 1000.0, 2000.0, 1500.0)
    np.testing.assert_allclose(as_np(sig.chirp(t, 1000.0, 2000.0, 1500.0)), want, atol=2e-5)


CUPY_SIGNAL = """
BadCoefficients CZT StateSpace TransferFunction ZerosPolesGain ZoomFFT abcd_normalize argrelextrema
argrelmax argrelmin band_stop_obj bilinear bilinear_zpk bode buttap butter buttord cheb1ap cheb1ord
cheb2ap cheb2ord cheby1 cheby2 check_COLA check_NOLA chirp choose_conv_method coherence
cont2discrete convolve convolve2d correlate correlate2d correlation_lags csd cspline1d
cspline1d_eval cspline2d cwt czt czt_points dbode decimate deconvolve detrend dfreqresp dimpulse
dlsim dlti dstep ellip ellipap ellipord fftconvolve filtfilt find_peaks findfreqs firls firwin
firwin2 freqresp freqs freqs_zpk freqz freqz_sos freqz_zpk gammatone gauss_spline gausspulse
get_window group_delay hilbert hilbert2 iircomb iirdesign iirfilter iirnotch iirpeak impulse invres
invresz istft kaiser_atten kaiser_beta kaiserord lfilter lfilter_zi lfiltic lombscargle lp2bp
lp2bp_zpk lp2bs lp2bs_zpk lp2hp lp2hp_zpk lp2lp lp2lp_zpk lsim lti max_len_seq medfilt medfilt2d
minimum_phase morlet morlet2 normalize oaconvolve order_filter peak_prominences peak_widths
periodogram place_poles qmf qspline1d qspline1d_eval qspline2d resample resample_poly residue
residuez ricker savgol_coeffs savgol_filter sawtooth sepfir2d sos2tf sos2zpk sosfilt sosfilt_zi
sosfiltfilt sosfreqz spectrogram spline_filter square ss2tf ss2zpk step stft sweep_poly
symiirorder1 symiirorder2 tf2sos tf2ss tf2zpk unique_roots unit_impulse upfirdn vectorstrength
welch wiener zoom_fft zpk2sos zpk2ss zpk2tf
""".split()


def test_every_cupyx_signal_name_exists():
    assert [n for n in CUPY_SIGNAL if not hasattr(sig, n)] == []


def test_windows_module():
    assert_close(sig.windows.kaiser(64, 8.0), sps.windows.kaiser(64, 8.0))
    in_mlx = {"bartlett", "blackman", "hamming", "hann"}
    assert {n for n in sps.windows.__all__ if not hasattr(sig.windows, n)} == in_mlx


def test_does_not_duplicate_mlx():
    assert not set(sig.fft.__all__) & set(dir(mx.fft))
    # same names, different functions: N-D scipy convolution and a square wave
    assert {n for n in sig.__all__ if hasattr(mx, n)} == {"convolve", "fft", "square"}
