"""Check the library's FFT wrappers against scipy at every short length and random long ones.

    python tests/sweep_fft.py [--max 4096] [--long 150]

Random-shape fuzzing rarely lands on the few lengths a GPU FFT gets wrong, so
this walks through them. Prints each wrong case; exits 1 if there is any.
"""

import argparse
import sys

import mlx.core as mx
import numpy as np
import scipy.fft

from mlx_signal_processing import _fft_core


def check(rng, n, shape, axis, crop):
    if crop:
        shape = tuple(v + crop if v == n else v for v in shape)
    x = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)
    half = scipy.fft.rfft(x.real, axis=axis)
    inputs = {"fft": (x, n), "ifft": (x, n), "rfft": (x.real, n), "irfft": (half, n)}
    bad = 0
    for name, (a, *args) in inputs.items():
        ref = getattr(scipy.fft, name)(a, *args, axis=axis)
        got = np.array(getattr(_fft_core, name)(mx.array(a), *args, axis=axis))
        err = np.abs(got - ref).max() / np.abs(ref).max()
        if not err < 2e-5:
            bad += 1
            print(f"{name} n={n} shape={shape} axis={axis}: error {err:.2e}", flush=True)
    return bad


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--max", type=int, default=4096)
    p.add_argument("--long", type=int, default=150)
    a = p.parse_args()
    rng = np.random.default_rng(0)
    bad = count = 0
    lengths = [*range(2, a.max + 1)]
    lengths += [int(2**e) for e in rng.uniform(12, 19.5, a.long)]
    for n in lengths:
        for shape, axis in (((n, 3), 0), ((2, n), -1)):
            bad += check(rng, n, shape, axis, 0) + check(rng, n, shape, axis, 7)
            count += 8
    print(f"{count} transforms, {bad} wrong")
    return bad > 0


if __name__ == "__main__":
    sys.exit(main())
