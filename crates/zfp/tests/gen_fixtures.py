"""Generate zfpy fixtures for the Rust tests.

Run: .venv/bin/python tests/gen_fixtures.py

Each manifest line: <stream> <input> <param> <shape> <fnv1a64 of zfpy decode>
- <stream>: zfpy.compress_numpy output.
- <input>: reversible stream that holds the exact input array (or '-'),
  used to check that the Rust encoder makes the same bytes.
- <param>: pN (precision N), rev, rate=R, tol=T.
- <shape>: numpy shape, 'x' separated.
- hash: FNV-1a 64 over the little-endian f32 bytes of the zfpy decode
  (int32 decodes are converted to float32 first).
"""
import pathlib

import numpy as np
import zfpy

OUT = pathlib.Path(__file__).parent / "fixtures"
rng = np.random.default_rng(1234)


def fnv1a64(b: bytes) -> int:
    h = 0xCBF29CE484222325
    for c in b:
        h ^= c
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def fnv_array(a: np.ndarray) -> str:
    return f"{fnv1a64(np.ascontiguousarray(a, dtype='<f4').tobytes()):016x}"


def smooth(shape):
    grids = np.meshgrid(*[np.arange(n, dtype=np.float64) for n in shape], indexing="ij")
    out = np.zeros(shape)
    for _ in range(6):
        k = rng.uniform(0.02, 0.4, size=len(shape))
        ph = rng.uniform(0, 2 * np.pi)
        out += rng.uniform(0.5, 2) * np.sin(sum(ki * g for ki, g in zip(k, grids)) + ph)
    return (out * 100.0).astype(np.float32)


def seismic(shape):
    # traces along the last axis: reflectivity convolved with a Ricker wavelet
    t = np.arange(-16, 17)
    f = 0.08
    ricker = (1 - 2 * (np.pi * f * t) ** 2) * np.exp(-((np.pi * f * t) ** 2))
    refl = rng.standard_normal(shape) * (rng.random(shape) < 0.1)
    out = np.apply_along_axis(lambda r: np.convolve(r, ricker, mode="same"), -1, refl)
    return np.round(out * 3000.0).astype(np.float32)  # int16-like amplitudes


def noise(shape):
    return rng.standard_normal(shape).astype(np.float32)


def mixed(shape):
    mag = 10.0 ** rng.uniform(-30, 30, size=shape)
    return (rng.standard_normal(shape) * mag).astype(np.float32)


def tiny(shape):
    # block maxima below 2^-98: exercises ZFP's overflowing scale factor
    a = (rng.standard_normal(shape) * 1e-33).astype(np.float32)
    a.flat[::7] = 0.0
    return a


def zeros(shape):
    a = np.zeros(shape, np.float32)
    a.flat[::5] = -0.0  # negative zeros: not reversible by block-float path
    return a


lines = []


def add(name, arr, params, encode_check=True):
    rev = zfpy.compress_numpy(arr)
    assert np.array_equal(zfpy.decompress_numpy(rev).view(np.uint32), arr.view(np.uint32))
    shape = "x".join(map(str, arr.shape))
    inp = f"{name}.rev.zfp"
    (OUT / inp).write_bytes(rev)
    for p in params:
        if p == "rev":
            fname, stream = inp, rev
        else:
            kind, val = p.split("=") if "=" in p else ("p", p[1:])
            kw = dict(precision=int(val)) if kind == "p" else {kind.replace("tol", "tolerance"): float(val)}
            stream = zfpy.compress_numpy(arr, **kw)
            fname = f"{name}.{p}.zfp"
            (OUT / fname).write_bytes(stream)
        dec = zfpy.decompress_numpy(stream).astype(np.float32)
        enc = inp if (encode_check and arr.ndim == 3 and arr.dtype == np.float32 and (p == "rev" or p.startswith("p"))) else "-"
        lines.append(f"{fname} {enc} {p} {shape} {fnv_array(dec)}")


PRECS = ["p4", "p8", "p12", "p16", "p20"]
add("smooth64", smooth((64, 64, 64)), PRECS + ["rev", "rate=4", "tol=0.01"])
add("smooth16", smooth((16, 16, 16)), ["p0", "p32", "p64", "rev"])
add("seismic64", seismic((64, 64, 64)), ["p8", "p16", "rev"])
add("noise_5x7x9", noise((5, 7, 9)), PRECS + ["rev", "p32", "rate=1", "rate=0.25", "rate=16", "tol=0.001"])
add("mixed_9x6x11", mixed((9, 6, 11)), PRECS + ["rev", "p32", "tol=1e-20"])
add("tiny_8x8x8", tiny((8, 8, 8)), PRECS + ["rev"])
add("zeros_6x5x4", zeros((6, 5, 4)), PRECS + ["rev", "rate=2"])
add("smooth_1x1x13", smooth((1, 1, 13)), PRECS + ["rev"])
add("smooth_13x1x2", smooth((13, 1, 2)), PRECS + ["rev"])
# 1D / 2D (decode only)
add("smooth1d_37", smooth((37,)), ["p12", "rev", "rate=8", "tol=0.1"])
add("noise2d_10x13", noise((10, 13)), ["p12", "rev", "rate=8", "tol=0.1"])


# int32 (decode only)
def add_int(name, arr, params):
    shape = "x".join(map(str, arr.shape))
    for p in params:
        kw = {} if p == "rev" else dict(precision=int(p[1:]))
        stream = zfpy.compress_numpy(arr, **kw)
        fname = f"{name}.{p}.zfp"
        (OUT / fname).write_bytes(stream)
        lines.append(f"{fname} - {p} {shape} {fnv_array(zfpy.decompress_numpy(stream).astype(np.float32))}")


add_int("int3d_6x9x7", rng.integers(-5000, 5000, size=(6, 9, 7), dtype=np.int32), ["p16", "rev", "p32"])

(OUT / "manifest.txt").write_text("\n".join(lines) + "\n")
print(len(lines), "fixtures")
