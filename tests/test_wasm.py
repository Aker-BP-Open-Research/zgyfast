"""The WebAssembly build (js/pkg, built with wasm-pack) must match the native build."""
import json
import pathlib
import shutil
import subprocess

import numpy as np
import pytest

import zgyfast

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "tests" / "data"
pytestmark = pytest.mark.skipif(
    not shutil.which("node") or not (ROOT / "js/pkg/zgyfast_bg.wasm").exists(),
    reason="needs node and `wasm-pack build` output in js/pkg",
)


@pytest.mark.parametrize("snr", [None, 30])
def test_wasm_matches_native(tmp_path, snr):
    src = DATA / "small-32bit_rotated.zgy"
    out = tmp_path / "wasm.zgy"
    args = ["node", str(ROOT / "js/check.mjs"), str(src), str(out)] + ([str(snr)] if snr else [])
    info = json.loads(subprocess.run(args, check=True, capture_output=True, text=True).stdout)

    with zgyfast.SeismicReader(src) as r:
        assert info["size"] == [r.n_ilines, r.n_xlines, r.n_samples]
        np.testing.assert_array_equal(info["ilines"], r.ilines)
        np.testing.assert_array_equal(info["samples"], r.samples)
        np.testing.assert_array_equal(np.reshape(info["corners"], (4, 2)), r.corners)
        f32 = lambda v: np.asarray(v, dtype=np.float32)  # noqa: E731
        np.testing.assert_array_equal(f32(info["volume"]), r.read_volume().ravel())
        np.testing.assert_array_equal(f32(info["inline1"]), r.read_inline(1).ravel())
        np.testing.assert_array_equal(f32(info["crossline2"]), r.read_crossline(2).ravel())
        np.testing.assert_array_equal(f32(info["zslice3"]), r.read_zslice(3).ravel())
        np.testing.assert_array_equal(f32(info["trace4"]), r.get_trace(4))
        np.testing.assert_array_equal(f32(info["sub"]), r.read_subvolume(1, 3, 0, 2, 10, 20).ravel())

    i, j, k = np.meshgrid(np.arange(70), np.arange(80), np.arange(90), indexing="ij")
    data = (((7 * i + 13 * j + 3 * k) % 101) - 50).astype(np.float32)
    native = tmp_path / "native.zgy"
    with zgyfast.SeismicWriter(native, data.shape, 0, 4, (100, 200), (1, 2),
                               [(0, 0), (700, 0), (0, 1600), (700, 1600)], snr=snr) as w:
        w.write_volume(data)
    a, b = zgyfast.ZgyReader(str(out)), zgyfast.ZgyReader(str(native))
    assert a.nlods == b.nlods == 2
    for lod in range(a.nlods):
        size = tuple((n + (1 << lod) - 1) >> lod for n in data.shape)
        np.testing.assert_array_equal(a.read((0, 0, 0), size, lod), b.read((0, 0, 0), size, lod))
    assert a.statistics == b.statistics and a.histogram == b.histogram
    if not snr:
        np.testing.assert_array_equal(a.read((0, 0, 0), data.shape), data)
