"""Line, slice and trace reads (brick cache paths) equal slices of the full volume."""
import numpy as np
import pytest

import zgyfast


@pytest.mark.parametrize("snr", [None, 30])
def test_slices_equal_volume(tmp_path, snr):
    rng = np.random.default_rng(0)
    data = rng.normal(0, 100, (150, 140, 130)).astype(np.float32)
    fn = tmp_path / "v.zgy"
    with zgyfast.SeismicWriter(fn, data.shape, 0, 4, (1, 1), (1, 1), snr=snr) as w:
        w.write_volume(data)
    with zgyfast.SeismicReader(fn) as r:
        cube = r.read_volume()
        if snr is None:
            np.testing.assert_array_equal(cube, data)
        for _ in range(2):  # second pass reads from the cache
            for n in range(r.n_ilines):
                np.testing.assert_array_equal(r.read_inline(n), cube[n])
            for n in range(r.n_xlines):
                np.testing.assert_array_equal(r.read_crossline(n), cube[:, n])
            for n in range(r.n_samples):
                np.testing.assert_array_equal(r.read_zslice(n), cube[:, :, n])
        for t in rng.integers(0, r.tracecount, 50):
            np.testing.assert_array_equal(r.get_trace(int(t)), cube.reshape(-1, r.n_samples)[t])
        np.testing.assert_array_equal(r.read_subvolume(3, 99, 60, 70, 5, 129), cube[3:99, 60:70, 5:129])


@pytest.mark.parametrize("kw", [{}, {"snr": 30}, {"datatype": "int8", "datarange": (-300, 300)}])
@pytest.mark.parametrize("lod", [0, 1])
def test_read_traces_equal_volume(tmp_path, kw, lod):
    rng = np.random.default_rng(1)
    data = rng.normal(0, 100, (150, 140, 130)).astype(np.float32)
    data[:64, :64] = 7.0  # constant bricks
    fn = tmp_path / "t.zgy"
    with zgyfast.SeismicWriter(fn, data.shape, 0, 4, (1, 1), (1, 1), **kw) as w:
        w.write_volume(data)
    r = zgyfast.ZgyReader(str(fn))
    size = [(s + (1 << lod) - 1) >> lod for s in r.size]
    cube = r.read((0, 0, 0), tuple(size), lod)
    ij = np.stack([rng.integers(0, size[0], 300), rng.integers(0, size[1], 300)], axis=1)
    for k0, nk in [(0, size[2]), (5, size[2] - 10), (size[2] - 1, 1)]:
        got = r.read_traces(ij, k0, nk, lod)
        np.testing.assert_array_equal(got, cube[ij[:, 0], ij[:, 1], k0:k0 + nk])
    with pytest.raises(ValueError):
        r.read_traces(np.array([[size[0], 0]]), 0, 1, lod)
