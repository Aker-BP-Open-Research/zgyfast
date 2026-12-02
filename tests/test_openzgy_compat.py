"""Cross-check zgyfast against OpenZGY/Python (the reference implementation).

Needs `openzgy` importable (e.g. PYTHONPATH=<pyzgy checkout>) and `zfpy` for the
compressed cases; skipped otherwise.
"""
import itertools
import pathlib

import numpy as np
import pytest

openzgy = pytest.importorskip("openzgy.api")
import zgyfast  # noqa: E402

DATA = pathlib.Path(__file__).parent / "data"
ZGY_FILES = sorted(DATA.glob("*.zgy"))


def ref_read(fn, lod=0):
    with openzgy.ZgyReader(str(fn)) as r:
        size = [(n + (1 << lod) - 1) >> lod for n in r.size]
        buf = np.zeros(size, dtype=np.float32)
        r.read((0, 0, 0), buf, lod=lod)
        return buf, r


@pytest.mark.parametrize("fn", ZGY_FILES, ids=lambda p: p.name)
def test_read_matches_openzgy(fn):
    ref, r = ref_read(fn)
    ours = zgyfast.ZgyReader(str(fn))
    assert ours.size == tuple(r.size)
    np.testing.assert_array_equal(ours.read((0, 0, 0), ours.size), ref)
    assert ours.annotstart == tuple(r.annotstart)
    assert ours.annotinc == tuple(r.annotinc)
    assert (ours.zstart, ours.zinc) == (r.zstart, r.zinc)
    np.testing.assert_allclose(ours.corners, r.corners, rtol=1e-12, atol=1e-9)
    st = r.statistics
    assert ours.statistics == (st.cnt, st.sum, st.ssq, np.float32(st.min), np.float32(st.max))


def ramp(shape, seed):
    rng = np.random.default_rng(seed)
    i, j, k = np.meshgrid(*[np.arange(n, dtype=np.float32) for n in shape], indexing="ij")
    smooth = 100 * np.sin(i / 7) * np.cos(j / 11) * np.sin(k / 5)
    return (smooth + rng.normal(0, 20, shape)).astype(np.float32)


CASES = [
    # (shape, datatype, snr, writes)  writes = list of (start, stop) boxes written in order
    ((130, 70, 100), "float", None, "whole"),
    ((101, 71, 91), "float", None, "whole"),
    ((300, 300, 40), "float", None, "whole"),
    ((130, 70, 100), "int8", None, "whole"),
    ((101, 71, 91), "int16", None, "whole"),
    ((300, 200, 40), "int8", None, "whole"),
    ((130, 70, 100), "float", 30, "whole"),
    ((101, 71, 91), "float", 20, "whole"),
    ((130, 70, 100), "float", None, "partial"),
    ((101, 71, 91), "int16", None, "partial"),
    ((40, 30, 20), "float", None, "whole"),
]


def write_ref(fn, shape, dtype, snr, boxes, data):
    from openzgy.api import SampleDataType, ZgyCompressFactory
    kw = dict(size=shape, zstart=10.0, zinc=4.0, annotstart=(100, 200), annotinc=(1, 2),
              corners=((1000, 2000), (1100, 2000), (1000, 2300), (1100, 2300)),
              datatype={"float": SampleDataType.float, "int8": SampleDataType.int8,
                        "int16": SampleDataType.int16}[dtype])
    if dtype != "float":
        kw["datarange"] = (-300, 300)
    if snr:
        kw["compressor"] = ZgyCompressFactory("ZFP", snr=snr)
    with openzgy.ZgyWriter(str(fn), **kw) as w:
        for lo, hi in boxes:
            w.write(lo, np.ascontiguousarray(data[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]))
        w.finalize()


def write_ours(fn, shape, dtype, snr, boxes, data):
    with zgyfast.SeismicWriter(fn, shape, 10.0, 4.0, (100, 200), (1, 2),
                               [(1000, 2000), (1100, 2000), (1000, 2300), (1100, 2300)],
                               datatype=dtype, datarange=(-300, 300) if dtype != "float" else None,
                               snr=snr) as w:
        for lo, hi in boxes:
            w.write_subvolume(data[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]], *lo)


def boxes_for(shape, kind):
    if kind == "whole":
        return [((0, 0, 0), shape)]
    # Unaligned pieces, an overwrite, and a never-written gap.
    a = [n // 3 for n in shape]
    return [((0, 0, 0), (a[0] + 5, shape[1], shape[2])),
            ((a[0] + 5, 0, 3), (shape[0], shape[1] - 7, shape[2])),
            ((10, 10, 10), (50, 40, 30))]


@pytest.mark.parametrize("case", CASES, ids=lambda c: f"{c[0]}-{c[1]}-snr{c[2]}-{c[3]}")
def test_write_matches_openzgy(case, tmp_path):
    shape, dtype, snr, kind = case
    if snr:
        pytest.importorskip("zfpy")
    data = ramp(shape, 1)
    if dtype == "float" and kind == "partial":
        data[5:9, :, :] = 1000.0  # widens the histogram range
    boxes = boxes_for(shape, kind)
    ref_fn, our_fn = tmp_path / "ref.zgy", tmp_path / "ours.zgy"
    write_ref(ref_fn, shape, dtype, snr, boxes, data)
    write_ours(our_fn, shape, dtype, snr, boxes, data)
    with openzgy.ZgyReader(str(ref_fn)) as r, openzgy.ZgyReader(str(our_fn)) as o:
        assert r.nlods == o.nlods
        for lod in range(r.nlods):
            size = [(n + (1 << lod) - 1) >> lod for n in shape]
            a, b = np.zeros(size, np.float32), np.zeros(size, np.float32)
            r.read((0, 0, 0), a, lod=lod)
            o.read((0, 0, 0), b, lod=lod)
            np.testing.assert_array_equal(b, a, err_msg=f"lod {lod}")
        rs, os_ = r.statistics, o.statistics
        assert os_.cnt == rs.cnt
        np.testing.assert_allclose([os_.sum, os_.ssq], [rs.sum, rs.ssq], rtol=1e-9)
        assert (os_.min, os_.max) == (rs.min, rs.max)
        rh, oh = r.histogram, o.histogram
        assert (oh.min, oh.max) == (rh.min, rh.max)
        np.testing.assert_array_equal(oh.bin, rh.bin)
        assert o.datarange == r.datarange
        np.testing.assert_allclose(o.corners, r.corners)
    # Our reader reads OpenZGY's file and our own the same way.
    np.testing.assert_array_equal(zgyfast.tools.cube(our_fn), zgyfast.tools.cube(ref_fn))
