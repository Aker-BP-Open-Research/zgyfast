"""Writer output is all-or-nothing; writes in any order; forked workers do not hang."""
import multiprocessing as mp
import subprocess
import sys

import numpy as np
import pytest

import zgyfast

SHAPE = (130, 70, 100)


def data():
    return np.random.default_rng(0).normal(0, 100, SHAPE).astype(np.float32)


def test_tmp_file_renamed_on_close(tmp_path):
    fn = tmp_path / "out.zgy"
    with zgyfast.SeismicWriter(fn, SHAPE, 0, 4, (1, 1), (1, 1)) as w:
        w.write_volume(data())
        assert (tmp_path / "out.zgy.tmp").exists() and not fn.exists()
    assert fn.exists() and not (tmp_path / "out.zgy.tmp").exists()
    np.testing.assert_array_equal(zgyfast.tools.cube(fn), data())


def test_exception_keeps_old_output(tmp_path):
    fn = tmp_path / "out.zgy"
    fn.write_bytes(b"old")
    with pytest.raises(RuntimeError):
        with zgyfast.SeismicWriter(fn, SHAPE, 0, 4, (1, 1), (1, 1)) as w:
            w.write_subvolume(data()[:64], 0, 0, 0)
            raise RuntimeError
    assert fn.read_bytes() == b"old" and not (tmp_path / "out.zgy.tmp").exists()


def test_killed_writer_leaves_no_output(tmp_path):
    fn = tmp_path / "out.zgy"
    subprocess.run([sys.executable, "-c", f"""
import os, numpy as np, zgyfast
w = zgyfast.SeismicWriter({str(fn)!r}, (64, 64, 64), 0, 4, (1, 1), (1, 1))
w.write_volume(np.ones((64, 64, 64), np.float32))
os._exit(1)
"""], check=False)
    assert not fn.exists()


@pytest.mark.parametrize("kw", [{}, {"snr": 30}, {"datatype": "int16", "datarange": (-500, 500)}])
def test_line_by_line_equals_whole(tmp_path, kw):
    d = data()
    whole, lines = tmp_path / "whole.zgy", tmp_path / "lines.zgy"
    with zgyfast.SeismicWriter(whole, SHAPE, 0, 4, (1, 1), (1, 1), **kw) as w:
        w.write_volume(d)
    with zgyfast.SeismicWriter(lines, SHAPE, 0, 4, (1, 1), (1, 1), **kw) as w:
        for j in range(SHAPE[1]):  # crosslines: every write is unaligned in two bricks
            w.write_subvolume(d[:, j:j + 1], 0, j, 0)
    np.testing.assert_array_equal(zgyfast.tools.cube(lines), zgyfast.tools.cube(whole))


def _sum(fn):
    return float(zgyfast.tools.cube(fn).sum())


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no fork()")
@pytest.mark.filterwarnings("ignore:This process .* is multi-threaded:DeprecationWarning")
def test_fork_after_parallel_read(tmp_path):
    fn = tmp_path / "v.zgy"
    with zgyfast.SeismicWriter(fn, SHAPE, 0, 4, (1, 1), (1, 1)) as w:
        w.write_volume(data())
    want = _sum(fn)  # starts the thread pool in this process
    with mp.get_context("fork").Pool(2) as p:
        assert p.map_async(_sum, [fn, fn]).get(timeout=60) == [want, want]


def test_fractional_annotation(tmp_path):
    fn = tmp_path / "a.zgy"
    with zgyfast.SeismicWriter(fn, (8, 8, 8), 0, 4, (1, 1), (0.5, 1)) as w:
        w.write_volume(np.zeros((8, 8, 8), np.float32))
    with zgyfast.SeismicReader(fn) as r:
        np.testing.assert_array_equal(r.ilines, 1 + 0.5 * np.arange(8))
        assert r.read_inline_number(1.5).shape == (8, 8)
