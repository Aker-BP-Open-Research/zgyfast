"""Fast ZGY reader/writer with a pyzgy-like API. The work is done in Rust (``_native``)."""

from collections.abc import Mapping

import numpy as np

from . import tools
from ._native import ZgyReader, ZgyWriter

__all__ = ["open", "SeismicReader", "SeismicWriter", "SegyioEmulator", "ZgyReader", "ZgyWriter", "tools"]


class SeismicReader:
    """Read a ZGY file. Same methods as ``pyzgy.read.SeismicReader``.

    ``filename``: a local path, an http(s) blob URL, or a list of blob URLs (see ``ZgyReader``).
    ``credential``: for blob URLs without a SAS token, an object with ``get_token(scope)``.
    """

    def __init__(self, filename, credential=None):
        self.filehandle = ZgyReader(filename, credential)
        fh = self.filehandle
        self.n_ilines, self.n_xlines, self.n_samples = fh.size
        self.tracecount = self.n_xlines * self.n_ilines
        self.ilines = self.get_haxis(0)
        self.xlines = self.get_haxis(1)
        self.samples = np.arange(fh.zstart, fh.zstart + self.n_samples * fh.zinc, fh.zinc)
        if len(self.samples) != self.n_samples:
            self.samples = fh.zstart + fh.zinc * np.arange(self.n_samples)
        self.corners = fh.corners
        self.annotstart = fh.annotstart
        self.annotinc = fh.annotinc
        self.zinc = fh.zinc
        c = self.corners or ((0.0, 0.0),) * 4
        ni, nx = max(self.n_ilines - 1, 1), max(self.n_xlines - 1, 1)
        self.easting_inc_il = (c[1][0] - c[0][0]) / ni
        self.northing_inc_il = (c[1][1] - c[0][1]) / ni
        self.easting_inc_xl = (c[2][0] - c[0][0]) / nx
        self.northing_inc_xl = (c[2][1] - c[0][1]) / nx

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def close(self):
        self.filehandle.close()

    @staticmethod
    def coord_to_index(coord, coords, include_stop=False):
        hits = np.where(coords == coord)[0]
        if len(hits):
            return int(hits[0])
        if include_stop and len(coords) > 1 and coord == coords[-1] + (coords[-1] - coords[-2]):
            return len(coords)
        raise IndexError("Coordinate {} not in axis".format(coord))

    def get_haxis(self, idx):
        fh = self.filehandle
        axis = fh.annotstart[idx] + fh.annotinc[idx] * np.arange(fh.size[idx])
        return axis.astype(np.intc) if np.all(axis == np.round(axis)) else axis

    def _read(self, start, size):
        return self.filehandle.read(start, size)

    def read_inline_number(self, il_no):
        return self.read_inline(self.coord_to_index(il_no, self.ilines))

    def read_inline(self, il_idx):
        """Inline by ordinal, shape (n_xlines, n_samples)."""
        return self._read((il_idx, 0, 0), (1, self.n_xlines, self.n_samples))[0]

    def read_crossline_number(self, xl_no):
        return self.read_crossline(self.coord_to_index(xl_no, self.xlines))

    def read_crossline(self, xl_idx):
        """Crossline by ordinal, shape (n_ilines, n_samples)."""
        return self._read((0, xl_idx, 0), (self.n_ilines, 1, self.n_samples))[:, 0, :]

    def read_zslice_coord(self, samp_no):
        return self.read_zslice(self.coord_to_index(samp_no, self.samples))

    def read_zslice(self, z_idx):
        """Time/depth slice by ordinal, shape (n_ilines, n_xlines)."""
        return self._read((0, 0, z_idx), (self.n_ilines, self.n_xlines, 1))[:, :, 0]

    def read_subvolume(self, min_il, max_il, min_xl, max_xl, min_z, max_z):
        """Indices are ordinals; max_* is exclusive."""
        return self._read((min_il, min_xl, min_z), (max_il - min_il, max_xl - min_xl, max_z - min_z))

    def read_volume(self):
        return self.read_subvolume(0, self.n_ilines, 0, self.n_xlines, 0, self.n_samples)

    def get_trace(self, index):
        if not 0 <= index < self.tracecount:
            raise IndexError("Index {} is out of range, total traces is {}".format(index, self.tracecount))
        il, xl = divmod(index, self.n_xlines)
        return self._read((il, xl, 0), (1, 1, self.n_samples))[0, 0]

    def gen_cdp_x(self, il_coord, xl_coord):
        return self.corners[0][0] + il_coord * self.easting_inc_il + xl_coord * self.easting_inc_xl

    def gen_cdp_y(self, il_coord, xl_coord):
        return self.corners[0][1] + il_coord * self.northing_inc_il + xl_coord * self.northing_inc_xl

    def gen_trace_header(self, index):
        """SEG-Y trace header words that ZGY can recover, keyed by segyio TraceField byte."""
        if not 0 <= index < self.tracecount:
            raise IndexError("Index {} is out of range, total traces is {}".format(index, self.tracecount))
        il, xl = divmod(index, self.n_xlines)
        return {
            71: -100,  # coordinate scalar: CDP X/Y are in cm
            115: self.n_samples,
            117: int(self.zinc * 1000),
            181: int(round(100.0 * self.gen_cdp_x(il, xl))),
            185: int(round(100.0 * self.gen_cdp_y(il, xl))),
            189: int(self.annotstart[0] + il * self.annotinc[0]),
            193: int(self.annotstart[1] + xl * self.annotinc[1]),
        }


class _Accessor(Mapping):
    def __init__(self, keys, func):
        self._keys, self._func = keys, func

    def __len__(self):
        return len(self._keys)

    def __iter__(self):
        return iter(self[:])

    def __contains__(self, key):
        return key in self._keys

    def keys(self):
        return self._keys

    def values(self):
        return self[:]

    def items(self):
        return zip(self.keys(), self[:])

    def __getitem__(self, subscript):
        if isinstance(subscript, slice):
            return [self._func(i) for i in range(*subscript.indices(len(self)))]
        if subscript < 0:
            return self._func(len(self) + subscript)
        return self._func(subscript)


class _LineAccessor(_Accessor):
    """Indexed by line number; slices step in line numbers (as in pyzgy)."""

    def __getitem__(self, subscript):
        if isinstance(subscript, slice):
            k = self._keys
            step = subscript.step if subscript.step is not None else int(k[1] - k[0]) if len(k) > 1 else 1
            start = subscript.start if subscript.start is not None else int(k[0])
            stop = subscript.stop if subscript.stop is not None else int(k[-1] + 1)
            return [self._func(i) for i in range(start, stop, step)]
        return super().__getitem__(subscript)


class SegyioEmulator(SeismicReader):
    """segyio-like access: ``iline``, ``xline``, ``depth_slice``, ``trace``, ``header``."""

    def __init__(self, filename, credential=None):
        super().__init__(filename, credential)
        self.iline = _LineAccessor(self.ilines, self.read_inline_number)
        self.xline = _LineAccessor(self.xlines, self.read_crossline_number)
        self.depth_slice = _Accessor(self.samples, self.read_zslice)
        self.trace = _Accessor(range(self.tracecount), self.get_trace)
        self.header = _Accessor(range(self.tracecount), self.gen_trace_header)
        self.unstructured = False


def open(filename, mode="r", credential=None):
    if mode != "r":
        raise ValueError("only mode 'r' is supported; use SeismicWriter to write")
    return SegyioEmulator(filename, credential)


class SeismicWriter:
    """Write a ZGY file. Same arguments as ``pyzgy.write.SeismicWriter``, plus:

    datatype: "float" (default), "int16" or "int8".
    datarange: (lo, hi) float values of the lowest/highest storage value; required for int types.
    snr: ZFP compression signal-to-noise ratio in dB (float only, 10-70 typical). None = uncompressed.

    LODs, statistics and histogram are written on close, as OpenZGY does. The data goes to
    ``<filename>.tmp``, which close renames to ``filename``. If the ``with`` block ends with an
    exception, or the writer is never closed, the temporary file is deleted and ``filename``
    is not changed.
    """

    def __init__(self, filename, size, zstart, zinc, annotstart, annotinc, corners=None,
                 *, datatype="float", datarange=None, snr=None):
        assert len(size) == 3
        self._size = tuple(int(n) for n in size)
        self._filename = filename
        self.zstart, self.zinc = zstart, zinc
        self.annotstart, self.annotinc = annotstart, annotinc
        self.corners = corners or [(0, 0), (0, 0), (0, 0), (0, 0)]
        self.filehandle = ZgyWriter(str(filename), self._size, float(zstart), float(zinc),
                                    tuple(map(float, annotstart)), tuple(map(float, annotinc)),
                                    [tuple(map(float, c)) for c in self.corners],
                                    datatype=datatype, datarange=datarange, snr=snr)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type is None:
            self.close()
        else:
            self.filehandle.discard()

    def close(self):
        self.filehandle.close()

    def write_subvolume(self, data, il_start, xl_start, sample_start):
        """Write a [il, xl, sample] array with its first sample at the given indices."""
        data = np.ascontiguousarray(data, dtype=np.float32)
        self.filehandle.write((il_start, xl_start, sample_start), data)

    def write_volume(self, data):
        assert data.shape == self._size
        self.write_subvolume(data, 0, 0, 0)
