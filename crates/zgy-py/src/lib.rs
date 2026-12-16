//! Python bindings: thin wrappers around zgy::Reader and zgy::Writer.

use numpy::{
    ndarray::{Array2, Array3},
    IntoPyArray, PyArray2, PyArray3, PyReadonlyArray2, PyReadonlyArray3, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyIOError, PyValueError};
use pyo3::prelude::*;
use std::sync::RwLock;

mod http;

fn err(e: zgy::Error) -> PyErr {
    match e {
        zgy::Error::Io(e) => PyIOError::new_err(e.to_string()),
        e => PyValueError::new_err(e.to_string()),
    }
}

fn closed() -> PyErr {
    PyValueError::new_err("ZGY file is closed")
}

type T3<T> = (T, T, T);

/// Array argument of `ZgyWriter.write`.
#[derive(FromPyObject)]
enum Samples<'py> {
    F32(PyReadonlyArray3<'py, f32>),
    I8(PyReadonlyArray3<'py, i8>),
    I16(PyReadonlyArray3<'py, i16>),
}

fn contiguous<'a, T: numpy::Element>(
    a: &'a PyReadonlyArray3<'_, T>,
) -> PyResult<(&'a [T], [usize; 3])> {
    let s = a.shape();
    let slice = a
        .as_slice()
        .map_err(|_| PyValueError::new_err("data must be C-contiguous"))?;
    Ok((slice, [s[0], s[1], s[2]]))
}

#[pyclass(frozen)]
struct ZgyReader {
    r: RwLock<Option<zgy::Reader<Box<dyn zgy::Storage>>>>,
}

impl ZgyReader {
    fn with<R>(&self, f: impl FnOnce(&zgy::Reader<Box<dyn zgy::Storage>>) -> R) -> PyResult<R> {
        self.r.read().unwrap().as_ref().map(f).ok_or_else(closed)
    }
    fn meta<R>(&self, f: impl FnOnce(&zgy::Meta) -> R) -> PyResult<R> {
        self.with(|r| f(r.meta()))
    }
}

#[pymethods]
impl ZgyReader {
    /// Open a local path, an http(s) blob URL, or a list of blob URLs that hold the file
    /// back to back (a Seismic Store dataset). Blob URLs carry a SAS token, are public, or
    /// are read with `credential`, an object with `get_token(scope)` such as
    /// azure.identity.DefaultAzureCredential().
    #[new]
    #[pyo3(signature = (path, credential = None))]
    fn new(
        py: Python<'_>,
        path: Bound<'_, PyAny>,
        credential: Option<Py<PyAny>>,
    ) -> PyResult<Self> {
        let urls = match path.extract::<String>() {
            Ok(u) if u.starts_with("https://") || u.starts_with("http://") => Some(vec![u]),
            Ok(_) => None,
            Err(_) => path.extract::<Vec<String>>().ok(),
        };
        let s: Box<dyn zgy::Storage> = match urls {
            Some(urls) => Box::new(
                py.detach(|| http::Http::open(urls, credential))
                    .map_err(|e| err(e.into()))?,
            ),
            None if credential.is_some() => {
                return Err(PyValueError::new_err(
                    "credential is accepted only for http(s) blob URLs",
                ))
            }
            None => Box::new(std::fs::File::open(path.extract::<std::path::PathBuf>()?)?),
        };
        let r = py.detach(|| zgy::Reader::new(s)).map_err(err)?;
        Ok(ZgyReader {
            r: RwLock::new(Some(r)),
        })
    }

    /// Read float32 samples of the box `start .. start+size` at `lod`.
    #[pyo3(signature = (start, size, lod = 0))]
    fn read<'py>(
        &self,
        py: Python<'py>,
        start: T3<usize>,
        size: T3<usize>,
        lod: usize,
    ) -> PyResult<Bound<'py, PyArray3<f32>>> {
        let guard = self.r.read().unwrap();
        let r = guard.as_ref().ok_or_else(closed)?;
        let s = [size.0, size.1, size.2];
        let v = py
            .detach(|| r.read(lod, [start.0, start.1, start.2], s))
            .map_err(err)?;
        Ok(Array3::from_shape_vec(s, v).unwrap().into_pyarray(py))
    }

    /// The value of all samples of the box `start .. start+size` at `lod` if the brick
    /// table shows that they are the same, else None (as OpenZGY `readconst`; no sample
    /// data is read). `as_float`: float value, else storage value (int8/int16 code).
    #[pyo3(signature = (start, size, lod = 0, as_float = true))]
    fn readconst(
        &self,
        start: T3<usize>,
        size: T3<usize>,
        lod: usize,
        as_float: bool,
    ) -> PyResult<Option<f32>> {
        self.with(|r| {
            r.read_const(
                lod,
                [start.0, start.1, start.2],
                [size.0, size.1, size.2],
                as_float,
            )
        })?
        .map_err(err)
    }

    /// Read samples `k0 .. k0+nk` of the traces at `ij` (int array, shape (n, 2)) at `lod`.
    /// Returns float32, shape (n, nk). Each brick is decoded once; bricks are read in parallel.
    #[pyo3(signature = (ij, k0, nk, lod = 0))]
    fn read_traces<'py>(
        &self,
        py: Python<'py>,
        ij: PyReadonlyArray2<'py, i64>,
        k0: usize,
        nk: usize,
        lod: usize,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let a = ij.as_array();
        if a.ncols() != 2 {
            return Err(PyValueError::new_err("ij must have shape (n, 2)"));
        }
        let t: Vec<[usize; 2]> = a
            .rows()
            .into_iter()
            .map(|r| match (usize::try_from(r[0]), usize::try_from(r[1])) {
                (Ok(i), Ok(j)) => Ok([i, j]),
                _ => Err(PyValueError::new_err("trace indices must be >= 0")),
            })
            .collect::<PyResult<_>>()?;
        let guard = self.r.read().unwrap();
        let r = guard.as_ref().ok_or_else(closed)?;
        let v = py.detach(|| r.read_traces(lod, &t, k0, nk)).map_err(err)?;
        Ok(Array2::from_shape_vec([t.len(), nk], v)
            .unwrap()
            .into_pyarray(py))
    }

    fn close(&self, py: Python<'_>) {
        // Without the GIL: a read in another thread holds the lock and needs the GIL to finish.
        py.detach(|| *self.r.write().unwrap() = None);
    }

    #[getter]
    fn size(&self) -> PyResult<T3<usize>> {
        self.meta(|m| (m.size[0], m.size[1], m.size[2]))
    }
    #[getter]
    fn bricksize(&self) -> PyResult<T3<usize>> {
        self.meta(|m| (m.bs[0], m.bs[1], m.bs[2]))
    }
    #[getter]
    fn datatype(&self) -> PyResult<&'static str> {
        self.meta(|m| m.datatype.name())
    }
    #[getter]
    fn nlods(&self) -> PyResult<usize> {
        self.meta(|m| m.nlods())
    }
    #[getter]
    fn zstart(&self) -> PyResult<f32> {
        self.meta(|m| m.ih.orig[2])
    }
    #[getter]
    fn zinc(&self) -> PyResult<f32> {
        self.meta(|m| m.ih.inc[2])
    }
    #[getter]
    fn annotstart(&self) -> PyResult<(f32, f32)> {
        self.meta(|m| (m.ih.orig[0], m.ih.orig[1]))
    }
    #[getter]
    fn annotinc(&self) -> PyResult<(f32, f32)> {
        self.meta(|m| (m.ih.inc[0], m.ih.inc[1]))
    }
    /// World (x, y) of the four corners, or None.
    #[getter]
    fn corners(&self) -> PyResult<Option<[(f64, f64); 4]>> {
        self.meta(|m| m.corners().map(|c| c.map(|p| (p[0], p[1]))))
    }
    /// Float value range: statistics min/max (float files) or coding range (int files).
    #[getter]
    fn datarange(&self) -> PyResult<(f32, f32)> {
        self.meta(|m| {
            if m.datatype.is_int() {
                let (a, b) = m.scale();
                let (lo, hi) = m.datatype.limits();
                ((a * lo + b) as f32, (a * hi + b) as f32)
            } else {
                (m.ih.smin, m.ih.smax)
            }
        })
    }
    /// (cnt, sum, ssq, min, max) of LOD 0.
    #[getter]
    fn statistics(&self) -> PyResult<(i64, f64, f64, f32, f32)> {
        self.meta(|m| (m.ih.scnt, m.ih.ssum, m.ih.sssq, m.ih.smin, m.ih.smax))
    }
    /// (cnt, min, max, bins): bin centres of the first and last of 256 bins.
    #[getter]
    fn histogram(&self) -> PyResult<(i64, f32, f32, Vec<i64>)> {
        self.meta(|m| (m.hist.cnt, m.hist.min, m.hist.max, m.hist.bins.to_vec()))
    }
    #[getter]
    fn version(&self) -> PyResult<u32> {
        self.meta(|m| m.version)
    }
}

#[pyclass]
struct ZgyWriter {
    w: Option<zgy::Writer<std::fs::File>>,
}

#[pymethods]
impl ZgyWriter {
    #[new]
    #[pyo3(signature = (path, size, zstart, zinc, annotstart, annotinc, corners, datatype = "float", datarange = None, snr = None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        path: std::path::PathBuf,
        size: T3<usize>,
        zstart: f32,
        zinc: f32,
        annotstart: (f32, f32),
        annotinc: (f32, f32),
        corners: [(f64, f64); 4],
        datatype: &str,
        datarange: Option<(f32, f32)>,
        snr: Option<f32>,
    ) -> PyResult<Self> {
        let datatype = match datatype {
            "float" | "float32" => zgy::DataType::Float32,
            "int16" => zgy::DataType::Int16,
            "int8" => zgy::DataType::Int8,
            d => return Err(PyValueError::new_err(format!("unknown datatype {d:?}"))),
        };
        let opts = zgy::WriterOptions {
            size: [size.0, size.1, size.2],
            datatype,
            datarange: datarange.map(|r| [r.0, r.1]),
            zstart,
            zinc,
            annotstart: [annotstart.0, annotstart.1],
            annotinc: [annotinc.0, annotinc.1],
            corners: corners.map(|c| [c.0, c.1]),
            snr,
        };
        Ok(ZgyWriter {
            w: Some(zgy::Writer::create(path, &opts).map_err(err)?),
        })
    }

    /// Write a C-contiguous array at `start` (LOD 0): float32 values, or int8/int16
    /// storage values (no scaling) for a file of that type, as OpenZGY `write`.
    fn write(&mut self, py: Python<'_>, start: T3<usize>, data: Samples<'_>) -> PyResult<()> {
        let w = self.w.as_mut().ok_or_else(closed)?;
        let start = [start.0, start.1, start.2];
        match data {
            Samples::F32(a) => {
                let (s, shape) = contiguous(&a)?;
                py.detach(|| w.write(start, shape, s))
            }
            Samples::I8(a) => {
                let (s, shape) = contiguous(&a)?;
                py.detach(|| w.write_i8(start, shape, s))
            }
            Samples::I16(a) => {
                let (s, shape) = contiguous(&a)?;
                py.detach(|| w.write_i16(start, shape, s))
            }
        }
        .map_err(err)
    }

    /// Set the box `start .. start+size` (LOD 0) to `value`, as OpenZGY `writeconst`.
    /// `is_storage`: `value` is a storage value (int8/int16 code), else a float value.
    /// Bricks that the box covers completely are stored as constants, with no sample data.
    #[pyo3(signature = (start, value, size, is_storage = false))]
    fn writeconst(
        &mut self,
        py: Python<'_>,
        start: T3<usize>,
        value: f32,
        size: T3<usize>,
        is_storage: bool,
    ) -> PyResult<()> {
        let w = self.w.as_mut().ok_or_else(closed)?;
        py.detach(|| {
            w.write_const(
                [start.0, start.1, start.2],
                [size.0, size.1, size.2],
                value,
                is_storage,
            )
        })
        .map_err(err)
    }

    /// Build LODs, statistics and histogram, write the header, sync, and rename
    /// `<path>.tmp` to `path`.
    fn close(&mut self, py: Python<'_>) -> PyResult<()> {
        if let Some(mut w) = self.w.take() {
            py.detach(|| w.close()).map_err(err)?;
        }
        Ok(())
    }

    /// Stop without finishing: delete `<path>.tmp`; `path` is not changed.
    fn discard(&mut self) {
        self.w = None;
    }
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<ZgyReader>()?;
    m.add_class::<ZgyWriter>()?;
    Ok(())
}
