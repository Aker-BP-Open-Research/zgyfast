//! WebAssembly bindings with a pyzgy-like API (camelCase).
//!
//! Arrays are returned flat in C order: an inline is `nXlines * nSamples` values,
//! sample index fastest. Files are held in memory (wasm32 caps them at ~4 GiB).

use wasm_bindgen::prelude::*;
use zgy::{DataType, MemFile, Reader, Writer, WriterOptions};

fn js(e: zgy::Error) -> JsError {
    JsError::new(&e.to_string())
}

fn index_of(keys: &[f64], v: f64) -> Result<usize, JsError> {
    keys.iter()
        .position(|&k| k == v)
        .ok_or_else(|| JsError::new(&format!("Coordinate {v} not in axis")))
}

#[wasm_bindgen]
pub struct SeismicReader {
    r: Reader<MemFile>,
}

#[wasm_bindgen]
impl SeismicReader {
    /// Open a ZGY file from its bytes (e.g. `new Uint8Array(await file.arrayBuffer())`).
    #[wasm_bindgen(constructor)]
    pub fn new(bytes: Vec<u8>) -> Result<SeismicReader, JsError> {
        Ok(SeismicReader {
            r: Reader::from_bytes(bytes).map_err(js)?,
        })
    }

    fn n(&self, d: usize) -> usize {
        self.r.meta().size[d]
    }
    fn axis(&self, d: usize) -> Vec<f64> {
        let ih = &self.r.meta().ih;
        (0..self.n(d))
            .map(|i| ih.orig[d] as f64 + i as f64 * ih.inc[d] as f64)
            .collect()
    }

    #[wasm_bindgen(getter, js_name = nIlines)]
    pub fn n_ilines(&self) -> usize {
        self.n(0)
    }
    #[wasm_bindgen(getter, js_name = nXlines)]
    pub fn n_xlines(&self) -> usize {
        self.n(1)
    }
    #[wasm_bindgen(getter, js_name = nSamples)]
    pub fn n_samples(&self) -> usize {
        self.n(2)
    }
    #[wasm_bindgen(getter)]
    pub fn tracecount(&self) -> usize {
        self.n(0) * self.n(1)
    }
    /// Inline numbers.
    #[wasm_bindgen(getter)]
    pub fn ilines(&self) -> Vec<f64> {
        self.axis(0)
    }
    /// Crossline numbers.
    #[wasm_bindgen(getter)]
    pub fn xlines(&self) -> Vec<f64> {
        self.axis(1)
    }
    /// Sample times/depths.
    #[wasm_bindgen(getter)]
    pub fn samples(&self) -> Vec<f64> {
        self.axis(2)
    }
    #[wasm_bindgen(getter)]
    pub fn zinc(&self) -> f32 {
        self.r.meta().ih.inc[2]
    }
    #[wasm_bindgen(getter)]
    pub fn annotstart(&self) -> Vec<f32> {
        self.r.meta().ih.orig[..2].to_vec()
    }
    #[wasm_bindgen(getter)]
    pub fn annotinc(&self) -> Vec<f32> {
        self.r.meta().ih.inc[..2].to_vec()
    }
    /// [x0, y0, x1, y1, x2, y2, x3, y3] (pyzgy corner order), or undefined.
    #[wasm_bindgen(getter)]
    pub fn corners(&self) -> Option<Vec<f64>> {
        self.r.corners().map(|c| c.concat())
    }
    #[wasm_bindgen(getter)]
    pub fn nlods(&self) -> usize {
        self.r.meta().nlods()
    }
    #[wasm_bindgen(getter)]
    pub fn datatype(&self) -> String {
        self.r.meta().datatype.name().into()
    }

    /// Box `start .. start+size` at `lod` (default 0), flat C order.
    #[allow(clippy::too_many_arguments)] // flat JS signature
    pub fn read(
        &self,
        i: usize,
        j: usize,
        k: usize,
        ni: usize,
        nj: usize,
        nk: usize,
        lod: Option<usize>,
    ) -> Result<Vec<f32>, JsError> {
        self.r
            .read(lod.unwrap_or(0), [i, j, k], [ni, nj, nk])
            .map_err(js)
    }

    #[wasm_bindgen(js_name = readInline)]
    pub fn read_inline(&self, il_idx: usize) -> Result<Vec<f32>, JsError> {
        self.read(il_idx, 0, 0, 1, self.n(1), self.n(2), None)
    }
    #[wasm_bindgen(js_name = readInlineNumber)]
    pub fn read_inline_number(&self, il_no: f64) -> Result<Vec<f32>, JsError> {
        self.read_inline(index_of(&self.axis(0), il_no)?)
    }
    #[wasm_bindgen(js_name = readCrossline)]
    pub fn read_crossline(&self, xl_idx: usize) -> Result<Vec<f32>, JsError> {
        self.read(0, xl_idx, 0, self.n(0), 1, self.n(2), None)
    }
    #[wasm_bindgen(js_name = readCrosslineNumber)]
    pub fn read_crossline_number(&self, xl_no: f64) -> Result<Vec<f32>, JsError> {
        self.read_crossline(index_of(&self.axis(1), xl_no)?)
    }
    /// Shape (nIlines, nXlines).
    #[wasm_bindgen(js_name = readZslice)]
    pub fn read_zslice(&self, z_idx: usize) -> Result<Vec<f32>, JsError> {
        self.read(0, 0, z_idx, self.n(0), self.n(1), 1, None)
    }
    #[wasm_bindgen(js_name = readZsliceCoord)]
    pub fn read_zslice_coord(&self, samp_no: f64) -> Result<Vec<f32>, JsError> {
        self.read_zslice(index_of(&self.axis(2), samp_no)?)
    }
    #[wasm_bindgen(js_name = getTrace)]
    pub fn get_trace(&self, index: usize) -> Result<Vec<f32>, JsError> {
        if index >= self.tracecount() {
            return Err(JsError::new(&format!(
                "Index {index} is out of range, total traces is {}",
                self.tracecount()
            )));
        }
        self.read(
            index / self.n(1),
            index % self.n(1),
            0,
            1,
            1,
            self.n(2),
            None,
        )
    }
    /// Ordinal bounds; max_* exclusive. Shape (maxIl-minIl, maxXl-minXl, maxZ-minZ).
    #[wasm_bindgen(js_name = readSubvolume)]
    pub fn read_subvolume(
        &self,
        min_il: usize,
        max_il: usize,
        min_xl: usize,
        max_xl: usize,
        min_z: usize,
        max_z: usize,
    ) -> Result<Vec<f32>, JsError> {
        let n = |a: usize, b: usize| {
            b.checked_sub(a)
                .ok_or_else(|| JsError::new("max must be >= min"))
        };
        self.read(
            min_il,
            min_xl,
            min_z,
            n(min_il, max_il)?,
            n(min_xl, max_xl)?,
            n(min_z, max_z)?,
            None,
        )
    }
    #[wasm_bindgen(js_name = readVolume)]
    pub fn read_volume(&self) -> Result<Vec<f32>, JsError> {
        self.read(0, 0, 0, self.n(0), self.n(1), self.n(2), None)
    }
}

#[wasm_bindgen]
pub struct SeismicWriter {
    w: Option<Writer<MemFile>>,
    size: [usize; 3],
}

#[wasm_bindgen]
impl SeismicWriter {
    /// `size` = [nIlines, nXlines, nSamples]; `annotstart`/`annotinc` = [il, xl];
    /// `corners` = [x0, y0, ..., x3, y3]; `datatype` = "float" | "int16" | "int8";
    /// `datarange` = [lo, hi] (int types); `snr` = ZFP compression in dB.
    #[wasm_bindgen(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        size: Vec<usize>,
        zstart: f32,
        zinc: f32,
        annotstart: Vec<f32>,
        annotinc: Vec<f32>,
        corners: Option<Vec<f64>>,
        datatype: Option<String>,
        datarange: Option<Vec<f32>>,
        snr: Option<f32>,
    ) -> Result<SeismicWriter, JsError> {
        let arr = |v: &[f32], n: usize, what: &str| {
            (v.len() == n)
                .then_some(())
                .ok_or_else(|| JsError::new(&format!("{what} needs {n} values")))
        };
        arr(&annotstart, 2, "annotstart")?;
        arr(&annotinc, 2, "annotinc")?;
        if size.len() != 3 {
            return Err(JsError::new("size needs 3 values"));
        }
        let c = corners.unwrap_or_else(|| vec![0.0; 8]);
        if c.len() != 8 {
            return Err(JsError::new("corners needs 8 values"));
        }
        let datatype = match datatype.as_deref().unwrap_or("float") {
            "float" | "float32" => DataType::Float32,
            "int16" => DataType::Int16,
            "int8" => DataType::Int8,
            d => return Err(JsError::new(&format!("unknown datatype {d:?}"))),
        };
        let opts = WriterOptions {
            size: [size[0], size[1], size[2]],
            datatype,
            datarange: datarange.filter(|r| r.len() == 2).map(|r| [r[0], r[1]]),
            zstart,
            zinc,
            annotstart: [annotstart[0], annotstart[1]],
            annotinc: [annotinc[0], annotinc[1]],
            corners: [0, 1, 2, 3].map(|n| [c[2 * n], c[2 * n + 1]]),
            snr,
        };
        let w = Writer::new(MemFile::default(), &opts).map_err(js)?;
        Ok(SeismicWriter {
            w: Some(w),
            size: opts.size,
        })
    }

    /// Write `data` (flat C order, shape [nIl, nXl, nZ]) with its first sample at the given indices.
    #[wasm_bindgen(js_name = writeSubvolume)]
    #[allow(clippy::too_many_arguments)]
    pub fn write_subvolume(
        &mut self,
        data: &[f32],
        il_start: usize,
        xl_start: usize,
        sample_start: usize,
        n_il: usize,
        n_xl: usize,
        n_z: usize,
    ) -> Result<(), JsError> {
        let w = self
            .w
            .as_mut()
            .ok_or_else(|| JsError::new("writer is finished"))?;
        w.write([il_start, xl_start, sample_start], [n_il, n_xl, n_z], data)
            .map_err(js)
    }

    #[wasm_bindgen(js_name = writeVolume)]
    pub fn write_volume(&mut self, data: &[f32]) -> Result<(), JsError> {
        let [a, b, c] = self.size;
        self.write_subvolume(data, 0, 0, 0, a, b, c)
    }

    /// Build LODs, statistics and histogram; return the file bytes.
    pub fn finish(&mut self) -> Result<Vec<u8>, JsError> {
        let mut w = self
            .w
            .take()
            .ok_or_else(|| JsError::new("writer is finished"))?;
        w.close().map_err(js)?;
        let bytes = std::mem::take(&mut *w.storage().0.write().unwrap());
        Ok(bytes)
    }
}
