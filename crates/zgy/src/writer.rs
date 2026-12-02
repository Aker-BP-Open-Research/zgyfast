//! Writing ZGY files: LOD-0 bricks, then LODs, statistics and histogram on close.
//!
//! Matches OpenZGY/Python (SPEC.md sections 4-8). LODs are built as a parallel
//! octree: each LOD L+1 brick comes from its 8 LOD L children, and each LOD-0
//! brick is read once. WeightedAverage uses the "running" histogram of
//! OpenZGY/Python, rebuilt here from per-column histograms with Morton prefix sums.

use crate::meta::{decode_entry, DataType, Entry, Histogram, InfoHeader, Meta, HIST_BINS};
use crate::reader::{load_brick, Brick};
use crate::{par_map, rint, with_scratch, Error, Result, Storage};

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::Mutex;

#[derive(Clone, Debug)]
pub struct WriterOptions {
    /// Survey size (inlines, crosslines, samples).
    pub size: [usize; 3],
    pub datatype: DataType,
    /// Float value of the lowest/highest storage value. Required for int8/int16.
    pub datarange: Option<[f32; 2]>,
    pub zstart: f32,
    pub zinc: f32,
    pub annotstart: [f32; 2],
    pub annotinc: [f32; 2],
    /// World (x, y) of: first il/first xl, last il/first xl, first il/last xl, last il/last xl.
    pub corners: [[f64; 2]; 4],
    /// ZFP compression with this signal-to-noise ratio in dB (float32 only). None = uncompressed.
    pub snr: Option<f32>,
}

/// A LOD-0 brick that is not completely written yet (storage values).
struct Partial {
    bp: [usize; 3],
    data: Vec<f32>,
    /// Samples written so far (a sample written twice counts twice).
    count: usize,
}

/// ZGY file writer. Call `close()` to finish the file: dropping a writer that is
/// not closed discards the file made by `create()`.
pub struct Writer<S: Storage> {
    s: S,
    meta: Meta,
    lut: Vec<AtomicU64>,
    csize: Vec<AtomicUsize>,
    end: AtomicU64,
    /// Running min/max of finite storage values passed to write() (float files).
    rmin: f32,
    rmax: f32,
    written: bool,
    closed: bool,
    /// Some(precision) when compressing; 0 = lossless only.
    precision: Option<u32>,
    /// Bricks that `write()` filled only in part, by LUT index. They are stored
    /// when complete or on close, so writes in any order need no read-back.
    // ponytail: held in memory until complete; for line-by-line writes that is one brick-thick slab.
    pending: Mutex<HashMap<usize, Partial>>,
    /// (temporary file, output file): `close()` renames, drop without close deletes.
    rename: Option<(PathBuf, PathBuf)>,
}

#[cfg(any(unix, windows))]
impl Writer<std::fs::File> {
    /// Write to `<path>.tmp`; `close()` renames it to `path`. So `path` never holds a
    /// partial file, and a file being read can be the output.
    pub fn create(path: impl AsRef<std::path::Path>, opts: &WriterOptions) -> Result<Self> {
        let dst = path.as_ref().to_path_buf();
        let mut tmp = dst.clone().into_os_string();
        tmp.push(".tmp");
        let tmp = PathBuf::from(tmp);
        let f = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&tmp)?;
        match Self::new(f, opts) {
            Ok(mut w) => {
                w.rename = Some((tmp, dst));
                Ok(w)
            }
            Err(e) => {
                let _ = std::fs::remove_file(&tmp);
                Err(e)
            }
        }
    }
}

fn guid() -> [u8; 16] {
    use std::hash::{BuildHasher, Hasher};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    // ponytail: RandomState keys come from the OS on native targets; on wasm they are fixed,
    // so GUIDs there are unique per process only. Use getrandom if that matters.
    let mut out = [0u8; 16];
    for (n, c) in out.chunks_mut(8).enumerate() {
        let mut h = std::collections::hash_map::RandomState::new().build_hasher();
        h.write_u64(COUNTER.fetch_add(1, Relaxed) ^ (n as u64) << 32);
        h.write_usize(&h as *const _ as usize);
        c.copy_from_slice(&h.finish().to_le_bytes());
    }
    out[7] = (out[7] & 0x0F) | 0x40;
    out[8] = (out[8] & 0x3F) | 0x80;
    out
}

/// Pad a brick in place (SPEC 4.2): samples at or past `used` become `default`,
/// then the last used plane is copied up to the next multiple of 4.
pub(crate) fn pad_brick(buf: &mut [f32], bs: [usize; 3], used: [usize; 3], default: f32) {
    if used == bs {
        return;
    }
    let stride = [bs[1] * bs[2], bs[2], 1];
    let idx = |p: [usize; 3]| p[0] * stride[0] + p[1] * stride[1] + p[2];
    for d in 0..3 {
        if used[d] < bs[d] {
            for (c, v) in buf.iter_mut().enumerate() {
                if (c / stride[d]) % bs[d] >= used[d] {
                    *v = default;
                }
            }
        }
    }
    for d in 0..3 {
        let end = used[d].next_multiple_of(4).min(bs[d]);
        if used[d] == 0 || used[d] >= end {
            continue;
        }
        let (o1, o2) = ((d + 1) % 3, (d + 2) % 3);
        for x in 0..bs[o1] {
            for y in 0..bs[o2] {
                let mut p = [0; 3];
                p[o1] = x;
                p[o2] = y;
                p[d] = used[d] - 1;
                let v = buf[idx(p)];
                for t in used[d]..end {
                    p[d] = t;
                    buf[idx(p)] = v;
                }
            }
        }
    }
}

/// All in-survey samples equal (NaN equals NaN)?
fn used_constant(buf: &[f32], bs: [usize; 3], used: [usize; 3]) -> bool {
    let first = buf[0];
    let eq = |v: f32| v == first || (v.is_nan() && first.is_nan());
    (0..used[0]).all(|i| {
        (0..used[1]).all(|j| {
            let o = (i * bs[1] + j) * bs[2];
            buf[o..o + used[2]].iter().all(|&v| eq(v))
        })
    })
}

/// Storage values -> little-endian bytes; `out` is `data.len() * itemsize` long.
fn encode_samples(dt: DataType, data: &[f32], out: &mut [u8]) {
    match dt {
        DataType::Int8 => out
            .iter_mut()
            .zip(data)
            .for_each(|(o, &v)| *o = v as i8 as u8),
        DataType::Int16 => (out.as_chunks_mut::<2>().0.iter_mut().zip(data))
            .for_each(|(o, &v)| *o = (v as i16).to_le_bytes()),
        DataType::Float32 => (out.as_chunks_mut::<4>().0.iter_mut().zip(data))
            .for_each(|(o, &v)| *o = v.to_le_bytes()),
    }
}

/// Morton code of a column block; the i bit is the more significant one (SPEC 5.3.3).
fn morton(i: usize, j: usize) -> u64 {
    let mut m = 0u64;
    for b in 0..32 {
        m |= (((i >> b) & 1) as u64) << (2 * b + 1) | (((j >> b) & 1) as u64) << (2 * b);
    }
    m
}

/// Compensated f64 sum (Knuth TwoSum). `c` keeps the rounding error of each add, so the
/// result is within a few ulp of the exact sum, independent of the count and the order.
#[derive(Clone, Copy)]
struct Sum {
    s: f64,
    c: f64,
}

impl Sum {
    const ZERO: Sum = Sum { s: 0.0, c: 0.0 };
    fn add(&mut self, x: f64) {
        let t = self.s + x;
        let z = t - self.s;
        self.c += (self.s - (t - z)) + (x - z);
        self.s = t;
    }
    fn merge(&mut self, o: &Sum) {
        self.add(o.s);
        self.add(o.c);
    }
    fn get(&self) -> f64 {
        self.s + self.c
    }
}

#[derive(Clone, Copy)]
struct Stats {
    cnt: i64,
    sum: Sum,
    ssq: Sum,
    min: f64,
    max: f64,
}

impl Stats {
    const EMPTY: Stats = Stats {
        cnt: 0,
        sum: Sum::ZERO,
        ssq: Sum::ZERO,
        min: f64::INFINITY,
        max: f64::NEG_INFINITY,
    };
    fn add(&mut self, v: f32, n: i64) {
        if v.is_finite() {
            let v = v as f64;
            self.cnt += n;
            self.sum.add(v * n as f64);
            self.ssq.add(v * v * n as f64);
            self.min = self.min.min(v);
            self.max = self.max.max(v);
        }
    }
    fn merge(&mut self, o: &Stats) {
        self.cnt += o.cnt;
        self.sum.merge(&o.sum);
        self.ssq.merge(&o.ssq);
        self.min = self.min.min(o.min);
        self.max = self.max.max(o.max);
    }
}

/// numpy.histogram binning with 256 bins over bin centres (hmin, hmax).
/// `f32_math` mimics numpy's float32 arithmetic for float32 input (NEP 50).
struct Binner {
    first: f64,
    denom: f64,
    edges: [f64; HIST_BINS + 1],
    f32_math: bool,
}

impl Binner {
    fn new(hmin: f64, hmax: f64, f32_math: bool) -> Self {
        let w = (hmax - hmin) / (HIST_BINS - 1) as f64;
        let (first, last) = (hmin - w / 2.0, hmax + w / 2.0);
        let r = |v: f64| if f32_math { v as f32 as f64 } else { v };
        let step = (last - first) / HIST_BINS as f64;
        let mut edges = [0.0; HIST_BINS + 1];
        for (n, e) in edges.iter_mut().enumerate() {
            *e = r(n as f64 * step + first);
        }
        edges[HIST_BINS] = r(last);
        Binner {
            first: r(first),
            denom: last - first,
            edges,
            f32_math,
        }
    }
    fn bin(&self, x: f32) -> Option<usize> {
        let n = HIST_BINS;
        let x = x as f64;
        if !(x >= self.first && x <= self.edges[n]) {
            return None;
        }
        let f = if self.f32_math {
            // numpy: float32 subtraction, then float64 division by the edge span.
            (x as f32 - self.first as f32) as f64 / self.denom * n as f64
        } else {
            (x - self.first) / self.denom * n as f64
        };
        let mut i = (f as usize).min(n - 1);
        if x < self.edges[i] {
            i = i.saturating_sub(1);
        } else if i != n - 1 && x >= self.edges[i + 1] {
            i += 1;
        }
        Some(i)
    }
}

/// Decimated octant of a brick for its parent.
enum Oct {
    Missing,
    Const(f32),
    Dense(Vec<f32>),
}

/// Everything the octree needs that is fixed after pass A.
struct Lods {
    /// Morton codes of the LOD-0 column blocks, sorted.
    codes: Vec<u64>,
    /// cum[n] = sum of the histograms of the first n blocks in `codes` order.
    cum: Vec<[u64; HIST_BINS]>,
    hmin: f64,
    hmax: f64,
}

impl Lods {
    /// Histogram that OpenZGY/Python uses to decimate LOD-`lod` column (ci, cj).
    fn hist(&self, lod: usize, ci: usize, cj: usize) -> &[u64; HIST_BINS] {
        let lim = (morton(ci, cj) + 1).saturating_mul(1u64 << (2 * lod).min(63));
        &self.cum[self.codes.partition_point(|&c| c < lim)]
    }
}

impl<S: Storage> Writer<S> {
    pub fn new(s: S, o: &WriterOptions) -> Result<Self> {
        let dt = o.datatype;
        if o.size.iter().any(|&n| n < 1 || n > i32::MAX as usize) {
            return Err(Error::User(format!("bad size {:?}", o.size)));
        }
        let precision = match o.snr {
            Some(snr) if snr > 0.0 => {
                if dt.is_int() {
                    return Err(Error::User("compression needs datatype float".into()));
                }
                Some(if (10.0..=70.0).contains(&snr) {
                    (snr as u32 + 23) / 5
                } else {
                    0
                })
            }
            _ => None,
        };
        let codingrange = match (dt.is_int(), o.datarange) {
            (false, _) => [0.0, 0.0],
            (true, Some(r)) if r[0].is_finite() && r[1].is_finite() && r[0] < r[1] => r,
            _ => {
                return Err(Error::User(
                    "int8/int16 files need a finite datarange lo < hi".into(),
                ))
            }
        };
        let size = o.size.map(|n| n as i32);
        let orig = [o.annotstart[0], o.annotstart[1], o.zstart];
        let inc = [o.annotinc[0], o.annotinc[1], o.zinc];
        let last = [0, 1].map(|d| orig[d] + inc[d] * (o.size[d] as f32 - 1.0));
        let ih = InfoHeader {
            bricksize: [64; 3],
            datatype: dt.code(),
            codingrange,
            dataid: guid(),
            verid: guid(),
            srctype: dt.code(),
            orig,
            inc,
            size,
            cursize: size,
            srvorig: orig,
            srvsize: [0, 1, 2].map(|d| o.size[d] as f32 * inc[d]),
            gdef: 3,
            gpiline: [orig[0], last[0], orig[0], last[0]],
            gpxline: [orig[1], orig[1], last[1], last[1]],
            gpx: o.corners.map(|c| c[0]),
            gpy: o.corners.map(|c| c[1]),
            hunitfactor: 1.0,
            vunitfactor: 1.0,
            ..Default::default()
        };
        let meta = Meta::derive(
            if precision.is_some() { 4 } else { 3 },
            ih,
            Default::default(),
            Histogram::default(),
        )?;
        let bb = meta.brick_bytes() as u64;
        let end = (meta.header_bytes() as u64).next_multiple_of(bb);
        let w = Writer {
            lut: (0..meta.blut.len()).map(|_| AtomicU64::new(0)).collect(),
            csize: (0..meta.blut.len()).map(|_| AtomicUsize::new(0)).collect(),
            s,
            meta,
            end: AtomicU64::new(end),
            rmin: f32::INFINITY,
            rmax: f32::NEG_INFINITY,
            written: false,
            closed: false,
            precision,
            pending: Mutex::default(),
            rename: None,
        };
        w.write_header()?;
        Ok(w)
    }

    pub fn meta(&self) -> &Meta {
        &self.meta
    }

    pub fn storage(&self) -> &S {
        &self.s
    }

    fn write_header(&self) -> Result<()> {
        let mut m = self.meta.clone();
        m.blut = self.lut.iter().map(|a| a.load(Relaxed)).collect();
        let mut h = m.to_bytes();
        h.resize(
            (h.len() as u64).next_multiple_of(m.brick_bytes() as u64) as usize,
            0,
        );
        self.s.write_at(0, &h)?;
        Ok(())
    }

    fn lut_fn(&self) -> impl Fn(usize) -> (u64, usize) + Sync + '_ {
        |i| (self.lut[i].load(Relaxed), self.csize[i].load(Relaxed))
    }

    fn used(&self, lod: usize, bp: [usize; 3]) -> [usize; 3] {
        let sz = self.meta.size_at(lod);
        [0, 1, 2].map(|d| {
            sz[d]
                .saturating_sub(bp[d] * self.meta.bs[d])
                .min(self.meta.bs[d])
        })
    }

    /// Store a padded dense brick as a new brick (compressed if enabled), or as a constant.
    fn store_new(&self, idx: usize, data: &[f32], used: [usize; 3]) -> Result<()> {
        let m = &self.meta;
        if used_constant(data, m.bs, used) {
            self.lut[idx].store(m.datatype.const_entry(data[0]), Relaxed);
            return Ok(());
        }
        let bb = m.brick_bytes();
        let mut payload = None;
        if let Some(p) = self.precision {
            let limit = bb as f64 * 0.9;
            if p > 0 && data.iter().all(|v| v.is_finite()) {
                payload = Some(zgy_zfp::compress_precision(data, m.bs, p))
                    .filter(|c| c.len() as f64 <= limit);
            }
            if payload.is_none() {
                payload = Some(zgy_zfp::compress_reversible(data, m.bs))
                    .filter(|c| c.len() as f64 <= limit);
            }
        }
        let put = |bytes: &[u8], tag: u64| -> Result<()> {
            let off = self.end.fetch_add(bytes.len() as u64, Relaxed);
            self.s.write_at(off, bytes)?;
            self.csize[idx].store(bytes.len(), Relaxed);
            self.lut[idx].store(tag | off, Relaxed);
            Ok(())
        };
        match payload {
            Some(c) => put(&c, 0xC0u64 << 56),
            None => with_scratch(data.len() * m.datatype.itemsize(), |b| {
                encode_samples(m.datatype, data, b);
                put(b, 0)
            }),
        }
    }

    /// Float value -> storage value (SPEC 4.3). NaN maps to the default value.
    fn to_storage(&self, v: f32) -> f32 {
        let (a, b) = self.meta.scale();
        let (imin, imax) = self.meta.datatype.limits();
        if v.is_nan() {
            return self.meta.default_storage();
        }
        rint(((v - b as f32) * (1.0 / a) as f32).clamp(imin as f32, imax as f32) as f64) as f32
    }

    /// Write float values `data` (C order, shape `shape`) at `start` in LOD 0.
    pub fn write(&mut self, start: [usize; 3], shape: [usize; 3], data: &[f32]) -> Result<()> {
        let m = &self.meta;
        if self.closed {
            return Err(Error::User("writer is closed".into()));
        }
        if (0..3).any(|d| start[d] > m.size[d] || shape[d] > m.size[d] - start[d])
            || data.len() != shape.iter().product()
        {
            return Err(Error::User(format!(
                "write of {shape:?} at {start:?} is outside survey {:?} (or data has wrong length)",
                m.size
            )));
        }
        if shape.contains(&0) {
            return Ok(());
        }
        let dt = m.datatype;
        let converted;
        let data = if dt.is_int() {
            converted = data.iter().map(|&v| self.to_storage(v)).collect::<Vec<_>>();
            &converted[..]
        } else {
            data
        };
        let (bs, size) = (m.bs, m.size);
        let end = [0, 1, 2].map(|d| start[d] + shape[d]);
        // OpenZGY widens its value range by the whole brick-aligned box of an
        // unaligned write (old values, and 0 outside the survey); so do we (SPEC 6.2).
        let unaligned = (0..3).any(|d| {
            !start[d].is_multiple_of(bs[d]) || (!end[d].is_multiple_of(bs[d]) && end[d] < size[d])
        });
        let mut jobs = Vec::new();
        for bi in start[0] / bs[0]..end[0].div_ceil(bs[0]) {
            for bj in start[1] / bs[1]..end[1].div_ceil(bs[1]) {
                for bk in start[2] / bs[2]..end[2].div_ceil(bs[2]) {
                    jobs.push([bi, bj, bk]);
                }
            }
        }
        let this = &*self;
        let res = par_map(jobs, |bp| -> Result<(f32, f32)> {
            let org = [0, 1, 2].map(|d| bp[d] * bs[d]);
            let used = this.used(0, bp);
            // The part of `data` inside this brick (always inside the survey).
            let lo = [0, 1, 2].map(|d| org[d].max(start[d]));
            let hi = [0, 1, 2].map(|d| (org[d] + bs[d]).min(end[d]));
            let n = [0, 1, 2].map(|d| hi[d] - lo[d]);
            let idx = this.meta.brick_index(0, bp);
            let pending = this.pending.lock().unwrap().remove(&idx);
            let mut part = match pending {
                Some(p) => p,
                None if n == used => Partial {
                    bp,
                    data: vec![0.0; bs.iter().product()],
                    count: 0,
                },
                None => this.start_brick(idx, bp)?,
            };
            copy_box(
                data,
                shape,
                [0, 1, 2].map(|d| lo[d] - start[d]),
                &mut part.data,
                bs,
                [0, 1, 2].map(|d| lo[d] - org[d]),
                n,
            );
            part.count += n.iter().product::<usize>();
            // Range of the finite float values written (see `unaligned`).
            let mut range = (f32::INFINITY, f32::NEG_INFINITY);
            if !dt.is_int() {
                let (src, ss, b0, b1) = if unaligned {
                    if used != bs {
                        range = (0.0, 0.0);
                    }
                    (&part.data[..], bs, [0; 3], used)
                } else {
                    let b0 = [0, 1, 2].map(|d| lo[d] - start[d]);
                    (data, shape, b0, [0, 1, 2].map(|d| b0[d] + n[d]))
                };
                for i in b0[0]..b1[0] {
                    for j in b0[1]..b1[1] {
                        let o = (i * ss[1] + j) * ss[2];
                        for &v in &src[o + b0[2]..o + b1[2]] {
                            if v.is_finite() {
                                range = (range.0.min(v), range.1.max(v));
                            }
                        }
                    }
                }
            }
            if part.count < used.iter().product() {
                this.pending.lock().unwrap().insert(idx, part);
            } else {
                this.store(idx, part)?;
            }
            Ok(range)
        });
        for r in res {
            let (lo, hi) = r?;
            self.rmin = self.rmin.min(lo);
            self.rmax = self.rmax.max(hi);
        }
        self.written = true;
        Ok(())
    }

    /// A brick that a write fills only in part: its current content (default if never written).
    fn start_brick(&self, idx: usize, bp: [usize; 3]) -> Result<Partial> {
        let m = &self.meta;
        let n = m.bs.iter().product();
        let data = match decode_entry(self.lut[idx].load(Relaxed))? {
            Entry::Missing => {
                return Ok(Partial {
                    bp,
                    data: vec![m.default_storage(); n],
                    count: 0,
                })
            }
            Entry::Compressed(_) => {
                return Err(Error::User(format!(
                    "brick {bp:?} of a compressed file cannot be written twice in part"
                )))
            }
            e => match load_brick(m, &self.s, e, self.csize[idx].load(Relaxed))? {
                Brick::Const(v) => vec![v; n],
                Brick::Dense(d) => d,
            },
        };
        Ok(Partial {
            bp,
            data,
            count: self.used(0, bp).iter().product(),
        })
    }

    /// Pad and store a LOD-0 brick: in place over an uncompressed brick, else as a new one.
    fn store(&self, idx: usize, mut p: Partial) -> Result<()> {
        let m = &self.meta;
        let used = self.used(0, p.bp);
        pad_brick(&mut p.data, m.bs, used, m.default_storage());
        match decode_entry(self.lut[idx].load(Relaxed))? {
            Entry::Normal(off) if self.precision.is_none() => {
                with_scratch(p.data.len() * m.datatype.itemsize(), |b| {
                    encode_samples(m.datatype, &p.data, b);
                    self.s.write_at(off, b)
                })?
            }
            _ => self.store_new(idx, &p.data, used)?,
        }
        Ok(())
    }

    /// Store the incomplete bricks, generate LODs, statistics and histogram, write
    /// the final header, sync, and rename the temporary file. Only the first call does
    /// work; after an error the file stays incomplete and drop deletes it.
    pub fn close(&mut self) -> Result<()> {
        if self.closed {
            return Ok(());
        }
        self.closed = true;
        let parts = std::mem::take(&mut *self.pending.lock().unwrap());
        par_map(parts.into_iter().collect(), |(idx, p)| self.store(idx, p))
            .into_iter()
            .collect::<Result<()>>()?;
        if self.written {
            self.finalize()?;
        }
        self.meta.blut = self.lut.iter().map(|a| a.load(Relaxed)).collect();
        self.write_header()?;
        self.s.sync()?;
        if let Some((tmp, dst)) = &self.rename {
            std::fs::rename(tmp, dst)?;
            self.rename = None;
        }
        Ok(())
    }

    fn finalize(&mut self) -> Result<()> {
        let (st, bins, hmin, hmax) = self.generate()?;
        let dt = self.meta.datatype;
        // Statistics and histogram in the float domain (SPEC 6.1, 6.2).
        let (a, b) = self.meta.scale();
        let (cnt, sum, ssq, min, max) = if st.cnt == 0 {
            (0, 0.0, 0.0, 1.0, -1.0)
        } else {
            (st.cnt, st.sum.get(), st.ssq.get(), st.min, st.max)
        };
        let n = cnt as f64;
        let ih = &mut self.meta.ih;
        ih.scnt = cnt;
        ih.ssum = n * b + a * sum;
        ih.sssq = n * b * b + 2.0 * a * b * sum + a * a * ssq;
        ih.smin = (b + a * min) as f32;
        ih.smax = (b + a * max) as f32;
        if !dt.is_int() {
            ih.codingrange = if ih.smin <= ih.smax {
                [ih.smin, ih.smax]
            } else {
                [-1.0, 1.0]
            };
        }
        let hist = &mut self.meta.hist;
        hist.bins = bins.map(|v| v as i64);
        hist.cnt = hist.bins.iter().sum();
        hist.min = (a * hmin + b) as f32;
        hist.max = (a * hmax + b) as f32;
        Ok(())
    }

    /// Pass A (statistics, histogram) then the LOD octree. Returns (stats, bins, hmin, hmax).
    fn generate(&self) -> Result<(Stats, [u64; HIST_BINS], f64, f64)> {
        let m = &self.meta;
        let dt = m.datatype;
        let (hmin, hmax) = if dt.is_int() {
            dt.limits()
        } else {
            let (lo, hi) = (self.rmin as f64, self.rmax as f64);
            match () {
                _ if lo.partial_cmp(&hi).is_none_or(|o| o.is_gt()) => (-128.0, 127.0), // nothing written
                _ if lo < hi => (lo, hi),
                _ if lo > 0.0 => (0.0, lo),
                _ if lo < 0.0 => (lo, 0.0),
                _ => (-128.0, 127.0),
            }
        };
        let binner = Binner::new(hmin, hmax, !dt.is_int());

        // Pass A: statistics and histogram per LOD-0 column block (2x2 bricks, full depth).
        let bs = m.bs;
        let ls0 = m.lodsizes[0];
        let cols: Vec<[usize; 2]> = (0..ls0[0].div_ceil(2))
            .flat_map(|i| (0..ls0[1].div_ceil(2)).map(move |j| [i, j]))
            .collect();
        let this = self;
        let lut = this.lut_fn();
        let blocks = par_map(cols, |[ci, cj]| -> Result<(u64, Stats, [u64; HIST_BINS])> {
            let mut st = Stats::EMPTY;
            let mut h = [0u64; HIST_BINS];
            for bi in 2 * ci..(2 * ci + 2).min(ls0[0]) {
                for bj in 2 * cj..(2 * cj + 2).min(ls0[1]) {
                    for bk in 0..ls0[2] {
                        let bp = [bi, bj, bk];
                        let used = this.used(0, bp);
                        let (raw, cs) = lut(m.brick_index(0, bp));
                        match load_brick(m, &this.s, decode_entry(raw)?, cs)? {
                            Brick::Const(v) => {
                                let n = used.iter().product::<usize>();
                                st.add(v, n as i64);
                                if let Some(b) = binner.bin(v) {
                                    h[b] += n as u64;
                                }
                            }
                            Brick::Dense(d) => {
                                for i in 0..used[0] {
                                    for j in 0..used[1] {
                                        let o = (i * bs[1] + j) * bs[2];
                                        for &v in &d[o..o + used[2]] {
                                            st.add(v, 1);
                                            if let Some(b) = binner.bin(v) {
                                                h[b] += 1;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            Ok((morton(ci, cj), st, h))
        });
        let mut blocks = blocks.into_iter().collect::<Result<Vec<_>>>()?;
        blocks.sort_unstable_by_key(|b| b.0);
        let mut st = Stats::EMPTY;
        let mut bins = [0u64; HIST_BINS];
        let mut cum = vec![bins];
        for (_, s, h) in &blocks {
            st.merge(s);
            bins.iter_mut().zip(h).for_each(|(a, b)| *a += b);
            cum.push(bins);
        }
        let lods = Lods {
            codes: blocks.iter().map(|b| b.0).collect(),
            cum,
            hmin,
            hmax,
        };

        // LOD >= 1 as an octree from the top brick down.
        if m.nlods() > 1 {
            self.build(m.nlods() - 1, [0, 0, 0], &lods)?;
        }

        Ok((st, bins, hmin, hmax))
    }

    /// Build brick `bp` at `lod` (>= 1) from its children, store it, and return
    /// its decimated octant for the parent (Missing at the top LOD).
    fn build(&self, lod: usize, bp: [usize; 3], lods: &Lods) -> Result<Oct> {
        let m = &self.meta;
        let (bs, half) = (m.bs, m.bs.map(|n| n / 2));
        let cl = m.lodsizes[lod - 1];
        let kids: Vec<[usize; 3]> = (0..8)
            .map(|n| [0, 1, 2].map(|d| 2 * bp[d] + ((n >> (2 - d)) & 1)))
            .collect();
        let octs = par_map(kids.clone(), |c| -> Result<Oct> {
            if (0..3).any(|d| c[d] >= cl[d]) {
                Ok(Oct::Missing)
            } else if lod == 1 {
                self.leaf(c, lods)
            } else {
                self.build(lod - 1, c, lods)
            }
        })
        .into_iter()
        .collect::<Result<Vec<_>>>()?;

        let idx = m.brick_index(lod, bp);
        let consts: Vec<f32> = octs
            .iter()
            .filter_map(|o| match o {
                Oct::Const(v) => Some(Some(*v)),
                Oct::Missing => None,
                Oct::Dense(_) => Some(None),
            })
            .collect::<Option<Vec<_>>>()
            .unwrap_or_default();
        let same = |v: &f32| *v == consts[0] || (v.is_nan() && consts[0].is_nan());
        if !consts.is_empty()
            && consts.len() == octs.iter().filter(|o| !matches!(o, Oct::Missing)).count()
            && consts.iter().all(same)
        {
            self.lut[idx].store(m.datatype.const_entry(consts[0]), Relaxed);
            return Ok(if lod + 1 < m.nlods() {
                Oct::Const(consts[0])
            } else {
                Oct::Missing
            });
        }
        let default = m.default_storage();
        let mut brick = vec![default; bs.iter().product()];
        for (c, o) in kids.iter().zip(&octs) {
            let off = [0, 1, 2].map(|d| (c[d] & 1) * half[d]);
            match o {
                Oct::Missing => {}
                Oct::Const(v) => fill_box(&mut brick, bs, off, half, *v),
                Oct::Dense(d) => copy_box(d, half, [0; 3], &mut brick, bs, off, half),
            }
        }
        let used = self.used(lod, bp);
        pad_brick(&mut brick, bs, used, default);
        self.store_new(idx, &brick, used)?;
        Ok(if lod + 1 < m.nlods() {
            Oct::Dense(self.decimate(&brick, lods.hist(lod, bp[0] / 2, bp[1] / 2), lods))
        } else {
            Oct::Missing
        })
    }

    /// Read a LOD-0 brick and decimate it for its LOD-1 parent.
    fn leaf(&self, bp: [usize; 3], lods: &Lods) -> Result<Oct> {
        let m = &self.meta;
        let (raw, cs) = self.lut_fn()(m.brick_index(0, bp));
        Ok(match load_brick(m, &self.s, decode_entry(raw)?, cs)? {
            Brick::Const(v) => Oct::Const(v),
            Brick::Dense(mut d) => {
                // Re-pad: lossy ZFP padding is not an exact copy of the last plane.
                pad_brick(&mut d, m.bs, self.used(0, bp), m.default_storage());
                Oct::Dense(self.decimate(&d, lods.hist(0, bp[0] / 2, bp[1] / 2), lods))
            }
        })
    }

    /// WeightedAverage 2x2x2 decimation (SPEC 5.3.1).
    fn decimate(&self, x: &[f32], hist: &[u64; HIST_BINS], lods: &Lods) -> Vec<f32> {
        let bs = self.meta.bs;
        let h = bs.map(|n| n / 2);
        let is_int = self.meta.datatype.is_int();
        let (imin, imax) = self.meta.datatype.limits();
        let factor = (HIST_BINS - 1) as f64 / (lods.hmax - lods.hmin);
        let offset = -lods.hmin * factor;
        let wtab: Vec<f64> = hist.iter().map(|&c| 1.0 / c.max(1) as f64).collect();
        let weight = |v: f32| -> (f64, f64) {
            if !v.is_finite() {
                return (0.0, 0.0);
            }
            let v = v as f64;
            let bin = rint(v * factor + offset).clamp(0.0, (HIST_BINS - 1) as f64) as usize;
            let w = wtab[bin];
            (v * w, w)
        };
        let mut out = vec![0f32; h.iter().product()];
        let (s0, s1) = (bs[1] * bs[2], bs[2]);
        for i in 0..h[0] {
            for j in 0..h[1] {
                for k in 0..h[2] {
                    let base = 2 * i * s0 + 2 * j * s1 + 2 * k;
                    let g = [0, 1, s1, s1 + 1, s0, s0 + 1, s0 + s1, s0 + s1 + 1]
                        .map(|o| weight(x[base + o]));
                    let num = ((g[0].0 + g[1].0) + (g[2].0 + g[3].0))
                        + ((g[4].0 + g[5].0) + (g[6].0 + g[7].0));
                    let den = ((g[0].1 + g[1].1) + (g[2].1 + g[3].1))
                        + ((g[4].1 + g[5].1) + (g[6].1 + g[7].1));
                    let r = if den == 0.0 { 0.0 } else { num / den };
                    out[(i * h[1] + j) * h[2] + k] = if is_int {
                        rint(r.clamp(imin, imax)) as f32
                    } else {
                        r as f32
                    };
                }
            }
        }
        out
    }
}

impl<S: Storage> Drop for Writer<S> {
    /// Not closed, or close failed: the output is incomplete, so delete it.
    fn drop(&mut self) {
        if let Some((tmp, _)) = self.rename.take() {
            let _ = std::fs::remove_file(tmp);
        }
    }
}

/// Copy box `n` from `src` (shape `ss`, at `so`) to `dst` (shape `ds`, at `doff`).
fn copy_box(
    src: &[f32],
    ss: [usize; 3],
    so: [usize; 3],
    dst: &mut [f32],
    ds: [usize; 3],
    doff: [usize; 3],
    n: [usize; 3],
) {
    if n.contains(&0) {
        return;
    }
    for i in 0..n[0] {
        for j in 0..n[1] {
            let s = ((so[0] + i) * ss[1] + so[1] + j) * ss[2] + so[2];
            let d = ((doff[0] + i) * ds[1] + doff[1] + j) * ds[2] + doff[2];
            dst[d..d + n[2]].copy_from_slice(&src[s..s + n[2]]);
        }
    }
}

fn fill_box(dst: &mut [f32], ds: [usize; 3], off: [usize; 3], n: [usize; 3], v: f32) {
    for i in 0..n[0] {
        for j in 0..n[1] {
            let d = ((off[0] + i) * ds[1] + off[1] + j) * ds[2] + off[2];
            dst[d..d + n[2]].fill(v);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Sum;

    #[test]
    fn compensated_sum_keeps_small_terms() {
        let big = 2f64.powi(53); // ulp 2: a plain f64 sum drops every +1
        let (mut a, mut b) = (Sum::ZERO, Sum::ZERO);
        a.add(big);
        for _ in 0..1000 {
            b.add(1.0);
            a.add(1.0);
        }
        assert_eq!(a.get(), big + 1000.0);
        let mut m = Sum::ZERO;
        m.add(big);
        m.merge(&b);
        assert_eq!(m.get(), big + 1000.0);
    }
}
