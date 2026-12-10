//! Writing ZGY files: LOD-0 bricks, then LODs, statistics and histogram on close.
//!
//! Matches OpenZGY/Python (SPEC.md sections 4-8). LODs are built as a parallel
//! octree: each LOD L+1 brick comes from its 8 LOD L children, and each LOD-0
//! brick is read once. WeightedAverage uses the "running" histogram of
//! OpenZGY/Python, rebuilt here from per-column histograms with Morton prefix sums.

use crate::meta::{decode_entry, DataType, Entry, Histogram, InfoHeader, Meta, HIST_BINS};
use crate::reader::{decode_brick, fetch, load_brick, stored_range, Brick};
use crate::{par_map, rint, threads, with_scratch, Error, Result, Storage};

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

/// Most bytes of one joined read or write. On BeeGFS, 16 MiB requests reach the sequential
/// rate (measured: reads 1.1 GB/s, writes 1.7 GB/s) where 256 KiB brick requests get
/// 39 MB/s (scattered reads) and 0.46 GB/s (writes).
const IO_RUN: usize = 16 << 20;

/// A brick to append to the file: (LUT index, bytes, LUT tag).
type NewBrick = (usize, Vec<u8>, u64);

/// Bricks per parallel batch of `write()` and `close()`: enough jobs to balance the threads,
/// few enough that the encoded batch stays small.
fn batch() -> usize {
    4 * threads()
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
    /// Int files: statistics and histogram of each LOD-0 column block, counted when its
    /// bricks are stored, so `close()` need not read them back. `true` = a brick of the
    /// block was stored twice; `close()` reads that block.
    counted: Vec<Mutex<(IntAcc, bool)>>,
    /// Int files: histogram bin of each storage value from `imin` on.
    hbins: Vec<u8>,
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
    fn exact(x: i128) -> Sum {
        let s = x as f64;
        Sum {
            s,
            c: (x - s as i128) as f64,
        }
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

/// Exact statistics and histogram of int storage values.
#[derive(Clone)]
struct IntAcc {
    cnt: i64,
    sum: i128,
    ssq: i128,
    min: i64,
    max: i64,
    h: [u64; HIST_BINS],
}

impl IntAcc {
    const EMPTY: IntAcc = IntAcc {
        cnt: 0,
        sum: 0,
        ssq: 0,
        min: i64::MAX,
        max: i64::MIN,
        h: [0; HIST_BINS],
    };
    /// Add `n` samples of storage value `v`; `hbins` as `Writer::hbins`, `base` = imin.
    fn add(&mut self, v: i64, n: i64, hbins: &[u8], base: i64) {
        self.cnt += n;
        self.sum += (v * n) as i128;
        self.ssq += (v * v) as i128 * n as i128;
        self.min = self.min.min(v);
        self.max = self.max.max(v);
        self.h[hbins[(v - base) as usize] as usize] += n as u64;
    }
    fn merge(&mut self, o: &IntAcc) {
        self.cnt += o.cnt;
        self.sum += o.sum;
        self.ssq += o.ssq;
        self.min = self.min.min(o.min);
        self.max = self.max.max(o.max);
        self.h.iter_mut().zip(&o.h).for_each(|(a, b)| *a += b);
    }
    fn stats(&self) -> Stats {
        if self.cnt == 0 {
            return Stats::EMPTY;
        }
        Stats {
            cnt: self.cnt,
            sum: Sum::exact(self.sum),
            ssq: Sum::exact(self.ssq),
            min: self.min as f64,
            max: self.max as f64,
        }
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

/// Samples for `Writer::write_src` in C order, or one storage value for the whole box.
#[derive(Clone, Copy)]
enum Src<'a> {
    /// Values of a float file.
    F32(&'a [f32]),
    /// Float values for an int file, scaled to storage values per brick.
    Scale(&'a [f32]),
    /// Storage values of an int8 / int16 file.
    I8(&'a [i8]),
    I16(&'a [i16]),
    Const(f32),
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
    /// Histogram bin of a value for WeightedAverage: `weight_bin(v, factor, offset)`.
    factor: f64,
    offset: f64,
    /// Int files: that bin for each storage value from `imin` on.
    int_bins: Vec<u8>,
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
        let mut w = Writer {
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
            counted: vec![],
            hbins: vec![],
        };
        if dt.is_int() {
            let (imin, imax) = dt.limits();
            let binner = Binner::new(imin, imax, false);
            w.hbins = (imin as i32..=imax as i32)
                .map(|v| binner.bin(v as f32).unwrap() as u8)
                .collect();
            let l = w.meta.lodsizes[0];
            w.counted = (0..l[0].div_ceil(2) * l[1].div_ceil(2))
                .map(|_| Mutex::new((IntAcc::EMPTY, false)))
                .collect();
        }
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

    /// Encode a padded dense brick for a new place in the file (compressed if enabled).
    /// A constant brick gets its LUT entry here and needs no place (None).
    fn encode_new(&self, idx: usize, data: &[f32], used: [usize; 3]) -> Option<NewBrick> {
        let m = &self.meta;
        if used_constant(data, m.bs, used) {
            self.lut[idx].store(m.datatype.const_entry(data[0]), Relaxed);
            return None;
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
        Some(match payload {
            Some(c) => (idx, c, 0xC0u64 << 56),
            None => {
                let mut b = vec![0u8; data.len() * m.datatype.itemsize()];
                encode_samples(m.datatype, data, &mut b);
                (idx, b, 0)
            }
        })
    }

    /// Append `bricks` back to back in this order, so bricks that are read together are next
    /// to each other in the file. They are written as runs of up to `IO_RUN` bytes, in parallel.
    fn append(&self, bricks: Vec<NewBrick>) -> Result<()> {
        let total = bricks.iter().map(|b| b.1.len() as u64).sum();
        let mut off = self.end.fetch_add(total, Relaxed);
        let mut runs: Vec<(u64, Vec<u8>)> = vec![];
        for (idx, bytes, tag) in bricks {
            self.csize[idx].store(bytes.len(), Relaxed);
            self.lut[idx].store(tag | off, Relaxed);
            off += bytes.len() as u64;
            match runs.last_mut() {
                Some((_, run)) if run.len() + bytes.len() <= IO_RUN => {
                    run.extend_from_slice(&bytes)
                }
                _ => runs.push((off - bytes.len() as u64, bytes)),
            }
        }
        par_map(runs, |(off, run)| self.s.write_at(off, &run))
            .into_iter()
            .collect::<std::io::Result<()>>()?;
        Ok(())
    }

    /// Float value -> storage value (SPEC 4.3). NaN maps to the default value.
    fn to_storage(&self) -> impl Fn(f32) -> f32 + Sync {
        let (a, b) = self.meta.scale();
        let (imin, imax) = self.meta.datatype.limits();
        let (b, inv, lo, hi) = (b as f32, (1.0 / a) as f32, imin as f32, imax as f32);
        let default = self.meta.default_storage();
        move |v: f32| {
            if v.is_nan() {
                return default;
            }
            rint(((v - b) * inv).clamp(lo, hi) as f64) as f32
        }
    }

    /// Write float values `data` (C order, shape `shape`) at `start` in LOD 0.
    pub fn write(&mut self, start: [usize; 3], shape: [usize; 3], data: &[f32]) -> Result<()> {
        if self.meta.datatype.is_int() {
            self.write_src(start, shape, Src::Scale(data))
        } else {
            self.write_src(start, shape, Src::F32(data))
        }
    }

    /// Write int8 storage values (no scaling) to an int8 file, as OpenZGY `write` with an int8 buffer.
    pub fn write_i8(&mut self, start: [usize; 3], shape: [usize; 3], data: &[i8]) -> Result<()> {
        self.check_type(DataType::Int8)?;
        self.write_src(start, shape, Src::I8(data))
    }

    /// Write int16 storage values (no scaling) to an int16 file.
    pub fn write_i16(&mut self, start: [usize; 3], shape: [usize; 3], data: &[i16]) -> Result<()> {
        self.check_type(DataType::Int16)?;
        self.write_src(start, shape, Src::I16(data))
    }

    fn check_type(&self, dt: DataType) -> Result<()> {
        if self.meta.datatype != dt {
            return Err(Error::User(format!(
                "{} data cannot be written to a {} file",
                dt.name(),
                self.meta.datatype.name()
            )));
        }
        Ok(())
    }

    /// Set every sample of the box `start .. start+shape` in LOD 0 to `value`, as OpenZGY
    /// `writeconst`. `is_storage`: `value` is a storage value, else a float value.
    /// Bricks that the box covers completely become Constant bricks with no data.
    pub fn write_const(
        &mut self,
        start: [usize; 3],
        shape: [usize; 3],
        value: f32,
        is_storage: bool,
    ) -> Result<()> {
        let dt = self.meta.datatype;
        let v = match (dt.is_int(), is_storage) {
            (false, _) => value,
            (true, false) => self.to_storage()(value),
            (true, true) => {
                let (lo, hi) = dt.limits();
                if value.fract() != 0.0 || !(lo..=hi).contains(&(value as f64)) {
                    return Err(Error::User(format!(
                        "storage value {value} is not a {} value",
                        dt.name()
                    )));
                }
                value
            }
        };
        self.write_src(start, shape, Src::Const(v))
    }

    /// Write storage values from `src` to the box `start .. start+shape` in LOD 0.
    fn write_src(&mut self, start: [usize; 3], shape: [usize; 3], src: Src) -> Result<()> {
        let m = &self.meta;
        if self.closed {
            return Err(Error::User("writer is closed".into()));
        }
        if (0..3).any(|d| start[d] > m.size[d] || shape[d] > m.size[d] - start[d]) {
            return Err(Error::User(format!(
                "write of {shape:?} at {start:?} is outside survey {:?}",
                m.size
            )));
        }
        let len = match src {
            Src::F32(d) | Src::Scale(d) => d.len(),
            Src::I8(d) => d.len(),
            Src::I16(d) => d.len(),
            Src::Const(_) => shape.iter().product(),
        };
        if len != shape.iter().product() {
            return Err(Error::User(format!(
                "data has {len} samples, shape {shape:?} needs {}",
                shape.iter().product::<usize>()
            )));
        }
        if shape.contains(&0) {
            return Ok(());
        }
        let dt = m.datatype;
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
        let to_storage = self.to_storage();
        let job = |bp: [usize; 3]| -> Result<((f32, f32), Option<NewBrick>)> {
            let org = [0, 1, 2].map(|d| bp[d] * bs[d]);
            let used = this.used(0, bp);
            // The part of `data` inside this brick (always inside the survey).
            let lo = [0, 1, 2].map(|d| org[d].max(start[d]));
            let hi = [0, 1, 2].map(|d| (org[d] + bs[d]).min(end[d]));
            let n = [0, 1, 2].map(|d| hi[d] - lo[d]);
            let idx = this.meta.brick_index(0, bp);
            let pending = this.pending.lock().unwrap().remove(&idx);
            // Range of the finite float values written (see `unaligned`).
            let mut range = (f32::INFINITY, f32::NEG_INFINITY);
            let edge = unaligned && used != bs;
            // As `store()`: an uncompressed data brick is overwritten in place, not made Constant.
            let in_place = this.precision.is_none()
                && matches!(decode_entry(this.lut[idx].load(Relaxed))?, Entry::Normal(_));
            if let (Src::Const(v), None, true, false) = (src, &pending, n == used, in_place) {
                this.count(bp, decode_entry(this.lut[idx].load(Relaxed))?, None, v);
                this.lut[idx].store(dt.const_entry(v), Relaxed);
                if !dt.is_int() {
                    let z = if edge { 0.0 } else { v };
                    for x in [v, z] {
                        if x.is_finite() {
                            range = (range.0.min(x), range.1.max(x));
                        }
                    }
                }
                return Ok((range, None));
            }
            let mut part = match pending {
                Some(p) => p,
                None if n == used => Partial {
                    bp,
                    data: vec![0.0; bs.iter().product()],
                    count: 0,
                },
                None => this.start_brick(idx, bp)?,
            };
            let (so, doff) = (
                [0, 1, 2].map(|d| lo[d] - start[d]),
                [0, 1, 2].map(|d| lo[d] - org[d]),
            );
            let dst = &mut part.data;
            match src {
                Src::F32(d) => copy_box(d, shape, so, dst, bs, doff, n, |v| v),
                Src::Scale(d) => copy_box(d, shape, so, dst, bs, doff, n, &to_storage),
                Src::I8(d) => copy_box(d, shape, so, dst, bs, doff, n, f32::from),
                Src::I16(d) => copy_box(d, shape, so, dst, bs, doff, n, f32::from),
                Src::Const(v) => fill_box(dst, bs, doff, n, v),
            }
            part.count += n.iter().product::<usize>();
            if !dt.is_int() {
                let (src, ss, b0, b1) = match &src {
                    _ if unaligned => {
                        if edge {
                            range = (0.0, 0.0);
                        }
                        (&part.data[..], bs, [0; 3], used)
                    }
                    // A box of n samples, all equal to v.
                    Src::Const(v) => (std::slice::from_ref(v), [1, 1, 1], [0; 3], [1, 1, 1]),
                    Src::F32(data) => (*data, shape, so, [0, 1, 2].map(|d| so[d] + n[d])),
                    _ => unreachable!("float files get F32 or Const"),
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
                return Ok((range, None));
            }
            Ok((range, this.store(idx, part)?))
        };
        // New bricks go to the file in job order (i, j, k), so each brick column of a write
        // is contiguous.
        let (mut rmin, mut rmax) = (self.rmin, self.rmax);
        for chunk in jobs.chunks(batch()) {
            let mut new = Vec::new();
            for r in par_map(chunk.to_vec(), job) {
                let ((lo, hi), b) = r?;
                (rmin, rmax) = (rmin.min(lo), rmax.max(hi));
                new.extend(b);
            }
            this.append(new)?;
        }
        (self.rmin, self.rmax) = (rmin, rmax);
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

    /// Pad and store a LOD-0 brick in place over an uncompressed brick; else encode it as a
    /// new brick for `append`.
    fn store(&self, idx: usize, mut p: Partial) -> Result<Option<NewBrick>> {
        let m = &self.meta;
        let used = self.used(0, p.bp);
        pad_brick(&mut p.data, m.bs, used, m.default_storage());
        let prior = decode_entry(self.lut[idx].load(Relaxed))?;
        self.count(p.bp, prior, Some(&p.data), 0.0);
        match prior {
            Entry::Normal(off) if self.precision.is_none() => {
                with_scratch(p.data.len() * m.datatype.itemsize(), |b| {
                    encode_samples(m.datatype, &p.data, b);
                    self.s.write_at(off, b)
                })?;
                Ok(None)
            }
            _ => Ok(self.encode_new(idx, &p.data, used)),
        }
    }

    /// Int files: count the in-survey samples of LOD-0 brick `bp` (storage values `data`, or
    /// all `v`) that is being stored over LUT entry `prior`.
    fn count(&self, bp: [usize; 3], prior: Entry, data: Option<&[f32]>, v: f32) {
        if self.counted.is_empty() {
            return;
        }
        let m = &self.meta;
        let (bs, used, base) = (m.bs, self.used(0, bp), m.datatype.limits().0 as i64);
        let block = &self.counted[bp[0] / 2 * m.lodsizes[0][1].div_ceil(2) + bp[1] / 2];
        if !matches!(prior, Entry::Missing) {
            block.lock().unwrap().1 = true;
            return;
        }
        let acc = match data {
            None => {
                let mut acc = IntAcc::EMPTY;
                acc.add(
                    v as i64,
                    used.iter().product::<usize>() as i64,
                    &self.hbins,
                    base,
                );
                acc
            }
            Some(d) => {
                let mut counts = vec![0u32; self.hbins.len()];
                for i in 0..used[0] {
                    for j in 0..used[1] {
                        let o = (i * bs[1] + j) * bs[2];
                        for &v in &d[o..o + used[2]] {
                            counts[(v as i64 - base) as usize] += 1;
                        }
                    }
                }
                self.int_acc(&counts)
            }
        };
        block.lock().unwrap().0.merge(&acc);
    }

    /// Exact statistics and histogram of int storage values from their counts (`counts[n]` =
    /// samples of value imin + n). Counting is faster than summing per sample.
    fn int_acc(&self, counts: &[u32]) -> IntAcc {
        let base = self.meta.datatype.limits().0 as i64;
        let mut acc = IntAcc::EMPTY;
        for (n, &c) in counts.iter().enumerate().filter(|c| *c.1 > 0) {
            acc.add(base + n as i64, c as i64, &self.hbins, base);
        }
        acc
    }

    /// Store the incomplete bricks, generate LODs, statistics and histogram, write
    /// the final header, sync, and rename the temporary file. Only the first call does
    /// work; after an error the file stays incomplete and drop deletes it.
    pub fn close(&mut self) -> Result<()> {
        if self.closed {
            return Ok(());
        }
        self.closed = true;
        let mut parts: Vec<_> = std::mem::take(&mut *self.pending.lock().unwrap())
            .into_iter()
            .collect();
        parts.sort_unstable_by_key(|(_, p)| p.bp);
        let mut parts = parts.into_iter().peekable();
        while parts.peek().is_some() {
            let new = par_map(parts.by_ref().take(batch()).collect(), |(idx, p)| {
                self.store(idx, p)
            });
            self.append(
                new.into_iter()
                    .collect::<Result<Vec<_>>>()?
                    .into_iter()
                    .flatten()
                    .collect(),
            )?;
        }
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

        // Pass A: statistics and histogram of each LOD-0 brick, the stored bricks read in file
        // order with joined reads. Per-brick statistics are merged below in a fixed order.
        // Int files count the stored bricks of a block when they are stored; only missing
        // bricks, and blocks with a brick stored twice, are counted here.
        let ls0 = m.lodsizes[0];
        let nbj = ls0[1].div_ceil(2);
        let block = |bp: [usize; 3]| bp[0] / 2 * nbj + bp[1] / 2;
        let counted: Vec<(IntAcc, bool)> = self
            .counted
            .iter()
            .map(|c| c.lock().unwrap().clone())
            .collect();
        let all: Vec<[usize; 3]> = (0..ls0[0])
            .flat_map(|i| (0..ls0[1]).flat_map(move |j| (0..ls0[2]).map(move |k| [i, j, k])))
            .collect();
        let (bricks, entries): (Vec<_>, Vec<_>) = all
            .iter()
            .copied()
            .zip(self.entries(&all)?)
            .filter(|(bp, (e, _))| {
                counted.is_empty() || counted[block(*bp)].1 || matches!(e, Entry::Missing)
            })
            .unzip();
        drop(all);
        let at: Vec<_> = entries
            .iter()
            .map(|&(e, cs)| stored_range(m, e, cs))
            .collect();
        let stats: Vec<Mutex<Stats>> = bricks.iter().map(|_| Mutex::new(Stats::EMPTY)).collect();
        let hists: Vec<Mutex<[u64; HIST_BINS]>> = (0..ls0[0].div_ceil(2) * nbj)
            .map(|_| Mutex::new([0; HIST_BINS]))
            .collect();
        fetch(&self.s, &at, IO_RUN, |n, bytes| {
            let bp = bricks[n];
            let (st, h) = self.brick_stats(bp, entries[n].0, bytes, &binner)?;
            *stats[n].lock().unwrap() = st;
            let mut acc = hists[block(bp)].lock().unwrap();
            acc.iter_mut().zip(&h).for_each(|(a, b)| *a += b);
            Ok(())
        })?;
        let mut blocks: Vec<(u64, Stats, [u64; HIST_BINS])> = hists
            .into_iter()
            .enumerate()
            .map(|(b, h)| {
                let mut h = h.into_inner().unwrap();
                let mut st = Stats::EMPTY;
                if let Some((acc, false)) = counted.get(b) {
                    st = acc.stats();
                    h.iter_mut().zip(&acc.h).for_each(|(a, b)| *a += b);
                }
                (morton(b / nbj, b % nbj), st, h)
            })
            .collect();
        // Bricks are in (i, j, k) order, so each block merges its bricks in a fixed order.
        for (n, bp) in bricks.iter().enumerate() {
            blocks[block(*bp)].1.merge(&stats[n].lock().unwrap());
        }
        drop(stats);
        blocks.sort_unstable_by_key(|b| b.0);
        let mut st = Stats::EMPTY;
        let mut bins = [0u64; HIST_BINS];
        let mut cum = vec![bins];
        for (_, s, h) in &blocks {
            st.merge(s);
            bins.iter_mut().zip(h).for_each(|(a, b)| *a += b);
            cum.push(bins);
        }
        let (imin, imax) = dt.limits();
        let factor = (HIST_BINS - 1) as f64 / (hmax - hmin);
        let lods = Lods {
            codes: blocks.iter().map(|b| b.0).collect(),
            cum,
            factor,
            offset: -hmin * factor,
            int_bins: if dt.is_int() {
                (imin as i32..=imax as i32)
                    .map(|v| weight_bin(v as f64, factor, -hmin * factor) as u8)
                    .collect()
            } else {
                vec![]
            },
        };
        if m.nlods() > 1 {
            self.build_lods(&lods)?;
        }
        Ok((st, bins, hmin, hmax))
    }

    /// LUT entry and compressed size of LOD-0 bricks.
    fn entries(&self, bricks: &[[usize; 3]]) -> Result<Vec<(Entry, usize)>> {
        let lut = self.lut_fn();
        bricks
            .iter()
            .map(|&bp| {
                let (raw, cs) = lut(self.meta.brick_index(0, bp));
                Ok((decode_entry(raw)?, cs))
            })
            .collect()
    }

    /// Statistics and histogram of the in-survey samples of LOD-0 brick `bp`; `bytes` is its
    /// stored data (empty for missing and constant bricks). Int bricks are measured on the
    /// raw storage values with exact integer sums.
    fn brick_stats(
        &self,
        bp: [usize; 3],
        entry: Entry,
        bytes: &[u8],
        binner: &Binner,
    ) -> Result<(Stats, [u64; HIST_BINS])> {
        let m = &self.meta;
        let (bs, used, dt) = (m.bs, self.used(0, bp), m.datatype);
        let n = used.iter().product::<usize>();
        let mut st = Stats::EMPTY;
        let mut h = [0u64; HIST_BINS];
        let rows = (0..used[0]).flat_map(|i| (0..used[1]).map(move |j| (i * bs[1] + j) * bs[2]));
        if bytes.is_empty() {
            let Brick::Const(v) = load_or_decode(m, &self.s, entry, bytes)? else {
                unreachable!("a brick without data is missing or constant")
            };
            st.add(v, n as i64);
            if let Some(b) = binner.bin(v) {
                h[b] += n as u64;
            }
        } else if let (Entry::Normal(_), true) = (entry, dt.is_int()) {
            let mut counts = vec![0u32; self.hbins.len()];
            for o in rows {
                if dt == DataType::Int8 {
                    for &x in &bytes[o..o + used[2]] {
                        counts[(x as i8 as i32 + 128) as usize] += 1;
                    }
                } else {
                    for x in bytes[2 * o..2 * (o + used[2])].as_chunks::<2>().0 {
                        counts[(i16::from_le_bytes(*x) as i32 + 32768) as usize] += 1;
                    }
                }
            }
            let acc = self.int_acc(&counts);
            (st, h) = (acc.stats(), acc.h);
        } else {
            let d = decode_brick(m, entry, bytes)?;
            for o in rows {
                for &v in &d[o..o + used[2]] {
                    st.add(v, 1);
                    if let Some(b) = binner.bin(v) {
                        h[b] += 1;
                    }
                }
            }
        }
        Ok((st, h))
    }

    /// LOD 1 and up (SPEC 5.3), the same bricks as the OpenZGY/Python octree, made as rows of
    /// brick columns. A LOD-L column (i, j) is bricks (i, j, all k), made from LOD L-1 columns
    /// (2i..2i+1, 2j..2j+1). LOD-1 rows are made in order from LOD-0 columns read with joined
    /// reads, so a file written in inline order is read about sequentially. Each higher LOD
    /// holds one row of decimated columns until the row after it is done.
    fn build_lods(&self, lods: &Lods) -> Result<()> {
        let m = &self.meta;
        let top = m.nlods() - 1;
        let mut held: Vec<Option<Vec<Vec<Oct>>>> = (0..top).map(|_| None).collect();
        for r1 in 0..m.lodsizes[1][0] {
            let (mut lod, mut r) = (1, r1);
            let mut row = self.lod_row(1, r1, [None, None], lods)?;
            while lod < top {
                if r % 2 == 0 && r + 1 < m.lodsizes[lod][0] {
                    held[lod] = Some(row);
                    break;
                }
                let first = held[lod].take();
                let below = match &first {
                    Some(f) => [Some(&f[..]), Some(&row[..])],
                    None => [Some(&row[..]), None],
                };
                let next = self.lod_row(lod + 1, r / 2, below, lods)?;
                (row, lod, r) = (next, lod + 1, r / 2);
            }
        }
        Ok(())
    }

    /// Make and store row `r` of LOD `lod` (>= 1). `below` = LOD lod-1 rows 2r and 2r+1 as
    /// decimated columns (for LOD 1 the LOD-0 columns are read here). Returns the decimated
    /// columns of this row for the next LOD.
    fn lod_row(
        &self,
        lod: usize,
        r: usize,
        below: [Option<&[Vec<Oct>]>; 2],
        lods: &Lods,
    ) -> Result<Vec<Vec<Oct>>> {
        let [_, nj, nk] = self.meta.lodsizes[lod];
        par_map((0..nj).collect(), |j| -> Result<Vec<Oct>> {
            let read;
            let cols: [[&[Oct]; 2]; 2] = if lod == 1 {
                read = self.leaf_columns(r, j, lods)?;
                [0, 1].map(|a| [0, 1].map(|b| &read[a][b][..]))
            } else {
                [0, 1].map(|a| {
                    [0, 1].map(|b| {
                        below[a]
                            .and_then(|row| row.get(2 * j + b))
                            .map_or(&[][..], |c| &c[..])
                    })
                })
            };
            let (mut out, mut new) = (Vec::with_capacity(nk), Vec::new());
            for k in 0..nk {
                let octs: [&Oct; 8] = std::array::from_fn(|n| {
                    cols[n >> 2][(n >> 1) & 1]
                        .get(2 * k + (n & 1))
                        .unwrap_or(&Oct::Missing)
                });
                let (o, b) = self.lod_brick(lod, [r, j, k], octs, lods)?;
                out.push(o);
                new.extend(b);
            }
            self.append(new)?;
            Ok(out)
        })
        .into_iter()
        .collect()
    }

    /// Read LOD-0 columns (2r..2r+1, 2j..2j+1) and decimate their bricks for LOD-1 column (r, j).
    /// Columns outside the survey are empty.
    fn leaf_columns(&self, r: usize, j: usize, lods: &Lods) -> Result<[[Vec<Oct>; 2]; 2]> {
        let m = &self.meta;
        let ls0 = m.lodsizes[0];
        let mut bricks = vec![];
        for i in [2 * r, 2 * r + 1].into_iter().filter(|&i| i < ls0[0]) {
            for jj in [2 * j, 2 * j + 1].into_iter().filter(|&jj| jj < ls0[1]) {
                bricks.extend((0..ls0[2]).map(|k| [i, jj, k]));
            }
        }
        let entries = self.entries(&bricks)?;
        let at: Vec<_> = entries
            .iter()
            .map(|&(e, cs)| stored_range(m, e, cs))
            .collect();
        let octs: Vec<Mutex<Oct>> = bricks.iter().map(|_| Mutex::new(Oct::Missing)).collect();
        let hist = lods.hist(0, r, j);
        fetch(&self.s, &at, IO_RUN, |n, bytes| {
            *octs[n].lock().unwrap() = match load_or_decode(m, &self.s, entries[n].0, bytes)? {
                Brick::Const(v) => Oct::Const(v),
                Brick::Dense(mut d) => {
                    // Re-pad: lossy ZFP padding is not an exact copy of the last plane.
                    pad_brick(&mut d, m.bs, self.used(0, bricks[n]), m.default_storage());
                    Oct::Dense(self.decimate(&d, hist, lods))
                }
            };
            Ok(())
        })?;
        let mut out: [[Vec<Oct>; 2]; 2] = Default::default();
        for (bp, o) in bricks.iter().zip(octs) {
            out[bp[0] - 2 * r][bp[1] - 2 * j].push(o.into_inner().unwrap());
        }
        Ok(out)
    }

    /// Make LOD `lod` (>= 1) brick `bp` from the decimated octants of its 8 children
    /// (index n: i bit 4, j bit 2, k bit 1), as in OpenZGY/Python. Returns its decimated
    /// octant for the parent (Missing at the top LOD) and the brick to append, if any.
    fn lod_brick(
        &self,
        lod: usize,
        bp: [usize; 3],
        octs: [&Oct; 8],
        lods: &Lods,
    ) -> Result<(Oct, Option<NewBrick>)> {
        let m = &self.meta;
        let (bs, half) = (m.bs, m.bs.map(|n| n / 2));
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
            let o = if lod + 1 < m.nlods() {
                Oct::Const(consts[0])
            } else {
                Oct::Missing
            };
            return Ok((o, None));
        }
        let default = m.default_storage();
        let mut brick = vec![default; bs.iter().product()];
        for (n, o) in octs.iter().enumerate() {
            let bit = [n >> 2, (n >> 1) & 1, n & 1];
            let off = [0, 1, 2].map(|d| bit[d] * half[d]);
            match o {
                Oct::Missing => {}
                Oct::Const(v) => fill_box(&mut brick, bs, off, half, *v),
                Oct::Dense(d) => copy_box(d, half, [0; 3], &mut brick, bs, off, half, |v| v),
            }
        }
        let used = self.used(lod, bp);
        pad_brick(&mut brick, bs, used, default);
        let new = self.encode_new(idx, &brick, used);
        let o = if lod + 1 < m.nlods() {
            Oct::Dense(self.decimate(&brick, lods.hist(lod, bp[0] / 2, bp[1] / 2), lods))
        } else {
            Oct::Missing
        };
        Ok((o, new))
    }

    /// WeightedAverage 2x2x2 decimation (SPEC 5.3.1).
    fn decimate(&self, x: &[f32], hist: &[u64; HIST_BINS], lods: &Lods) -> Vec<f32> {
        let wtab: Vec<f64> = hist.iter().map(|&c| 1.0 / c.max(1) as f64).collect();
        let bs = self.meta.bs;
        if self.meta.datatype.is_int() {
            let (imin, imax) = self.meta.datatype.limits();
            let base = imin as i32;
            decimate_with(
                x,
                bs,
                |v| {
                    let w = wtab[lods.int_bins[(v as i32 - base) as usize] as usize];
                    (v as f64 * w, w)
                },
                |r| rint(r.clamp(imin, imax)) as f32,
            )
        } else {
            decimate_with(
                x,
                bs,
                |v| {
                    if !v.is_finite() {
                        return (0.0, 0.0);
                    }
                    let v = v as f64;
                    let w = wtab[weight_bin(v, lods.factor, lods.offset)];
                    (v * w, w)
                },
                |r| r as f32,
            )
        }
    }
}

/// A brick from its stored data `bytes` (empty for missing and constant bricks).
fn load_or_decode(m: &Meta, s: &dyn Storage, entry: Entry, bytes: &[u8]) -> Result<Brick> {
    if bytes.is_empty() {
        load_brick(m, s, entry, 0)
    } else {
        Ok(Brick::Dense(decode_brick(m, entry, bytes)?))
    }
}

/// Histogram bin of value `v` for WeightedAverage (SPEC 5.3.1).
fn weight_bin(v: f64, factor: f64, offset: f64) -> usize {
    rint(v * factor + offset).clamp(0.0, (HIST_BINS - 1) as f64) as usize
}

/// 2x2x2 weighted average of brick `x` (shape `bs`): `weight(v)` = (v*w, w); `finish` maps
/// num/den to the output value.
fn decimate_with(
    x: &[f32],
    bs: [usize; 3],
    weight: impl Fn(f32) -> (f64, f64),
    finish: impl Fn(f64) -> f32,
) -> Vec<f32> {
    let h = bs.map(|n| n / 2);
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
                out[(i * h[1] + j) * h[2] + k] = finish(if den == 0.0 { 0.0 } else { num / den });
            }
        }
    }
    out
}

impl<S: Storage> Drop for Writer<S> {
    /// Not closed, or close failed: the output is incomplete, so delete it.
    fn drop(&mut self) {
        if let Some((tmp, _)) = self.rename.take() {
            let _ = std::fs::remove_file(tmp);
        }
    }
}

/// Copy box `n` from `src` (shape `ss`, at `so`) to `dst` (shape `ds`, at `doff`), mapping
/// each sample with `f`.
#[allow(clippy::too_many_arguments)]
fn copy_box<T: Copy>(
    src: &[T],
    ss: [usize; 3],
    so: [usize; 3],
    dst: &mut [f32],
    ds: [usize; 3],
    doff: [usize; 3],
    n: [usize; 3],
    f: impl Fn(T) -> f32,
) {
    if n.contains(&0) {
        return;
    }
    for i in 0..n[0] {
        for j in 0..n[1] {
            let s = ((so[0] + i) * ss[1] + so[1] + j) * ss[2] + so[2];
            let d = ((doff[0] + i) * ds[1] + doff[1] + j) * ds[2] + doff[2];
            for (o, &v) in dst[d..d + n[2]].iter_mut().zip(&src[s..s + n[2]]) {
                *o = f(v);
            }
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
