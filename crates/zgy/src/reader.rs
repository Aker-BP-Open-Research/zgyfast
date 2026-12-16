//! Reading bricks and regions.

use crate::meta::{decode_entry, DataType, Entry, Meta};
use crate::{par_map, with_scratch, Error, MemFile, Result, Storage};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, RwLock};

/// A decoded brick in the storage domain (int8/int16 values held exactly as f32).
pub(crate) enum Brick {
    Const(f32),
    Dense(Vec<f32>),
}

/// Convert little-endian storage bytes to f32 storage values.
pub(crate) fn decode_samples(dt: DataType, bytes: &[u8], out: &mut [f32]) {
    match dt {
        DataType::Int8 => out
            .iter_mut()
            .zip(bytes)
            .for_each(|(o, &b)| *o = b as i8 as f32),
        DataType::Int16 => out
            .iter_mut()
            .zip(bytes.as_chunks::<2>().0)
            .for_each(|(o, c)| *o = i16::from_le_bytes(*c) as f32),
        DataType::Float32 => out
            .iter_mut()
            .zip(bytes.as_chunks::<4>().0)
            .for_each(|(o, c)| *o = f32::from_le_bytes(*c)),
    }
}

/// Decode storage bytes into a new Vec (no zero-fill first).
fn decode_vec(dt: DataType, bytes: &[u8]) -> Vec<f32> {
    match dt {
        DataType::Int8 => bytes.iter().map(|&b| b as i8 as f32).collect(),
        DataType::Int16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| i16::from_le_bytes(*c) as f32)
            .collect(),
        DataType::Float32 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect(),
    }
}

/// v1 bricks store traces in 8x8 sub-tiles; map a C-order sample index to its file index.
fn v1_index(c: usize) -> usize {
    let (k, sj, tj, si, ti) = (c & 63, (c >> 6) & 7, (c >> 9) & 7, (c >> 12) & 7, c >> 15);
    ((((ti * 8 + tj) * 8 + si) * 8 + sj) << 6) | k
}

/// Decode the bytes of one whole stored brick (storage domain).
pub(crate) fn decode_brick(m: &Meta, entry: Entry, bytes: &[u8]) -> Result<Vec<f32>> {
    if let Entry::Compressed(_) = entry {
        let (v, shape) = zgy_zfp::decompress(bytes)?;
        if shape != m.bs {
            return Err(Error::Format(format!(
                "compressed brick has shape {shape:?}"
            )));
        }
        return Ok(v);
    }
    let v = decode_vec(m.datatype, bytes);
    if m.version == 1 {
        return Ok((0..v.len()).map(|c| v[v1_index(c)]).collect());
    }
    Ok(v)
}

/// What a whole-brick read needs: no bytes (a cached, missing or constant brick), or the
/// (offset, length) of the stored brick.
fn brick_need(
    m: &Meta,
    cache: Option<&Cache>,
    idx: usize,
    entry: Entry,
    csize: usize,
) -> (Need, (u64, usize)) {
    match entry {
        Entry::Missing => (Need::Const(m.default_storage()), (0, 0)),
        Entry::Constant(bits) => (Need::Const(m.datatype.const_value(bits)), (0, 0)),
        Entry::Normal(off) | Entry::Compressed(off) => match cache.and_then(|c| c.get(idx)) {
            Some(v) => (Need::Hit(v), (0, 0)),
            None if matches!(entry, Entry::Compressed(_)) => (Need::Whole(entry), (off, csize)),
            None => (Need::Whole(entry), (off, m.brick_bytes())),
        },
    }
}

/// Byte range (offset, length) of the stored data of a brick; (0, 0) if it has none.
pub(crate) fn stored_range(m: &Meta, entry: Entry, csize: usize) -> (u64, usize) {
    brick_need(m, None, 0, entry, csize).1
}

/// Read and decode one whole brick (storage domain).
pub(crate) fn load_brick(m: &Meta, s: &dyn Storage, entry: Entry, csize: usize) -> Result<Brick> {
    Ok(match brick_need(m, None, 0, entry, csize) {
        (Need::Const(v), _) => Brick::Const(v),
        (_, (off, n)) => Brick::Dense(with_scratch(n, |bytes| -> Result<_> {
            s.read_at(off, bytes)?;
            decode_brick(m, entry, bytes)
        })?),
    })
}

/// The data source of one brick of a read.
enum Need {
    /// Decoded brick from the cache.
    Hit(Arc<Vec<f32>>),
    /// Every sample has this storage value.
    Const(f32),
    /// Samples from byte `first` of the brick on (uncompressed bricks only).
    Span(usize),
    /// The whole stored brick, decoded and then cached.
    Whole(Entry),
}

/// Read the byte ranges `at` (offset, length) and call `f(i, bytes of at[i])` for each, in
/// parallel. A range of length 0 is not read (`f` gets no bytes). Nearby ranges are read
/// together: a range joins the run before it (by offset) while the run reads at most
/// twice the bytes it needs and at most `limit` bytes. With `s.io_threads()`, those
/// threads read the runs and rayon decodes the ranges of each run as soon as it arrives.
/// `f` must not call `with_scratch` or start parallel work.
pub(crate) fn fetch(
    s: &dyn Storage,
    at: &[(u64, usize)],
    limit: usize,
    f: impl Fn(usize, &[u8]) -> Result<()> + Sync + Send,
) -> Result<()> {
    let mut order: Vec<usize> = (0..at.len()).collect();
    order.sort_unstable_by_key(|&i| (at[i].1 > 0, at[i].0));
    let limit = limit as u64;
    // Runs: (start, end, bytes needed, ranges).
    let mut runs: Vec<(u64, u64, u64, Vec<usize>)> = vec![];
    for i in order {
        let (o, n) = (at[i].0, at[i].1 as u64);
        let joined = |r: &(u64, u64, u64, Vec<usize>)| r.1.max(o + n) - r.0;
        match runs.last_mut() {
            Some(r) if n > 0 && r.2 > 0 && joined(r) <= limit.min(2 * (r.2 + n)) => {
                r.1 = r.1.max(o + n);
                r.2 += n;
                r.3.push(i);
            }
            _ => runs.push((o, o + n, n, vec![i])),
        }
    }
    let slice = |bytes: &[u8], lo: u64, i: usize| {
        let o = (at[i].0 - lo) as usize;
        f(i, &bytes[o..o + at[i].1])
    };
    #[cfg(feature = "parallel")]
    if s.io_threads() > 0 && crate::parallel() && runs.iter().any(|r| r.1 > r.0) {
        use std::sync::atomic::AtomicUsize;
        let (next, error) = (AtomicUsize::new(0), Mutex::new(None));
        let fail = |e: Error| _ = error.lock().unwrap().get_or_insert(e);
        let (runs, slice, fail) = (&runs, &slice, &fail);
        rayon::in_place_scope(|sc| {
            std::thread::scope(|io| {
                for _ in 0..s.io_threads().min(runs.len()) {
                    io.spawn(|| {
                        while let Some((lo, hi, _, ranges)) = runs.get(next.fetch_add(1, Relaxed)) {
                            if error.lock().unwrap().is_some() {
                                return;
                            }
                            let mut bytes = vec![0u8; (hi - lo) as usize];
                            if let Err(e) = s.read_at(*lo, &mut bytes).map_err(Error::from) {
                                return fail(e);
                            }
                            let bytes = Arc::new(bytes);
                            for &i in ranges {
                                let bytes = bytes.clone();
                                sc.spawn(move |_| {
                                    if let Err(e) = slice(&bytes, *lo, i) {
                                        fail(e)
                                    }
                                });
                            }
                        }
                    });
                }
            })
        });
        return error.into_inner().unwrap().map_or(Ok(()), Err);
    }
    let res = par_map(runs, |(lo, hi, _, ranges)| -> Result<()> {
        if lo == hi {
            return ranges.iter().try_for_each(|&i| f(i, &[]));
        }
        with_scratch((hi - lo) as usize, |bytes| -> Result<()> {
            s.read_at(lo, bytes)?;
            ranges.iter().try_for_each(|&i| slice(bytes, lo, i))
        })
    });
    res.into_iter().collect()
}

/// Raw output pointer shared by brick jobs that write disjoint boxes.
#[derive(Clone, Copy)]
struct OutPtr(*mut f32);
unsafe impl Send for OutPtr {}
unsafe impl Sync for OutPtr {}

/// LRU cache of decoded bricks (storage domain), keyed by brick LUT index.
///
/// A brick goes into the cache when a read needs most of it (crossline, z-slice, ZFP)
/// or when a small read (inline, trace) touches it a third time, or a second time
/// right after the previous read of it (sequential iteration). So iterating over
/// lines reads each brick about once, and one random inline still reads only what it needs.
pub(crate) struct Cache {
    cap: usize,
    tick: AtomicU64,
    bricks: RwLock<HashMap<usize, CacheEntry>>,
    /// Small reads per brick: (count, end byte of the last read).
    touched: Mutex<HashMap<usize, (u8, usize)>>,
}

struct CacheEntry {
    data: Arc<Vec<f32>>,
    used: AtomicU64,
}

impl Cache {
    /// Capacity = the largest slab one brick thick, the most that iterating lines in
    /// any direction reuses (pyzgy keeps a 64-line chunk of the same size).
    fn new(m: &Meta) -> Self {
        let l = m.lodsizes[0];
        Cache {
            cap: (l[0] * l[2]).max(l[1] * l[2]).max(l[0] * l[1]),
            tick: AtomicU64::new(0),
            bricks: RwLock::default(),
            touched: Mutex::default(),
        }
    }
    fn get(&self, idx: usize) -> Option<Arc<Vec<f32>>> {
        let map = self.bricks.read().unwrap();
        let e = map.get(&idx)?;
        e.used.store(self.tick.fetch_add(1, Relaxed), Relaxed);
        Some(e.data.clone())
    }
    fn insert(&self, idx: usize, data: Arc<Vec<f32>>) {
        let used = AtomicU64::new(self.tick.fetch_add(1, Relaxed));
        let mut map = self.bricks.write().unwrap();
        let mut old = vec![];
        if map.len() >= self.cap && !map.contains_key(&idx) {
            // Drop the least recently used half in one pass: one O(cap) scan per cap/2 inserts.
            // One scan per insert held the lock for 10 s when a z-slice read moved a full
            // cache (103k bricks) to the next brick layer.
            let mut ticks: Vec<u64> = map.values().map(|e| e.used.load(Relaxed)).collect();
            let half = ticks.len().div_ceil(2);
            let cut = *ticks.select_nth_unstable(half - 1).1;
            old = map.extract_if(|_, e| e.used.load(Relaxed) <= cut).collect();
        }
        map.insert(idx, CacheEntry { data, used });
        drop(map);
        drop(old); // free the bricks after the lock is released
    }
    /// Record a small read of bytes `first..last` of brick `idx`; true if the
    /// brick should be loaded whole: from the third touch on (two random small
    /// reads cost less than one whole brick), or when this read starts where the
    /// previous one ended (next inline or trace of an iteration).
    fn touch(&self, idx: usize, first: usize, last: usize) -> bool {
        let mut t = self.touched.lock().unwrap();
        if t.len() > 4 * self.cap {
            t.clear();
        }
        let e = t.entry(idx).or_insert((0, usize::MAX));
        let sequential = e.1 == first;
        *e = (e.0.saturating_add(1), last);
        e.0 >= 3 || sequential
    }
}

/// Brick positions that the box `start .. start+size` at `lod` touches (none if the box is
/// empty); an error if the box is outside the survey.
fn bricks_of(m: &Meta, lod: usize, start: [usize; 3], size: [usize; 3]) -> Result<Vec<[usize; 3]>> {
    let ssz = m.size_at(lod.min(m.nlods().saturating_sub(1)));
    if lod >= m.nlods() || (0..3).any(|d| start[d] > ssz[d] || size[d] > ssz[d] - start[d]) {
        return Err(Error::User(format!(
            "read of {size:?} at {start:?} lod {lod} is outside survey {ssz:?}"
        )));
    }
    if size.contains(&0) {
        return Ok(vec![]);
    }
    let bs = m.bs;
    let b0 = [0, 1, 2].map(|d| start[d] / bs[d]);
    let b1 = [0, 1, 2].map(|d| (start[d] + size[d] - 1) / bs[d]);
    let mut bricks = Vec::new();
    for bi in b0[0]..=b1[0] {
        for bj in b0[1]..=b1[1] {
            for bk in b0[2]..=b1[2] {
                bricks.push([bi, bj, bk]);
            }
        }
    }
    Ok(bricks)
}

/// Read a region at `lod` into `out` (C order, shape `size`).
/// `convert`: true = float values, false = storage values.
/// `lut(i)` gives the brick LUT entry and the compressed size for LUT index i.
#[allow(clippy::too_many_arguments)]
pub(crate) fn read_region(
    m: &Meta,
    s: &dyn Storage,
    lut: &(dyn Fn(usize) -> (u64, usize) + Sync),
    cache: Option<&Cache>,
    lod: usize,
    start: [usize; 3],
    size: [usize; 3],
    out: &mut [f32],
    convert: bool,
) -> Result<()> {
    if out.len() != size.iter().product() {
        return Err(Error::User(format!(
            "buffer of {} samples for a read of {size:?}",
            out.len()
        )));
    }
    let bricks = bricks_of(m, lod, start, size)?;
    if bricks.is_empty() {
        return Ok(());
    }
    let bs = m.bs;
    let (a, b) = if convert { m.scale() } else { (1.0, 0.0) };
    let (a, b) = (a as f32, b as f32);
    let identity = a == 1.0 && b == 0.0;
    let item = m.datatype.itemsize();
    // Plan each brick (cache lookups and touches in brick order), then read and decode.
    let mut jobs = Vec::with_capacity(bricks.len());
    let mut at = Vec::with_capacity(bricks.len());
    for bp in bricks {
        let org = [0, 1, 2].map(|d| bp[d] * bs[d]);
        let lo = [0, 1, 2].map(|d| start[d].max(org[d]) - org[d]);
        let hi = [0, 1, 2].map(|d| (start[d] + size[d]).min(org[d] + bs[d]) - org[d]);
        let idx = m.brick_index(lod, bp);
        let (raw, csize) = lut(idx);
        let entry = decode_entry(raw)?;
        let first = ((lo[0] * bs[1] + lo[1]) * bs[2] + lo[2]) * item;
        let last = (((hi[0] - 1) * bs[1] + hi[1] - 1) * bs[2] + hi[2]) * item;
        let whole = lo == [0; 3] && hi == bs;
        let (need, range) = match brick_need(m, cache, idx, entry, csize) {
            // Read only the byte span that covers the box: whole bricks, small
            // reads that are neither repeated nor sequential, and all reads without a cache.
            (Need::Whole(Entry::Normal(off)), _)
                if m.version > 1
                    && (whole
                        || cache.is_none_or(|c| {
                            4 * (last - first) < m.brick_bytes() && !c.touch(idx, first, last)
                        })) =>
            {
                (Need::Span(first), (off + first as u64, last - first))
            }
            n => n,
        };
        jobs.push((org, lo, hi, idx, whole, need));
        at.push(range);
    }
    let ptr = OutPtr(out.as_mut_ptr());
    fetch(s, &at, s.join_limit(), |i, bytes| -> Result<()> {
        #[allow(clippy::redundant_locals)] // capture the Send wrapper, not its raw pointer field
        let ptr = ptr;
        let (org, lo, hi, idx, whole, need) = &jobs[i];
        let (org, lo, hi) = (*org, *lo, *hi);
        let run = hi[2] - lo[2];
        // Output run of local (i, j, lo[2] .. hi[2]).
        let dst = |i: usize, j: usize| {
            let o = ((org[0] + i - start[0]) * size[1] + (org[1] + j - start[1])) * size[2]
                + (org[2] + lo[2] - start[2]);
            // SAFETY: each brick writes only its own (i, j, k) box of `out`, and the boxes are disjoint.
            unsafe { std::slice::from_raw_parts_mut(ptr.0.add(o), run) }
        };
        let finish = |d: &mut [f32]| {
            if !identity {
                d.iter_mut().for_each(|v| *v = *v * a + b);
            }
        };
        let rows = || (lo[0]..hi[0]).flat_map(|i| (lo[1]..hi[1]).map(move |j| (i, j)));
        let copy_dense = |data: &[f32]| {
            for (i, j) in rows() {
                let o = (i * bs[1] + j) * bs[2] + lo[2];
                let d = dst(i, j);
                d.copy_from_slice(&data[o..o + run]);
                finish(d);
            }
        };
        match need {
            Need::Hit(v) => copy_dense(v),
            Need::Const(v) => {
                let v = if identity { *v } else { *v * a + b };
                rows().for_each(|(i, j)| dst(i, j).fill(v));
            }
            Need::Span(first) => {
                for (i, j) in rows() {
                    let o = ((i * bs[1] + j) * bs[2] + lo[2]) * item - first;
                    let d = dst(i, j);
                    decode_samples(m.datatype, &bytes[o..o + run * item], d);
                    finish(d);
                }
            }
            Need::Whole(entry) => {
                let data = decode_brick(m, *entry, bytes)?;
                copy_dense(&data);
                if let Some(c) = cache.filter(|_| !whole) {
                    c.insert(*idx, Arc::new(data));
                }
            }
        }
        Ok(())
    })
}

/// Read-only access to a ZGY file.
pub struct Reader<S: Storage> {
    s: S,
    meta: Meta,
    /// Compressed brick sizes, indexed like the brick LUT (0 for other entries).
    csize: Vec<usize>,
    cache: Cache,
}

#[cfg(any(unix, windows))]
impl Reader<std::fs::File> {
    pub fn open(path: impl AsRef<std::path::Path>) -> Result<Self> {
        Self::new(std::fs::File::open(path)?)
    }
}

impl Reader<MemFile> {
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self> {
        Self::new(MemFile::new(bytes))
    }
}

impl<S: Storage> Reader<S> {
    pub fn new(s: S) -> Result<Self> {
        let eof = s.len()?;
        let rd = |off: u64, n: usize| -> Result<Vec<u8>> {
            // Check before allocating: header fields of a damaged file can be huge.
            if off.checked_add(n as u64).is_none_or(|e| e > eof) {
                return Err(Error::Format("file is truncated".into()));
            }
            let mut v = vec![0u8; n];
            s.read_at(off, &mut v)
                .map_err(|_| Error::Format("file is truncated".into()))?;
            Ok(v)
        };
        let meta = Meta::parse(&rd)?;
        // Compressed size = distance to the next brick start (or EOF), at most one brick (SPEC 3.2).
        let mut starts = Vec::with_capacity(meta.blut.len());
        for (i, &v) in meta.blut.iter().enumerate() {
            match decode_entry(v)? {
                Entry::Normal(o) | Entry::Compressed(o) => starts.push((o, i)),
                _ => {}
            }
        }
        starts.sort_unstable();
        let bb = meta.brick_bytes() as u64;
        let mut csize = vec![0; meta.blut.len()];
        for (n, &(o, i)) in starts.iter().enumerate() {
            let end = starts.get(n + 1).map_or(eof, |e| e.0).min(eof).min(o + bb);
            csize[i] = end.saturating_sub(o) as usize;
        }
        Ok(Reader {
            s,
            cache: Cache::new(&meta),
            meta,
            csize,
        })
    }

    pub fn meta(&self) -> &Meta {
        &self.meta
    }

    /// Read float values of a region at `lod` into `out` (C order, shape `size`).
    pub fn read_into(
        &self,
        lod: usize,
        start: [usize; 3],
        size: [usize; 3],
        out: &mut [f32],
    ) -> Result<()> {
        let lut = |i: usize| (self.meta.blut[i], self.csize[i]);
        read_region(
            &self.meta,
            &self.s,
            &lut,
            Some(&self.cache),
            lod,
            start,
            size,
            out,
            true,
        )
    }

    /// The value of every sample of the box `start .. start+size` at `lod` if the brick LUT
    /// shows that they are all the same (only Constant and Missing bricks), else None. As
    /// OpenZGY `readconst`, no sample data is read, so a box of stored bricks gives None
    /// even if its samples are all the same. `as_float`: float value, else storage value.
    pub fn read_const(
        &self,
        lod: usize,
        start: [usize; 3],
        size: [usize; 3],
        as_float: bool,
    ) -> Result<Option<f32>> {
        let m = &self.meta;
        let mut value: Option<f32> = None;
        for bp in bricks_of(m, lod, start, size)? {
            let v = match decode_entry(m.blut[m.brick_index(lod, bp)])? {
                Entry::Missing => m.default_storage(),
                Entry::Constant(bits) => m.datatype.const_value(bits),
                _ => return Ok(None),
            };
            if value.is_some_and(|w| w != v && !(w.is_nan() && v.is_nan())) {
                return Ok(None);
            }
            value = Some(v);
        }
        let (a, b) = m.scale();
        Ok(value.map(|v| if as_float { v * a as f32 + b as f32 } else { v }))
    }

    pub fn read(&self, lod: usize, start: [usize; 3], size: [usize; 3]) -> Result<Vec<f32>> {
        let mut out = vec![0f32; size.iter().product()];
        self.read_into(lod, start, size, &mut out)?;
        Ok(out)
    }

    /// Read the samples `k0 .. k0 + nk` of the traces at `(i, j)` positions in `lod`, as
    /// float values, shape `(traces.len(), nk)`. Each brick is decoded once, and all
    /// bricks are read in parallel, so an arbitrary polyline costs one pass over its bricks.
    pub fn read_traces(
        &self,
        lod: usize,
        traces: &[[usize; 2]],
        k0: usize,
        nk: usize,
    ) -> Result<Vec<f32>> {
        let m = &self.meta;
        let ssz = m.size_at(lod.min(m.nlods().saturating_sub(1)));
        if lod >= m.nlods()
            || k0 > ssz[2]
            || nk > ssz[2] - k0
            || traces.iter().any(|t| t[0] >= ssz[0] || t[1] >= ssz[1])
        {
            return Err(Error::User(format!(
                "trace read at lod {lod}, samples {k0}..{} is outside survey {ssz:?}",
                k0.saturating_add(nk)
            )));
        }
        let mut out = vec![0f32; traces.len() * nk];
        if traces.is_empty() || nk == 0 {
            return Ok(out);
        }
        let bs = m.bs;
        let (a, b) = m.scale();
        let (a, b) = (a as f32, b as f32);
        // Traces grouped by brick column.
        let mut cols: HashMap<[usize; 2], Vec<usize>> = HashMap::new();
        for (p, t) in traces.iter().enumerate() {
            cols.entry([t[0] / bs[0], t[1] / bs[1]])
                .or_default()
                .push(p);
        }
        let kb = k0 / bs[2]..=(k0 + nk - 1) / bs[2];
        let mut jobs = vec![];
        let mut at = vec![];
        for (c, ps) in &cols {
            for bk in kb.clone() {
                let bp = [c[0], c[1], bk];
                let idx = m.brick_index(lod, bp);
                let (need, range) = brick_need(
                    m,
                    Some(&self.cache),
                    idx,
                    decode_entry(m.blut[idx])?,
                    self.csize[idx],
                );
                jobs.push((bp, ps, idx, need));
                at.push(range);
            }
        }
        let ptr = OutPtr(out.as_mut_ptr());
        fetch(
            &self.s,
            &at,
            self.s.join_limit(),
            |n, bytes| -> Result<()> {
                #[allow(clippy::redundant_locals)]
                // capture the Send wrapper, not its raw pointer field
                let ptr = ptr;
                let (bp, ps, idx, need) = &jobs[n];
                let lo = k0.max(bp[2] * bs[2]);
                let hi = (k0 + nk).min((bp[2] + 1) * bs[2]);
                // SAFETY: each (trace, brick) pair writes its own run of `out`; runs are disjoint.
                let dst = |p: usize| unsafe {
                    std::slice::from_raw_parts_mut(ptr.0.add(p * nk + lo - k0), hi - lo)
                };
                // ponytail: always loads whole bricks (ZFP needs it); per-trace byte reads
                // would read less from uncompressed files with few traces per brick.
                let data = match need {
                    Need::Const(v) => {
                        let v = v * a + b;
                        ps.iter().for_each(|&p| dst(p).fill(v));
                        return Ok(());
                    }
                    Need::Hit(v) => v.clone(),
                    Need::Whole(entry) => {
                        let v = Arc::new(decode_brick(m, *entry, bytes)?);
                        self.cache.insert(*idx, v.clone());
                        v
                    }
                    Need::Span(_) => unreachable!(),
                };
                let base = lo - bp[2] * bs[2];
                for &p in ps.iter() {
                    let [i, j] = traces[p];
                    let o = ((i % bs[0]) * bs[1] + j % bs[1]) * bs[2] + base;
                    for (d, &s) in dst(p).iter_mut().zip(&data[o..o + hi - lo]) {
                        *d = s * a + b;
                    }
                }
                Ok(())
            },
        )?;
        Ok(out)
    }

    /// World corners (SPEC 2.4); None if the file has no world coordinates.
    pub fn corners(&self) -> Option<[[f64; 2]; 4]> {
        self.meta.corners()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_cache_drops_the_least_recently_used_half() {
        let c = Cache {
            cap: 4,
            tick: AtomicU64::new(0),
            bricks: RwLock::default(),
            touched: Mutex::default(),
        };
        for i in 0..4 {
            c.insert(i, Arc::new(vec![i as f32]));
        }
        assert!(c.get(0).is_some()); // 0 is now the most recently used
        c.insert(4, Arc::new(vec![4.0]));
        let mut kept: Vec<usize> = c.bricks.read().unwrap().keys().copied().collect();
        kept.sort();
        assert_eq!(kept, [0, 3, 4]);
    }
}
