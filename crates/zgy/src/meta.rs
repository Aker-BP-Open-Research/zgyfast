//! ZGY headers: parse, serialize, and derived values (SPEC.md sections 1-4).

use crate::{Error, Result};

pub const HIST_BINS: usize = 256;

/// Sample type in the file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DataType {
    Int8,
    Int16,
    Float32,
}

impl DataType {
    pub fn code(self) -> u8 {
        match self {
            DataType::Int8 => 0,
            DataType::Int16 => 2,
            DataType::Float32 => 6,
        }
    }
    pub fn from_code(c: u8) -> Result<Self> {
        match c {
            0 => Ok(DataType::Int8),
            2 => Ok(DataType::Int16),
            6 => Ok(DataType::Float32),
            _ => Err(Error::Format(format!("unsupported datatype {c}"))),
        }
    }
    pub fn itemsize(self) -> usize {
        match self {
            DataType::Int8 => 1,
            DataType::Int16 => 2,
            DataType::Float32 => 4,
        }
    }
    pub fn is_int(self) -> bool {
        self != DataType::Float32
    }
    /// Storage limits (imin, imax) of an integer type.
    pub fn limits(self) -> (f64, f64) {
        match self {
            DataType::Int8 => (-128.0, 127.0),
            DataType::Int16 => (-32768.0, 32767.0),
            DataType::Float32 => (f64::NEG_INFINITY, f64::INFINITY),
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            DataType::Int8 => "int8",
            DataType::Int16 => "int16",
            DataType::Float32 => "float",
        }
    }
}

/// InfoHeader v2/v3/v4 (337 bytes). v1 files are converted into this form.
#[derive(Clone, Debug, Default)]
pub struct InfoHeader {
    pub bricksize: [i32; 3],
    pub datatype: u8,
    pub codingrange: [f32; 2],
    pub dataid: [u8; 16],
    pub verid: [u8; 16],
    pub previd: [u8; 16],
    pub srctype: u8,
    pub orig: [f32; 3],
    pub inc: [f32; 3],
    pub size: [i32; 3],
    pub curorig: [i32; 3],
    pub cursize: [i32; 3],
    pub scnt: i64,
    pub ssum: f64,
    pub sssq: f64,
    pub smin: f32,
    pub smax: f32,
    pub srvorig: [f32; 3],
    pub srvsize: [f32; 3],
    pub gdef: u8,
    pub gazim: [f64; 2],
    pub gbinsz: [f64; 2],
    pub gpiline: [f32; 4],
    pub gpxline: [f32; 4],
    pub gpx: [f64; 4],
    pub gpy: [f64; 4],
    pub hdim: u8,
    pub hunitfactor: f64,
    pub vdim: u8,
    pub vunitfactor: f64,
}

#[derive(Clone, Debug)]
pub struct Histogram {
    pub cnt: i64,
    /// Centre of bin 0 / bin 255, float domain.
    pub min: f32,
    pub max: f32,
    pub bins: [i64; HIST_BINS],
}

impl Default for Histogram {
    fn default() -> Self {
        Histogram {
            cnt: 0,
            min: 0.0,
            max: 0.0,
            bins: [0; HIST_BINS],
        }
    }
}

/// Everything in the header block, plus derived layout values.
#[derive(Clone, Debug)]
pub struct Meta {
    pub version: u32,
    pub ih: InfoHeader,
    /// srcname, srcdesc, hprjsys, hunitname, vunitname
    pub strings: [String; 5],
    pub hist: Histogram,
    pub alut: Vec<u64>,
    /// Brick lookup table, v2+ encoding (v1 entries are converted on read).
    pub blut: Vec<u64>,
    pub datatype: DataType,
    pub bs: [usize; 3],
    pub size: [usize; 3],
    pub lodsizes: Vec<[usize; 3]>,
    pub brickoffsets: Vec<usize>,
    pub alphaoffsets: Vec<usize>,
}

/// Bricks per dimension for each LOD, plus LUT offsets (SPEC 3.1).
pub fn layout(size: [usize; 3], bs: [usize; 3]) -> (Vec<[usize; 3]>, Vec<usize>, Vec<usize>) {
    let mut lodsizes = vec![[0, 1, 2].map(|d| size[d].div_ceil(bs[d]))];
    while lodsizes.last().unwrap().iter().any(|&n| n > 1) {
        let p = *lodsizes.last().unwrap();
        lodsizes.push(p.map(|n| n.div_ceil(2)));
    }
    let n = lodsizes.len();
    let (mut bo, mut ao) = (vec![0; n], vec![0; n]);
    let (mut b, mut a) = (0, 0);
    for l in (0..n).rev() {
        bo[l] = b;
        ao[l] = a;
        let s = lodsizes[l];
        b += s[0] * s[1] * s[2];
        a += s[0] * s[1];
    }
    (lodsizes, bo, ao)
}

impl Meta {
    pub fn nlods(&self) -> usize {
        self.lodsizes.len()
    }
    /// Survey size in samples at a LOD.
    pub fn size_at(&self, lod: usize) -> [usize; 3] {
        self.size.map(|n| (n + (1 << lod) - 1) >> lod)
    }
    pub fn brick_index(&self, lod: usize, b: [usize; 3]) -> usize {
        let s = self.lodsizes[lod];
        self.brickoffsets[lod] + b[0] + s[0] * (b[1] + s[1] * b[2])
    }
    pub fn brick_bytes(&self) -> usize {
        self.bs.iter().product::<usize>() * self.datatype.itemsize()
    }
    /// Slope/intercept from storage to float (SPEC 4.3). Float files: (1, 0).
    pub fn scale(&self) -> (f64, f64) {
        if !self.datatype.is_int() {
            return (1.0, 0.0);
        }
        let (imin, imax) = self.datatype.limits();
        let [lo, hi] = self.ih.codingrange.map(|v| v as f64);
        let (lo, hi) = if lo.is_finite() && hi.is_finite() && hi > lo {
            (lo, hi)
        } else {
            (imin, imax)
        };
        let a = (hi - lo) / (imax - imin);
        (a, lo - a * imin)
    }
    /// Default storage value for missing bricks (SPEC 4.4).
    pub fn default_storage(&self) -> f32 {
        if !self.datatype.is_int() {
            return 0.0;
        }
        let (a, b) = self.scale();
        let (imin, imax) = self.datatype.limits();
        ((0.0 - b) / a).round_ties_even().clamp(imin, imax) as f32
    }

    pub fn header_bytes(&self) -> usize {
        8 + 1 + 337 + self.slbuf().len() + 2064 + 8 * (self.alut.len() + self.blut.len())
    }

    fn slbuf(&self) -> Vec<u8> {
        let mut v = Vec::new();
        for s in &self.strings {
            v.extend_from_slice(s.as_bytes());
            v.push(0);
        }
        v
    }

    /// World corners from the control points (SPEC 2.4). None = no world coordinates.
    pub fn corners(&self) -> Option<[[f64; 2]; 4]> {
        let ih = &self.ih;
        let close = |a: f64, b: f64| (a - b).abs() <= 1e-9 * a.abs().max(b.abs());
        let no_world = close(ih.gpx[0], ih.gpx[1]) && close(ih.gpy[0], ih.gpy[1]);
        let pil = ih.gpiline.map(|v| v as f64);
        let pxl = ih.gpxline.map(|v| v as f64);
        let no_annot = close(pil[0], pil[1]) && close(pxl[0], pxl[1]);
        let raw = || [0, 1, 2, 3].map(|n| [ih.gpx[n], ih.gpy[n]]);
        if no_annot && !no_world {
            return Some(raw());
        }
        let (a1, a2) = (
            [pil[1] - pil[0], pxl[1] - pxl[0]],
            [pil[2] - pil[0], pxl[2] - pxl[0]],
        );
        let (w1, w2) = (
            [ih.gpx[1] - ih.gpx[0], ih.gpy[1] - ih.gpy[0]],
            [ih.gpx[2] - ih.gpx[0], ih.gpy[2] - ih.gpy[0]],
        );
        let det = a1[0] * a2[1] - a2[0] * a1[1];
        if det.abs() < 1e-6 {
            return if no_world { None } else { Some(raw()) };
        }
        let o = ih.orig.map(|v| v as f64);
        let inc = ih.inc.map(|v| v as f64);
        let last = [
            o[0] + inc[0] * (self.size[0] as f64 - 1.0),
            o[1] + inc[1] * (self.size[1] as f64 - 1.0),
        ];
        let annot = [
            [o[0], o[1]],
            [last[0], o[1]],
            [o[0], last[1]],
            [last[0], last[1]],
        ];
        Some(annot.map(|q| {
            let d = [q[0] - pil[0], q[1] - pxl[0]];
            let s = (d[0] * a2[1] - a2[0] * d[1]) / det;
            let t = (a1[0] * d[1] - d[0] * a1[1]) / det;
            [
                ih.gpx[0] + s * w1[0] + t * w2[0],
                ih.gpy[0] + s * w1[1] + t * w2[1],
            ]
        }))
    }

    /// Parse the header block. `rd(offset, len)` reads bytes from the file.
    pub fn parse(rd: &dyn Fn(u64, usize) -> Result<Vec<u8>>) -> Result<Meta> {
        let fh = rd(0, 8)?;
        if &fh[0..4] != b"VBS\0" {
            return Err(Error::Format("not a ZGY file (bad magic)".into()));
        }
        let version = u32::from_le_bytes(fh[4..8].try_into().unwrap());
        match version {
            1 => Self::parse_v1(rd),
            2..=4 => Self::parse_v2(rd, version),
            v => Err(Error::Format(format!("unsupported ZGY version {v}"))),
        }
    }

    fn parse_v2(rd: &dyn Fn(u64, usize) -> Result<Vec<u8>>, version: u32) -> Result<Meta> {
        let b = rd(9, 337)?;
        let mut r = Rd(&b, 0);
        let mut ih = InfoHeader {
            bricksize: r.i32s(),
            datatype: r.u8(),
            codingrange: r.f32s(),
            dataid: r.bytes16(),
            verid: r.bytes16(),
            previd: r.bytes16(),
            srctype: r.u8(),
            orig: r.f32s(),
            inc: r.f32s(),
            size: r.i32s(),
            curorig: r.i32s(),
            cursize: r.i32s(),
            scnt: r.i64(),
            ssum: r.f64(),
            sssq: r.f64(),
            smin: r.f32(),
            smax: r.f32(),
            srvorig: r.f32s(),
            srvsize: r.f32s(),
            gdef: r.u8(),
            gazim: r.f64s(),
            gbinsz: r.f64s(),
            gpiline: r.f32s(),
            gpxline: r.f32s(),
            gpx: r.f64s(),
            gpy: r.f64s(),
            hdim: r.u8(),
            hunitfactor: r.f64(),
            vdim: r.u8(),
            vunitfactor: r.f64(),
        };
        let slbufsize = r.u32() as usize;
        if ih.hunitfactor <= 0.0 {
            ih.hunitfactor = 1.0;
        }
        if ih.vunitfactor <= 0.0 {
            ih.vunitfactor = 1.0;
        }
        let mut strings: [String; 5] = Default::default();
        if slbufsize > 0 {
            let sl = rd(346, slbufsize)?;
            for (s, part) in strings.iter_mut().zip(sl.split(|&c| c == 0)) {
                *s = String::from_utf8_lossy(part).into_owned();
            }
        }
        let hoff = 346 + slbufsize as u64;
        let h = rd(hoff, 2064)?;
        let mut r = Rd(&h, 0);
        let mut hist = Histogram {
            cnt: r.i64(),
            min: r.f32(),
            max: r.f32(),
            ..Default::default()
        };
        for b in hist.bins.iter_mut() {
            *b = r.i64();
        }
        let mut m = Self::derive(version, ih, strings, hist)?;
        let aoff = hoff + 2064;
        m.alut = le_u64s(&rd(aoff, 8 * m.alut.len())?);
        m.blut = le_u64s(&rd(aoff + 8 * m.alut.len() as u64, 8 * m.blut.len())?);
        Ok(m)
    }

    fn parse_v1(rd: &dyn Fn(u64, usize) -> Result<Vec<u8>>) -> Result<Meta> {
        let oh = rd(8, 32)?;
        let w = |n: usize| u32::from_le_bytes(oh[4 * n..4 * n + 4].try_into().unwrap()) as u64;
        let off = |n: usize| (w(2 * n) << 32) | w(2 * n + 1);
        let (infoff, alphalupoff, bricklupoff, histoff) = (off(0), off(1), off(2), off(3));
        let b = rd(infoff, 146)?;
        let mut r = Rd(&b, 0);
        let size: [i32; 3] = r.i32s();
        let orig: [i32; 3] = r.i32s();
        let inc: [i32; 3] = r.i32s();
        let _incfactor: [f32; 3] = r.f32s();
        let gpiline: [i32; 4] = r.i32s();
        let gpxline: [i32; 4] = r.i32s();
        let gpx: [f64; 4] = r.f64s();
        let gpy: [f64; 4] = r.f64s();
        let datatype = r.u8();
        let coordtype = r.u8();
        let h = rd(histoff, 1032)?;
        let mut r = Rd(&h, 0);
        let (hmax, hmin) = (r.f32(), r.f32());
        let mut hist = Histogram {
            min: hmin,
            max: hmax,
            ..Default::default()
        };
        for b in hist.bins.iter_mut() {
            *b = r.u32() as i64;
        }
        hist.cnt = hist.bins.iter().sum();
        let (hdim, hunitfactor, hunit) = match coordtype {
            1 => (1, 1.0, "m"),
            2 => (1, 0.3048, "ft"),
            3 => (2, 1.0, "arcsec"),
            4 => (2, 3600.0, "deg"),
            _ => (0, 1.0, ""),
        };
        let ih = InfoHeader {
            bricksize: [64; 3],
            datatype,
            codingrange: [hmin, hmax],
            srctype: datatype,
            orig: [orig[0] as f32, orig[1] as f32, orig[2] as f32],
            inc: [inc[0] as f32, inc[1] as f32, inc[2] as f32],
            size,
            smin: hmin,
            smax: hmax,
            gdef: 2,
            gpiline: gpiline.map(|v| v as f32),
            gpxline: gpxline.map(|v| v as f32),
            gpx,
            gpy,
            hdim,
            hunitfactor,
            vunitfactor: 1.0,
            ..Default::default()
        };
        let strings = [
            String::new(),
            String::new(),
            String::new(),
            hunit.to_string(),
            String::new(),
        ];
        let mut m = Self::derive(1, ih, strings, hist)?;
        let swap = |v: Vec<u64>| v.into_iter().map(|x| x.rotate_left(32)).collect::<Vec<_>>();
        m.alut = swap(le_u64s(&rd(alphalupoff, 8 * m.alut.len())?));
        m.blut = swap(le_u64s(&rd(bricklupoff, 8 * m.blut.len())?));
        Ok(m)
    }

    /// Fill derived values and size the LUTs (zeroed).
    pub fn derive(
        version: u32,
        ih: InfoHeader,
        strings: [String; 5],
        hist: Histogram,
    ) -> Result<Meta> {
        let datatype = DataType::from_code(ih.datatype)?;
        if ih.size.iter().any(|&n| n < 1)
            || ih.bricksize.iter().any(|&n| n < 4 || (n & (n - 1)) != 0)
        {
            return Err(Error::Format(format!(
                "bad size {:?} or bricksize {:?}",
                ih.size, ih.bricksize
            )));
        }
        let size = ih.size.map(|n| n as usize);
        let bs = ih.bricksize.map(|n| n as usize);
        // LUT bytes (at most 2 entries per LOD-0 brick, 8 bytes each) and brick bytes must fit in usize.
        let bricks = (0..3).try_fold(16usize, |a, d| a.checked_mul(size[d].div_ceil(bs[d])));
        let bb = bs
            .iter()
            .try_fold(datatype.itemsize(), |a, &n| a.checked_mul(n));
        if bricks.is_none() || bb.is_none() {
            return Err(Error::Format(format!(
                "size {:?} with bricksize {:?} is too large",
                ih.size, ih.bricksize
            )));
        }
        let (lodsizes, brickoffsets, alphaoffsets) = layout(size, bs);
        let nb = brickoffsets[0] + lodsizes[0].iter().product::<usize>();
        let na = alphaoffsets[0] + lodsizes[0][0] * lodsizes[0][1];
        Ok(Meta {
            version,
            ih,
            strings,
            hist,
            alut: vec![0; na],
            blut: vec![0; nb],
            datatype,
            bs,
            size,
            lodsizes,
            brickoffsets,
            alphaoffsets,
        })
    }

    /// Serialize the v2+ header block (without padding).
    pub fn to_bytes(&self) -> Vec<u8> {
        let ih = &self.ih;
        let mut w = Vec::with_capacity(self.header_bytes());
        w.extend_from_slice(b"VBS\0");
        w.extend_from_slice(&self.version.to_le_bytes());
        w.push(0);
        let sl = self.slbuf();
        macro_rules! put { ($($x:expr),*) => { $( for v in $x { w.extend_from_slice(&v.to_le_bytes()); } )* } }
        put!(ih.bricksize);
        w.push(ih.datatype);
        put!(ih.codingrange);
        w.extend_from_slice(&ih.dataid);
        w.extend_from_slice(&ih.verid);
        w.extend_from_slice(&ih.previd);
        w.push(ih.srctype);
        put!(
            ih.orig,
            ih.inc,
            ih.size,
            ih.curorig,
            ih.cursize,
            [ih.scnt],
            [ih.ssum, ih.sssq],
            [ih.smin, ih.smax]
        );
        put!(ih.srvorig, ih.srvsize);
        w.push(ih.gdef);
        put!(ih.gazim, ih.gbinsz, ih.gpiline, ih.gpxline, ih.gpx, ih.gpy);
        w.push(ih.hdim);
        put!([ih.hunitfactor]);
        w.push(ih.vdim);
        put!([ih.vunitfactor], [sl.len() as u32]);
        debug_assert_eq!(w.len(), 346);
        w.extend_from_slice(&sl);
        put!(
            [self.hist.cnt],
            [self.hist.min, self.hist.max],
            self.hist.bins,
            &self.alut,
            &self.blut
        );
        w
    }
}

fn le_u64s(b: &[u8]) -> Vec<u64> {
    b.as_chunks::<8>()
        .0
        .iter()
        .map(|c| u64::from_le_bytes(*c))
        .collect()
}

/// Little-endian cursor over a byte slice.
struct Rd<'a>(&'a [u8], usize);

impl Rd<'_> {
    fn take<const N: usize>(&mut self) -> [u8; N] {
        let v = self.0[self.1..self.1 + N].try_into().unwrap();
        self.1 += N;
        v
    }
    fn u8(&mut self) -> u8 {
        self.take::<1>()[0]
    }
    fn u32(&mut self) -> u32 {
        u32::from_le_bytes(self.take())
    }
    fn i32(&mut self) -> i32 {
        i32::from_le_bytes(self.take())
    }
    fn i64(&mut self) -> i64 {
        i64::from_le_bytes(self.take())
    }
    fn f32(&mut self) -> f32 {
        f32::from_le_bytes(self.take())
    }
    fn f64(&mut self) -> f64 {
        f64::from_le_bytes(self.take())
    }
    fn bytes16(&mut self) -> [u8; 16] {
        self.take()
    }
    fn i32s<const N: usize>(&mut self) -> [i32; N] {
        std::array::from_fn(|_| self.i32())
    }
    fn f32s<const N: usize>(&mut self) -> [f32; N] {
        std::array::from_fn(|_| self.f32())
    }
    fn f64s<const N: usize>(&mut self) -> [f64; N] {
        std::array::from_fn(|_| self.f64())
    }
}

/// Decoded brick LUT entry (SPEC 3.2).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Entry {
    Missing,
    /// Constant raw storage bits (low bytes of the entry).
    Constant(u64),
    Normal(u64),
    Compressed(u64),
}

pub fn decode_entry(v: u64) -> Result<Entry> {
    Ok(match (v, v >> 56) {
        (0, _) => Entry::Missing,
        (1, _) => Entry::Constant(0),
        (_, 0x80) => Entry::Constant(v & 0x00FF_FFFF_FFFF_FFFF),
        (_, 0xC0) => Entry::Compressed(v & 0x00FF_FFFF_FFFF_FFFF),
        _ if v >> 63 != 0 => return Err(Error::Format(format!("unknown brick type {v:#x}"))),
        _ => Entry::Normal(v),
    })
}

impl DataType {
    /// Constant entry bits -> storage value as f32.
    pub fn const_value(self, bits: u64) -> f32 {
        match self {
            DataType::Int8 => bits as u8 as i8 as f32,
            DataType::Int16 => bits as u16 as i16 as f32,
            DataType::Float32 => f32::from_bits(bits as u32),
        }
    }
    /// Storage value (as f32) -> constant LUT entry.
    pub fn const_entry(self, v: f32) -> u64 {
        let bits = match self {
            DataType::Int8 => v as i8 as u8 as u64,
            DataType::Int16 => v as i16 as u16 as u64,
            DataType::Float32 => v.to_bits() as u64,
        };
        (1 << 63) | bits
    }
}
