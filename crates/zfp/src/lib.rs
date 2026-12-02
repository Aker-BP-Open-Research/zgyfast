//! Pure-Rust ZFP codec for float32 (and int32 decode) arrays in 1D to 3D,
//! bit-compatible with streams made by `zfpy.compress_numpy` (ZFP 1.0,
//! codec version 5, full header, 64-bit stream words).
//!
//! Shapes are given in numpy C order: `shape = [s0, s1, s2]`, the last axis
//! varies fastest. ZFP maps this to `nx = s2, ny = s1, nz = s0`.

mod bitstream;
mod codec;

use bitstream::{BitReader, BitWriter};
use codec::{Params, ZFP_MAX_BITS, ZFP_MAX_PREC, ZFP_MIN_BITS, ZFP_MIN_EXP};
use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// Magic is not "zfp" + codec version 5.
    BadMagic,
    /// Header holds an invalid mode or metadata.
    BadHeader,
    /// Scalar type that this crate does not decode (int64, double).
    UnsupportedType(u32),
    /// 4D fields.
    UnsupportedDims(u32),
    /// Stream ends before all blocks are decoded.
    Truncated,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::BadMagic => write!(f, "not a ZFP stream with codec version 5"),
            Error::BadHeader => write!(f, "invalid ZFP header"),
            Error::UnsupportedType(t) => write!(f, "unsupported ZFP scalar type {t}"),
            Error::UnsupportedDims(d) => write!(f, "unsupported ZFP dimensionality {d}"),
            Error::Truncated => write!(f, "truncated ZFP stream"),
        }
    }
}

impl std::error::Error for Error {}

const CODEC_VERSION: u64 = 5;
const META_BITS: u32 = 52;
const MODE_SHORT_BITS: u32 = 12;
const MODE_SHORT_MAX: u64 = (1 << MODE_SHORT_BITS) - 2;
const TYPE_INT32: u32 = 1;
const TYPE_FLOAT: u32 = 3;

// ---------------------------------------------------------------------------
// mode <-> params (zfp_stream_mode / zfp_stream_set_mode)

#[derive(PartialEq)]
enum Mode {
    Expert,
    FixedRate,
    FixedPrecision,
    FixedAccuracy,
    Reversible,
}

fn compression_mode(p: &Params) -> Mode {
    if p.minbits == ZFP_MIN_BITS
        && p.maxbits == ZFP_MAX_BITS
        && p.maxprec == ZFP_MAX_PREC
        && p.minexp == ZFP_MIN_EXP
    {
        Mode::Expert
    } else if p.minbits == p.maxbits
        && (1..=ZFP_MAX_BITS).contains(&p.maxbits)
        && p.maxprec >= ZFP_MAX_PREC
        && p.minexp == ZFP_MIN_EXP
    {
        Mode::FixedRate
    } else if p.minbits <= ZFP_MIN_BITS
        && p.maxbits >= ZFP_MAX_BITS
        && p.maxprec >= 1
        && p.minexp == ZFP_MIN_EXP
    {
        Mode::FixedPrecision
    } else if p.minbits <= ZFP_MIN_BITS
        && p.maxbits >= ZFP_MAX_BITS
        && p.maxprec >= ZFP_MAX_PREC
        && p.minexp >= ZFP_MIN_EXP
    {
        Mode::FixedAccuracy
    } else if p.minbits <= ZFP_MIN_BITS
        && p.maxbits >= ZFP_MAX_BITS
        && p.maxprec >= ZFP_MAX_PREC
        && p.minexp < ZFP_MIN_EXP
    {
        Mode::Reversible
    } else {
        Mode::Expert
    }
}

fn mode_word(p: &Params) -> u64 {
    match compression_mode(p) {
        Mode::FixedRate if p.maxbits <= 2048 => return (p.maxbits - 1) as u64,
        Mode::FixedPrecision if p.maxprec <= 128 => return (p.maxprec - 1 + 2048) as u64,
        Mode::FixedAccuracy if p.minexp <= 843 => {
            return (p.minexp - ZFP_MIN_EXP) as u64 + 2048 + 128 + 1
        }
        Mode::Reversible => return 2048 + 128,
        _ => {}
    }
    let minbits = p.minbits.clamp(1, 0x8000) as u64 - 1;
    let maxbits = p.maxbits.clamp(1, 0x8000) as u64 - 1;
    let maxprec = p.maxprec.clamp(1, 0x80) as u64 - 1;
    let minexp = (p.minexp + 16495).clamp(0, 0x7fff) as u64;
    (((minexp << 7 | maxprec) << 15 | maxbits) << 15 | minbits) << 12 | 0xfff
}

fn params_from_mode(mode: u64) -> Result<Params, Error> {
    let p = if mode <= MODE_SHORT_MAX {
        let m = mode as u32;
        if m < 2048 {
            Params {
                minbits: m + 1,
                maxbits: m + 1,
                maxprec: ZFP_MAX_PREC,
                minexp: ZFP_MIN_EXP,
            }
        } else if m < 2048 + 128 {
            Params {
                minbits: ZFP_MIN_BITS,
                maxbits: ZFP_MAX_BITS,
                maxprec: m + 1 - 2048,
                minexp: ZFP_MIN_EXP,
            }
        } else if m == 2048 + 128 {
            Params {
                minbits: ZFP_MIN_BITS,
                maxbits: ZFP_MAX_BITS,
                maxprec: ZFP_MAX_PREC,
                minexp: ZFP_MIN_EXP - 1,
            }
        } else {
            Params {
                minbits: ZFP_MIN_BITS,
                maxbits: ZFP_MAX_BITS,
                maxprec: ZFP_MAX_PREC,
                minexp: m as i32 + ZFP_MIN_EXP - (2048 + 128 + 1),
            }
        }
    } else {
        let m = mode >> 12;
        Params {
            minbits: (m & 0x7fff) as u32 + 1,
            maxbits: ((m >> 15) & 0x7fff) as u32 + 1,
            maxprec: ((m >> 30) & 0x7f) as u32 + 1,
            minexp: ((m >> 37) & 0x7fff) as i32 - 16495,
        }
    };
    if p.minbits > p.maxbits || !(1..=64).contains(&p.maxprec) {
        return Err(Error::BadHeader);
    }
    Ok(p)
}

// ---------------------------------------------------------------------------
// decompression

/// Decompress a ZFP stream with full header.
///
/// Returns the values in C order and the numpy-order shape. 1D and 2D
/// fields get leading ones: `[1, 1, nx]` and `[1, ny, nx]`. int32 fields are
/// converted to f32.
pub fn decompress(data: &[u8]) -> Result<(Vec<f32>, [usize; 3]), Error> {
    let mut r = BitReader::new(data);
    if r.len_bits() < 96 {
        return Err(Error::Truncated);
    }
    if r.read_bits(8) != b'z' as u64
        || r.read_bits(8) != b'f' as u64
        || r.read_bits(8) != b'p' as u64
        || r.read_bits(8) != CODEC_VERSION
    {
        return Err(Error::BadMagic);
    }
    let meta = r.read_bits(META_BITS);
    let ty = (meta & 3) as u32 + 1;
    let dims = ((meta >> 2) & 3) as u32 + 1;
    let m = meta >> 4;
    let (nx, ny, nz) = match dims {
        1 => ((m & 0xffff_ffff) as usize + 1, 1, 1),
        2 => (
            (m & 0xff_ffff) as usize + 1,
            ((m >> 24) & 0xff_ffff) as usize + 1,
            1,
        ),
        3 => (
            (m & 0xffff) as usize + 1,
            ((m >> 16) & 0xffff) as usize + 1,
            ((m >> 32) & 0xffff) as usize + 1,
        ),
        d => return Err(Error::UnsupportedDims(d)),
    };
    let mut mode = r.read_bits(MODE_SHORT_BITS);
    if mode > MODE_SHORT_MAX {
        mode += r.read_bits(64 - MODE_SHORT_BITS) << MODE_SHORT_BITS;
    }
    let p = params_from_mode(mode)?;
    // every block takes at least one bit; reject sizes the data cannot hold
    let blocks = nx.div_ceil(4)
        * if dims > 1 { ny.div_ceil(4) } else { 1 }
        * if dims > 2 { nz.div_ceil(4) } else { 1 };
    if blocks > r.len_bits().saturating_sub(r.tell()) {
        return Err(Error::Truncated);
    }
    let mut out = vec![0f32; nx * ny * nz];
    match (ty, dims) {
        (TYPE_FLOAT, 1) => {
            decode_field::<4, _>(&mut r, &p, &mut out, [nx, ny, nz], codec::decode_block_f32)
        }
        (TYPE_FLOAT, 2) => {
            decode_field::<16, _>(&mut r, &p, &mut out, [nx, ny, nz], codec::decode_block_f32)
        }
        (TYPE_FLOAT, _) => {
            decode_field::<64, _>(&mut r, &p, &mut out, [nx, ny, nz], codec::decode_block_f32)
        }
        (TYPE_INT32, 1) => {
            decode_field::<4, _>(&mut r, &p, &mut out, [nx, ny, nz], decode_block_i32_as_f32)
        }
        (TYPE_INT32, 2) => {
            decode_field::<16, _>(&mut r, &p, &mut out, [nx, ny, nz], decode_block_i32_as_f32)
        }
        (TYPE_INT32, _) => {
            decode_field::<64, _>(&mut r, &p, &mut out, [nx, ny, nz], decode_block_i32_as_f32)
        }
        (t, _) => return Err(Error::UnsupportedType(t)),
    }
    if r.tell() > r.len_bits() {
        return Err(Error::Truncated);
    }
    Ok((out, [nz, ny, nx]))
}

fn decode_block_i32_as_f32<const N: usize>(r: &mut BitReader, p: &Params, f: &mut [f32; N]) {
    let mut i = [0i32; N];
    codec::decode_block_i32(r, p, &mut i);
    for j in 0..N {
        f[j] = i[j] as f32;
    }
}

/// Block extent along each axis: 4 for 1D (x), 4x4 for 2D, 4x4x4 for 3D.
const fn block_dims<const N: usize>() -> [usize; 3] {
    match N {
        4 => [4, 1, 1],
        16 => [4, 4, 1],
        _ => [4, 4, 4],
    }
}

/// Block index in the 4x4x4 (or smaller) local block of element (x, y, z).
#[inline(always)]
fn local(x: usize, y: usize, z: usize) -> usize {
    x + 4 * y + 16 * z
}

fn decode_field<const N: usize, F>(
    r: &mut BitReader,
    p: &Params,
    out: &mut [f32],
    n: [usize; 3],
    decode: F,
) where
    F: Fn(&mut BitReader, &Params, &mut [f32; N]),
{
    let [nx, ny, nz] = n;
    let [bx, by, bz] = block_dims::<N>();
    let mut block = [0f32; N];
    for z in (0..nz).step_by(bz) {
        let cz = (nz - z).min(bz);
        for y in (0..ny).step_by(by) {
            let cy = (ny - y).min(by);
            for x in (0..nx).step_by(bx) {
                let cx = (nx - x).min(bx);
                decode(r, p, &mut block);
                for k in 0..cz {
                    for j in 0..cy {
                        let o = x + nx * (y + j + ny * (z + k));
                        let b = local(0, j, k);
                        out[o..o + cx].copy_from_slice(&block[b..b + cx]);
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// compression

/// pad_block: fill a partial row of width n (stride s) like ZFP.
#[inline(always)]
fn pad(q: &mut [f32], o: usize, n: usize, s: usize) {
    if n == 0 {
        q[o] = 0.0;
    }
    if n <= 1 {
        q[o + s] = q[o];
    }
    if n <= 2 {
        q[o + 2 * s] = q[o + s];
    }
    if n <= 3 {
        q[o + 3 * s] = q[o];
    }
}

fn encode_field<const N: usize>(w: &mut BitWriter, p: &Params, data: &[f32], n: [usize; 3]) {
    let [nx, ny, nz] = n;
    let [bx, by, bz] = block_dims::<N>();
    let mut block = [0f32; N];
    for z in (0..nz).step_by(bz) {
        let cz = (nz - z).min(bz);
        for y in (0..ny).step_by(by) {
            let cy = (ny - y).min(by);
            for x in (0..nx).step_by(bx) {
                let cx = (nx - x).min(bx);
                for k in 0..cz {
                    for j in 0..cy {
                        let o = x + nx * (y + j + ny * (z + k));
                        let b = local(0, j, k);
                        block[b..b + cx].copy_from_slice(&data[o..o + cx]);
                        if cx < 4 {
                            pad(&mut block, b, cx, 1);
                        }
                    }
                    if N >= 16 && cy < 4 {
                        for i in 0..4 {
                            pad(&mut block, local(i, 0, k), cy, 4);
                        }
                    }
                }
                if N == 64 && cz < 4 {
                    for j in 0..4 {
                        for i in 0..4 {
                            pad(&mut block, local(i, j, 0), cz, 16);
                        }
                    }
                }
                codec::encode_block_f32(w, p, &block);
            }
        }
    }
}

fn compress(data: &[f32], shape: [usize; 3], p: &Params) -> Vec<u8> {
    let [nz, ny, nx] = shape;
    assert_eq!(data.len(), nx * ny * nz, "data length does not match shape");
    assert!(
        nx >= 1 && ny >= 1 && nz >= 1 && nx <= 1 << 16 && ny <= 1 << 16 && nz <= 1 << 16,
        "each axis must be in 1..=65536"
    );
    let mut w = BitWriter::with_capacity_bytes(data.len() * 4 + 32);
    // header: magic, 52-bit metadata (3D float), mode
    for c in *b"zfp" {
        w.write_bits(c as u64, 8);
    }
    w.write_bits(CODEC_VERSION, 8);
    let meta = ((((((nz - 1) as u64) << 16 | (ny - 1) as u64) << 16 | (nx - 1) as u64) << 2) | 2)
        << 2
        | (TYPE_FLOAT - 1) as u64;
    w.write_bits(meta, META_BITS);
    let mode = mode_word(p);
    w.write_bits(
        mode,
        if mode > MODE_SHORT_MAX {
            64
        } else {
            MODE_SHORT_BITS
        },
    );
    encode_field::<64>(&mut w, p, data, [nx, ny, nz]);
    w.finish()
}

/// Same bytes as `zfpy.compress_numpy(arr, precision=precision)` for a 3D
/// float32 numpy array `arr` of shape `shape` (C order).
pub fn compress_precision(data: &[f32], shape: [usize; 3], precision: u32) -> Vec<u8> {
    let maxprec = if precision == 0 {
        ZFP_MAX_PREC
    } else {
        precision.min(ZFP_MAX_PREC)
    };
    compress(
        data,
        shape,
        &Params {
            minbits: ZFP_MIN_BITS,
            maxbits: ZFP_MAX_BITS,
            maxprec,
            minexp: ZFP_MIN_EXP,
        },
    )
}

/// Same bytes as `zfpy.compress_numpy(arr)` (reversible, lossless) for a 3D
/// float32 numpy array `arr` of shape `shape` (C order).
pub fn compress_reversible(data: &[f32], shape: [usize; 3]) -> Vec<u8> {
    compress(
        data,
        shape,
        &Params {
            minbits: ZFP_MIN_BITS,
            maxbits: ZFP_MAX_BITS,
            maxprec: ZFP_MAX_PREC,
            minexp: ZFP_MIN_EXP - 1,
        },
    )
}
