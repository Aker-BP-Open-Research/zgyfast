//! Block codec: port of ZFP 1.0 src/template/{encode,decode,rev*}*.c for
//! 32-bit integers and floats, 1D to 3D (block size N = 4, 16, 64).
//! Rounding mode is ZFP_ROUND_NEVER (the ZFP default).

use crate::bitstream::{BitReader, BitWriter};

const NBMASK: u32 = 0xaaaa_aaaa;
const TCMASK: u32 = 0x7fff_ffff;
pub const EBITS: u32 = 8;
pub const EBIAS: i32 = 127;
const PBITS: u32 = 5;
const INTPREC: u32 = 32;

/// Codec parameters (zfp_stream fields).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Params {
    pub minbits: u32,
    pub maxbits: u32,
    pub maxprec: u32,
    pub minexp: i32,
}

pub const ZFP_MIN_BITS: u32 = 1;
pub const ZFP_MAX_BITS: u32 = 16658;
pub const ZFP_MAX_PREC: u32 = 64;
pub const ZFP_MIN_EXP: i32 = -1074;

impl Params {
    pub fn reversible(&self) -> bool {
        self.minexp < ZFP_MIN_EXP
    }
}

const PERM1: [u8; 4] = [0, 1, 2, 3];

const fn i2(i: u8, j: u8) -> u8 {
    i + 4 * j
}
const PERM2: [u8; 16] = [
    i2(0, 0),
    i2(1, 0),
    i2(0, 1),
    i2(1, 1),
    i2(2, 0),
    i2(0, 2),
    i2(2, 1),
    i2(1, 2),
    i2(3, 0),
    i2(0, 3),
    i2(2, 2),
    i2(3, 1),
    i2(1, 3),
    i2(3, 2),
    i2(2, 3),
    i2(3, 3),
];

const fn i3(i: u8, j: u8, k: u8) -> u8 {
    i + 4 * (j + 4 * k)
}
const PERM3: [u8; 64] = [
    i3(0, 0, 0),
    i3(1, 0, 0),
    i3(0, 1, 0),
    i3(0, 0, 1),
    i3(0, 1, 1),
    i3(1, 0, 1),
    i3(1, 1, 0),
    i3(2, 0, 0),
    i3(0, 2, 0),
    i3(0, 0, 2),
    i3(1, 1, 1),
    i3(2, 1, 0),
    i3(2, 0, 1),
    i3(0, 2, 1),
    i3(1, 2, 0),
    i3(1, 0, 2),
    i3(0, 1, 2),
    i3(3, 0, 0),
    i3(0, 3, 0),
    i3(0, 0, 3),
    i3(2, 1, 1),
    i3(1, 2, 1),
    i3(1, 1, 2),
    i3(0, 2, 2),
    i3(2, 0, 2),
    i3(2, 2, 0),
    i3(3, 1, 0),
    i3(3, 0, 1),
    i3(0, 3, 1),
    i3(1, 3, 0),
    i3(1, 0, 3),
    i3(0, 1, 3),
    i3(1, 2, 2),
    i3(2, 1, 2),
    i3(2, 2, 1),
    i3(3, 1, 1),
    i3(1, 3, 1),
    i3(1, 1, 3),
    i3(3, 2, 0),
    i3(3, 0, 2),
    i3(0, 3, 2),
    i3(2, 3, 0),
    i3(2, 0, 3),
    i3(0, 2, 3),
    i3(2, 2, 2),
    i3(3, 2, 1),
    i3(3, 1, 2),
    i3(1, 3, 2),
    i3(2, 3, 1),
    i3(2, 1, 3),
    i3(1, 2, 3),
    i3(0, 3, 3),
    i3(3, 0, 3),
    i3(3, 3, 0),
    i3(3, 2, 2),
    i3(2, 3, 2),
    i3(2, 2, 3),
    i3(1, 3, 3),
    i3(3, 1, 3),
    i3(3, 3, 1),
    i3(2, 3, 3),
    i3(3, 2, 3),
    i3(3, 3, 2),
    i3(3, 3, 3),
];

#[inline(always)]
fn perm<const N: usize>() -> &'static [u8; N] {
    let p: &'static [u8] = match N {
        4 => &PERM1,
        16 => &PERM2,
        _ => &PERM3,
    };
    p.try_into().unwrap()
}

#[inline(always)]
const fn dims<const N: usize>() -> i32 {
    match N {
        4 => 1,
        16 => 2,
        _ => 3,
    }
}

// ---------------------------------------------------------------------------
// decorrelating transforms

#[inline(always)]
fn fwd_lift(p: &mut [i32], o: usize, s: usize) {
    let (mut x, mut y, mut z, mut w) = (p[o], p[o + s], p[o + 2 * s], p[o + 3 * s]);
    x = x.wrapping_add(w);
    x >>= 1;
    w = w.wrapping_sub(x);
    z = z.wrapping_add(y);
    z >>= 1;
    y = y.wrapping_sub(z);
    x = x.wrapping_add(z);
    x >>= 1;
    z = z.wrapping_sub(x);
    w = w.wrapping_add(y);
    w >>= 1;
    y = y.wrapping_sub(w);
    w = w.wrapping_add(y >> 1);
    y = y.wrapping_sub(w >> 1);
    p[o] = x;
    p[o + s] = y;
    p[o + 2 * s] = z;
    p[o + 3 * s] = w;
}

#[inline(always)]
fn inv_lift(p: &mut [i32], o: usize, s: usize) {
    let (mut x, mut y, mut z, mut w) = (p[o], p[o + s], p[o + 2 * s], p[o + 3 * s]);
    y = y.wrapping_add(w >> 1);
    w = w.wrapping_sub(y >> 1);
    y = y.wrapping_add(w);
    w = w.wrapping_shl(1);
    w = w.wrapping_sub(y);
    z = z.wrapping_add(x);
    x = x.wrapping_shl(1);
    x = x.wrapping_sub(z);
    y = y.wrapping_add(z);
    z = z.wrapping_shl(1);
    z = z.wrapping_sub(y);
    w = w.wrapping_add(x);
    x = x.wrapping_shl(1);
    x = x.wrapping_sub(w);
    p[o] = x;
    p[o + s] = y;
    p[o + 2 * s] = z;
    p[o + 3 * s] = w;
}

#[inline(always)]
fn rev_fwd_lift(p: &mut [i32], o: usize, s: usize) {
    let (x, mut y, mut z, mut w) = (p[o], p[o + s], p[o + 2 * s], p[o + 3 * s]);
    w = w.wrapping_sub(z);
    z = z.wrapping_sub(y);
    y = y.wrapping_sub(x);
    w = w.wrapping_sub(z);
    z = z.wrapping_sub(y);
    w = w.wrapping_sub(z);
    p[o] = x;
    p[o + s] = y;
    p[o + 2 * s] = z;
    p[o + 3 * s] = w;
}

#[inline(always)]
fn rev_inv_lift(p: &mut [i32], o: usize, s: usize) {
    let (x, mut y, mut z, mut w) = (p[o], p[o + s], p[o + 2 * s], p[o + 3 * s]);
    w = w.wrapping_add(z);
    z = z.wrapping_add(y);
    w = w.wrapping_add(z);
    y = y.wrapping_add(x);
    z = z.wrapping_add(y);
    w = w.wrapping_add(z);
    p[o] = x;
    p[o + s] = y;
    p[o + 2 * s] = z;
    p[o + 3 * s] = w;
}

type Lift = fn(&mut [i32], usize, usize);

/// Forward transform: along x, then y, then z.
#[inline(always)]
fn fwd_xform<const N: usize>(p: &mut [i32; N], lift: Lift) {
    match N {
        4 => lift(p, 0, 1),
        16 => {
            for y in 0..4 {
                lift(p, 4 * y, 1);
            }
            for x in 0..4 {
                lift(p, x, 4);
            }
        }
        _ => {
            for z in 0..4 {
                for y in 0..4 {
                    lift(p, 4 * y + 16 * z, 1);
                }
            }
            for x in 0..4 {
                for z in 0..4 {
                    lift(p, 16 * z + x, 4);
                }
            }
            for y in 0..4 {
                for x in 0..4 {
                    lift(p, x + 4 * y, 16);
                }
            }
        }
    }
}

/// Inverse transform: along z, then y, then x.
#[inline(always)]
fn inv_xform<const N: usize>(p: &mut [i32; N], lift: Lift) {
    match N {
        4 => lift(p, 0, 1),
        16 => {
            for x in 0..4 {
                lift(p, x, 4);
            }
            for y in 0..4 {
                lift(p, 4 * y, 1);
            }
        }
        _ => {
            for y in 0..4 {
                for x in 0..4 {
                    lift(p, x + 4 * y, 16);
                }
            }
            for x in 0..4 {
                for z in 0..4 {
                    lift(p, 16 * z + x, 4);
                }
            }
            for z in 0..4 {
                for y in 0..4 {
                    lift(p, 4 * y + 16 * z, 1);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// embedded bit plane coding of unsigned coefficients

#[inline(always)]
fn with_maxbits(maxbits: u32, maxprec: u32, size: u32) -> bool {
    (maxprec + 1) * size - 1 > maxbits
}

#[inline(always)]
fn shr(x: u64, n: u32) -> u64 {
    x.checked_shr(n).unwrap_or(0)
}

/// Transpose two 32x32 bit matrices at once, one in each 32-bit half of
/// `a`: bit c of half h of a[r] <-> bit r of half h of a[c].
#[inline(always)]
fn transpose2x32(a: &mut [u64; 32]) {
    #[inline(always)]
    fn stage<const J: usize>(a: &mut [u64; 32], m: u64) {
        for b in (0..32).step_by(2 * J) {
            for k in b..b + J {
                let t = ((a[k] >> J) ^ a[k + J]) & m;
                a[k + J] ^= t;
                a[k] ^= t << J;
            }
        }
    }
    stage::<16>(a, 0x0000_ffff_0000_ffff);
    stage::<8>(a, 0x00ff_00ff_00ff_00ff);
    stage::<4>(a, 0x0f0f_0f0f_0f0f_0f0f);
    stage::<2>(a, 0x3333_3333_3333_3333);
    stage::<1>(a, 0x5555_5555_5555_5555);
}

/// All bit planes: planes[k] bit i = bit k of data[i].
#[inline(always)]
fn planes<const N: usize>(data: &[u32; N]) -> [u64; 32] {
    let mut a = [0u64; 32];
    for i in 0..N.min(32) {
        a[i] = data[i] as u64;
    }
    for i in 32..N {
        a[i - 32] |= (data[i] as u64) << 32;
    }
    transpose2x32(&mut a);
    a
}

/// Inverse of `planes`.
#[inline(always)]
fn unplanes<const N: usize>(mut p: [u64; 32], data: &mut [u32; N]) {
    transpose2x32(&mut p);
    for i in 0..N.min(32) {
        data[i] = p[i] as u32;
    }
    for i in 32..N {
        data[i] = (p[i - 32] >> 32) as u32;
    }
}

fn encode_ints<const N: usize>(
    w: &mut BitWriter,
    maxbits: u32,
    maxprec: u32,
    data: &[u32; N],
) -> u32 {
    let size = N as u32;
    let kmin = INTPREC.saturating_sub(maxprec);
    let planes = planes(data);
    if with_maxbits(maxbits, maxprec, size) {
        // rate constrained: encode partial bit planes
        let mut bits = maxbits;
        let mut n = 0u32;
        let mut k = INTPREC;
        while bits != 0 && k > kmin {
            k -= 1;
            let mut x = planes[k as usize];
            let m = n.min(bits);
            bits -= m;
            w.write_bits(x, m);
            x = shr(x, m);
            while bits != 0 && n < size {
                bits -= 1;
                if w.write_bit(x != 0) {
                    while bits != 0 && n < size - 1 {
                        bits -= 1;
                        if w.write_bit(x & 1 != 0) {
                            break;
                        }
                        x >>= 1;
                        n += 1;
                    }
                } else {
                    break;
                }
                x >>= 1;
                n += 1;
            }
        }
        maxbits - bits
    } else {
        // variable rate: encode whole bit planes
        let mut bits = 0u32;
        let mut n = 0u32;
        for k in (kmin..INTPREC).rev() {
            let mut x = planes[k as usize];
            w.write_bits(x, n);
            bits += n;
            x = shr(x, n);
            while n < size {
                bits += 1;
                if !w.write_bit(x != 0) {
                    break;
                }
                let lim = size - 1 - n;
                let tz = x.trailing_zeros();
                if tz < lim {
                    w.write_bits(1u64 << tz, tz + 1);
                    bits += tz + 1;
                    x >>= tz;
                    n += tz;
                } else {
                    w.write_bits(0, lim);
                    bits += lim;
                    x = shr(x, lim);
                    n += lim;
                }
                x >>= 1;
                n += 1;
            }
        }
        bits
    }
}

fn decode_ints<const N: usize>(
    r: &mut BitReader,
    maxbits: u32,
    maxprec: u32,
    data: &mut [u32; N],
) -> u32 {
    let size = N as u32;
    let kmin = INTPREC.saturating_sub(maxprec);
    let mut planes = [0u64; 32];
    let bits = if with_maxbits(maxbits, maxprec, size) {
        let mut bits = maxbits;
        let mut n = 0u32;
        let mut k = INTPREC;
        while bits != 0 && k > kmin {
            k -= 1;
            let m = n.min(bits);
            bits -= m;
            let mut x = r.read_bits(m);
            while bits != 0 && n < size {
                bits -= 1;
                if r.read_bit() {
                    while bits != 0 && n < size - 1 {
                        bits -= 1;
                        if r.read_bit() {
                            break;
                        }
                        n += 1;
                    }
                    x += 1u64 << n;
                    n += 1;
                } else {
                    break;
                }
            }
            planes[k as usize] = x;
        }
        maxbits - bits
    } else {
        let start = r.tell();
        let mut n = 0u32;
        for k in (kmin..INTPREC).rev() {
            let mut x = r.read_bits(n);
            while n < size && r.read_bit() {
                n += r.skip_zeros(size - 1 - n);
                x += 1u64 << n;
                n += 1;
            }
            planes[k as usize] = x;
        }
        (r.tell() - start) as u32
    };
    unplanes(planes, data);
    bits
}

// ---------------------------------------------------------------------------
// integer blocks

#[inline(always)]
fn fwd_order<const N: usize>(iblock: &[i32; N]) -> [u32; N] {
    let p = perm::<N>();
    let mut u = [0u32; N];
    for i in 0..N {
        u[i] = (iblock[p[i] as usize] as u32).wrapping_add(NBMASK) ^ NBMASK;
    }
    u
}

#[inline(always)]
fn inv_order<const N: usize>(u: &[u32; N], iblock: &mut [i32; N]) {
    let p = perm::<N>();
    for i in 0..N {
        iblock[p[i] as usize] = ((u[i] ^ NBMASK).wrapping_sub(NBMASK)) as i32;
    }
}

fn encode_int_block<const N: usize>(
    w: &mut BitWriter,
    minbits: u32,
    maxbits: u32,
    maxprec: u32,
    iblock: &mut [i32; N],
) -> u32 {
    fwd_xform(iblock, fwd_lift);
    let u = fwd_order(iblock);
    let mut bits = encode_ints(w, maxbits, maxprec, &u);
    if bits < minbits {
        w.pad(minbits - bits);
        bits = minbits;
    }
    bits
}

fn decode_int_block<const N: usize>(
    r: &mut BitReader,
    minbits: u32,
    maxbits: u32,
    maxprec: u32,
    iblock: &mut [i32; N],
) -> u32 {
    let mut u = [0u32; N];
    let mut bits = decode_ints(r, maxbits, maxprec, &mut u);
    if bits < minbits {
        r.skip(minbits - bits);
        bits = minbits;
    }
    inv_order(&u, iblock);
    inv_xform(iblock, inv_lift);
    bits
}

fn rev_precision<const N: usize>(u: &[u32; N]) -> u32 {
    let m = u.iter().fold(0, |a, &b| a | b);
    if m == 0 {
        0
    } else {
        INTPREC - m.trailing_zeros()
    }
}

fn rev_encode_int_block<const N: usize>(
    w: &mut BitWriter,
    minbits: u32,
    maxbits: u32,
    maxprec: u32,
    iblock: &mut [i32; N],
) -> u32 {
    fwd_xform(iblock, rev_fwd_lift);
    let u = fwd_order(iblock);
    let prec = rev_precision(&u).min(maxprec).max(1);
    w.write_bits((prec - 1) as u64, PBITS);
    let mut bits = PBITS;
    bits += encode_ints(w, maxbits.wrapping_sub(bits), prec, &u);
    if bits < minbits {
        w.pad(minbits - bits);
        bits = minbits;
    }
    bits
}

fn rev_decode_int_block<const N: usize>(
    r: &mut BitReader,
    minbits: u32,
    maxbits: u32,
    iblock: &mut [i32; N],
) -> u32 {
    let prec = r.read_bits(PBITS) as u32 + 1;
    let mut bits = PBITS;
    let mut u = [0u32; N];
    bits += decode_ints(r, maxbits.wrapping_sub(bits), prec, &mut u);
    if bits < minbits {
        r.skip(minbits - bits);
        bits = minbits;
    }
    inv_order(&u, iblock);
    inv_xform(iblock, rev_inv_lift);
    bits
}

/// Decode one int32 block (zfp_decode_block_int32_*).
pub fn decode_block_i32<const N: usize>(r: &mut BitReader, p: &Params, out: &mut [i32; N]) {
    if p.reversible() {
        rev_decode_int_block(r, p.minbits, p.maxbits, out);
    } else {
        decode_int_block(r, p.minbits, p.maxbits, p.maxprec, out);
    }
}

// ---------------------------------------------------------------------------
// float blocks

/// 2^e as f32, exact (subnormal or zero when e < -126; inf when e > 127),
/// matching ldexpf(1, e).
#[inline(always)]
fn pow2f(e: i32) -> f32 {
    if e > 127 {
        f32::INFINITY
    } else if e >= -126 {
        f32::from_bits(((e + 127) as u32) << 23)
    } else if e >= -149 {
        f32::from_bits(1u32 << (e + 149))
    } else {
        0.0
    }
}

/// Maximum number of bit planes to encode (ZFP precision()).
#[inline(always)]
fn precision(maxexp: i32, maxprec: u32, minexp: i32, dims: i32) -> u32 {
    let p = (maxexp as i64 - minexp as i64 + 2 * dims as i64 + 2).max(0);
    (maxprec as i64).min(p) as u32
}

/// frexpf exponent of max |x| with ZFP clamping; -EBIAS for zero.
fn exponent_block(f: &[f32]) -> i32 {
    // max |x| over the bit patterns; NaNs are skipped like ZFP's `max < f`
    let mut max = 0u32;
    for &x in f {
        let a = x.to_bits() & 0x7fff_ffff;
        max = max.max(if a > 0x7f80_0000 { 0 } else { a });
    }
    if max > 0 {
        let b = (max >> 23) as i32;
        match b {
            0 => 1 - EBIAS, // subnormal: clamped
            255 => 0,       // inf: glibc frexpf sets e = 0
            _ => b - 126,
        }
    } else {
        -EBIAS
    }
}

/// (int32)(float) as done by x86 cvttss2si: out-of-range and NaN give i32::MIN.
#[inline(always)]
fn f2i(x: f32) -> i32 {
    if x.abs() < 2147483648.0 {
        x as i32
    } else {
        i32::MIN
    }
}

#[inline(always)]
fn fwd_cast<const N: usize>(f: &[f32; N], emax: i32) -> [i32; N] {
    let s = pow2f(30 - emax);
    let mut i = [0i32; N];
    for j in 0..N {
        i[j] = f2i(s * f[j]);
    }
    i
}

#[inline(always)]
fn inv_cast<const N: usize>(i: &[i32; N], f: &mut [f32; N], emax: i32) {
    let s = pow2f(emax - 30);
    for j in 0..N {
        f[j] = s * i[j] as f32;
    }
}

fn encode_float_block_lossy<const N: usize>(w: &mut BitWriter, p: &Params, f: &[f32; N]) -> u32 {
    let mut bits = 1u32;
    let emax = exponent_block(f);
    let maxprec = precision(emax, p.maxprec, p.minexp, dims::<N>());
    let e = if maxprec != 0 {
        (emax + EBIAS) as u32
    } else {
        0
    };
    if e != 0 {
        bits += EBITS;
        w.write_bits(2 * e as u64 + 1, bits);
        let mut iblock = fwd_cast(f, emax);
        bits += encode_int_block(
            w,
            p.minbits.wrapping_sub(bits.min(p.minbits)),
            p.maxbits.wrapping_sub(bits),
            maxprec,
            &mut iblock,
        );
    } else {
        w.write_bit(false);
        if p.minbits > bits {
            w.pad(p.minbits - bits);
            bits = p.minbits;
        }
    }
    bits
}

fn decode_float_block_lossy<const N: usize>(
    r: &mut BitReader,
    p: &Params,
    f: &mut [f32; N],
) -> u32 {
    let mut bits = 1u32;
    if r.read_bit() {
        bits += EBITS;
        let emax = r.read_bits(EBITS) as i32 - EBIAS;
        let maxprec = precision(emax, p.maxprec, p.minexp, dims::<N>());
        let mut iblock = [0i32; N];
        bits += decode_int_block(
            r,
            p.minbits.wrapping_sub(bits.min(p.minbits)),
            p.maxbits.wrapping_sub(bits),
            maxprec,
            &mut iblock,
        );
        inv_cast(&iblock, f, emax);
    } else {
        *f = [0.0; N];
        if p.minbits > bits {
            r.skip(p.minbits - bits);
            bits = p.minbits;
        }
    }
    bits
}

fn rev_encode_float_block<const N: usize>(w: &mut BitWriter, p: &Params, f: &[f32; N]) -> u32 {
    let mut bits = 0u32;
    let emax = exponent_block(f);
    let mut iblock = if emax != -EBIAS {
        fwd_cast(f, emax)
    } else {
        [0; N]
    };
    // test whether block-floating-point transform is reversible
    let mut g = [0f32; N];
    if emax != -EBIAS {
        inv_cast(&iblock, &mut g, emax);
    }
    let reversible = f
        .iter()
        .zip(g.iter())
        .all(|(a, b)| a.to_bits() == b.to_bits());
    if reversible {
        let e = (emax + EBIAS) as u32;
        if e != 0 {
            bits += 2;
            w.write_bits(1, 2);
            bits += EBITS;
            w.write_bits(e as u64, EBITS);
        } else {
            w.write_bit(false);
            return 1;
        }
    } else {
        for j in 0..N {
            let x = f[j].to_bits() as i32;
            iblock[j] = if x < 0 {
                ((x as u32) ^ TCMASK) as i32
            } else {
                x
            };
        }
        bits += 2;
        w.write_bits(3, 2);
    }
    bits += rev_encode_int_block(
        w,
        p.minbits.wrapping_sub(bits.min(p.minbits)),
        p.maxbits.wrapping_sub(bits),
        p.maxprec,
        &mut iblock,
    );
    bits
}

fn rev_decode_float_block<const N: usize>(r: &mut BitReader, p: &Params, f: &mut [f32; N]) -> u32 {
    let mut bits = 1u32;
    if r.read_bit() {
        bits += 1;
        let mut iblock = [0i32; N];
        if r.read_bit() {
            bits += rev_decode_int_block(
                r,
                p.minbits.wrapping_sub(bits.min(p.minbits)),
                p.maxbits.wrapping_sub(bits),
                &mut iblock,
            );
            for j in 0..N {
                let x = iblock[j];
                let x = if x < 0 { (x as u32) ^ TCMASK } else { x as u32 };
                f[j] = f32::from_bits(x);
            }
        } else {
            bits += EBITS;
            let emax = r.read_bits(EBITS) as i32 - EBIAS;
            bits += rev_decode_int_block(
                r,
                p.minbits.wrapping_sub(bits.min(p.minbits)),
                p.maxbits.wrapping_sub(bits),
                &mut iblock,
            );
            if emax != -EBIAS {
                inv_cast(&iblock, f, emax);
            } else {
                *f = [0.0; N];
            }
        }
    } else {
        *f = [0.0; N];
        if p.minbits > bits {
            r.skip(p.minbits - bits);
            bits = p.minbits;
        }
    }
    bits
}

/// Encode one float block (zfp_encode_block_float_*).
pub fn encode_block_f32<const N: usize>(w: &mut BitWriter, p: &Params, f: &[f32; N]) {
    if p.reversible() {
        rev_encode_float_block(w, p, f);
    } else {
        encode_float_block_lossy(w, p, f);
    }
}

/// Decode one float block (zfp_decode_block_float_*).
pub fn decode_block_f32<const N: usize>(r: &mut BitReader, p: &Params, f: &mut [f32; N]) {
    if p.reversible() {
        rev_decode_float_block(r, p, f);
    } else {
        decode_float_block_lossy(r, p, f);
    }
}
