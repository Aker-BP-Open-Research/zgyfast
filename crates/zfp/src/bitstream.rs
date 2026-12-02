//! 64-bit word bit stream, same bit order as ZFP: bits fill each
//! little-endian 64-bit word from the least significant bit.

#[inline(always)]
fn mask(n: u32) -> u64 {
    if n >= 64 {
        !0
    } else {
        (1u64 << n) - 1
    }
}

pub struct BitReader<'a> {
    data: &'a [u8],
    /// Byte offset of the next word to load.
    pos: usize,
    /// Unread bits, aligned at bit 0. Bits above `bits` are zero.
    buf: u64,
    bits: u32,
}

impl<'a> BitReader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        BitReader {
            data,
            pos: 0,
            buf: 0,
            bits: 0,
        }
    }

    #[inline(always)]
    fn next_word(&mut self) -> u64 {
        let p = self.pos;
        self.pos += 8;
        match self.data.get(p..p + 8) {
            Some(b) => u64::from_le_bytes(b.try_into().unwrap()),
            None => self.tail_word(p),
        }
    }

    #[cold]
    fn tail_word(&self, p: usize) -> u64 {
        let mut w = [0u8; 8];
        if p < self.data.len() {
            let rest = &self.data[p..];
            w[..rest.len()].copy_from_slice(rest);
        }
        u64::from_le_bytes(w)
    }

    /// Bit offset of the next bit to read.
    pub fn tell(&self) -> usize {
        self.pos * 8 - self.bits as usize
    }

    pub fn len_bits(&self) -> usize {
        self.data.len() * 8
    }

    #[inline(always)]
    pub fn read_bit(&mut self) -> bool {
        if self.bits == 0 {
            self.buf = self.next_word();
            self.bits = 64;
        }
        let b = self.buf & 1 != 0;
        self.buf >>= 1;
        self.bits -= 1;
        b
    }

    /// Read 0 <= n <= 64 bits.
    #[inline(always)]
    pub fn read_bits(&mut self, n: u32) -> u64 {
        if n <= self.bits {
            let v = self.buf & mask(n);
            self.buf = self.buf.checked_shr(n).unwrap_or(0);
            self.bits -= n;
            v
        } else {
            let w = self.next_word();
            let v = (self.buf | (w << self.bits)) & mask(n);
            let used = n - self.bits; // 1..=64
            self.buf = w.checked_shr(used).unwrap_or(0);
            self.bits = 64 - used;
            v
        }
    }

    /// Read zero bits until a one bit is read or `limit` zero bits were read.
    /// Returns the number of zero bits read (a one bit, if read, is consumed).
    #[inline(always)]
    pub fn skip_zeros(&mut self, mut limit: u32) -> u32 {
        let mut zeros = 0;
        loop {
            if limit == 0 {
                return zeros;
            }
            if self.bits == 0 {
                self.buf = self.next_word();
                self.bits = 64;
            }
            let z = self.buf.trailing_zeros().min(self.bits);
            if z >= limit {
                self.buf >>= limit; // limit <= 63 (callers pass size - 1 - n)
                self.bits -= limit;
                return zeros + limit;
            }
            if z < self.bits {
                // one bit found at position z
                self.buf = self.buf.checked_shr(z + 1).unwrap_or(0);
                self.bits -= z + 1;
                return zeros + z;
            }
            // all buffered bits are zero
            zeros += z;
            limit -= z;
            self.buf = 0;
            self.bits = 0;
        }
    }

    pub fn skip(&mut self, mut n: u32) {
        while n > 0 {
            let m = n.min(64);
            self.read_bits(m);
            n -= m;
        }
    }
}

pub struct BitWriter {
    words: Vec<u64>,
    buf: u64,
    bits: u32,
}

impl BitWriter {
    pub fn with_capacity_bytes(bytes: usize) -> Self {
        BitWriter {
            words: Vec::with_capacity(bytes / 8 + 1),
            buf: 0,
            bits: 0,
        }
    }

    #[inline(always)]
    pub fn write_bit(&mut self, bit: bool) -> bool {
        self.buf |= (bit as u64) << self.bits;
        self.bits += 1;
        if self.bits == 64 {
            self.words.push(self.buf);
            self.buf = 0;
            self.bits = 0;
        }
        bit
    }

    /// Write the low n bits (0 <= n <= 64) of `v`.
    #[inline(always)]
    pub fn write_bits(&mut self, v: u64, n: u32) {
        let v = v & mask(n);
        self.buf |= v << self.bits;
        let total = self.bits + n;
        if total >= 64 {
            self.words.push(self.buf);
            self.buf = v.checked_shr(64 - self.bits).unwrap_or(0);
            self.bits = total - 64;
        } else {
            self.bits = total;
        }
    }

    pub fn pad(&mut self, mut n: u32) {
        while n > 0 {
            let m = n.min(64);
            self.write_bits(0, m);
            n -= m;
        }
    }

    /// Flush to a word boundary and return the bytes.
    pub fn finish(mut self) -> Vec<u8> {
        if self.bits > 0 {
            self.words.push(self.buf);
        }
        let mut out = Vec::with_capacity(self.words.len() * 8);
        for w in &self.words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }
}
