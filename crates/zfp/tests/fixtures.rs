//! Compare against zfpy fixtures (see tests/gen_fixtures.py).

use std::path::PathBuf;

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn fnv1a64(v: &[f32]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for x in v {
        for b in x.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    h
}

fn read(name: &str) -> Vec<u8> {
    std::fs::read(dir().join(name)).unwrap()
}

#[test]
fn zfpy_fixtures() {
    let manifest = std::fs::read_to_string(dir().join("manifest.txt")).unwrap();
    let (mut n_dec, mut n_enc) = (0, 0);
    for line in manifest.lines().filter(|l| !l.is_empty()) {
        let f: Vec<&str> = line.split_whitespace().collect();
        let (stream_name, input, param, shape, hash) = (f[0], f[1], f[2], f[3], f[4]);
        let stream = read(stream_name);

        // (a) decode equals zfpy decode, bit for bit
        let (dec, dshape) = zfgy(&stream, stream_name);
        let mut want: Vec<usize> = shape.split('x').map(|s| s.parse().unwrap()).collect();
        while want.len() < 3 {
            want.insert(0, 1);
        }
        assert_eq!(dshape.to_vec(), want, "{stream_name}: shape");
        assert_eq!(
            format!("{:016x}", fnv1a64(&dec)),
            hash,
            "{stream_name}: decode differs from zfpy"
        );
        n_dec += 1;

        // (b) encode equals zfpy bytes
        if input != "-" {
            let (data, s) = zfgy(&read(input), input);
            let enc = if param == "rev" {
                zgy_zfp::compress_reversible(&data, s)
            } else {
                zgy_zfp::compress_precision(&data, s, param[1..].parse().unwrap())
            };
            assert!(
                enc == stream,
                "{stream_name}: encode differs from zfpy ({} vs {} bytes)",
                enc.len(),
                stream.len()
            );
            n_enc += 1;
        }
    }
    eprintln!("checked {n_dec} decodes and {n_enc} encodes");
    assert!(n_dec > 0 && n_enc > 0);
}

fn zfgy(stream: &[u8], name: &str) -> (Vec<f32>, [usize; 3]) {
    zgy_zfp::decompress(stream).unwrap_or_else(|e| panic!("{name}: {e}"))
}

#[test]
fn rejects_bad_input() {
    assert_eq!(
        zgy_zfp::decompress(b"xyz").unwrap_err(),
        zgy_zfp::Error::Truncated
    );
    assert_eq!(
        zgy_zfp::decompress(&[0u8; 32]).unwrap_err(),
        zgy_zfp::Error::BadMagic
    );
    let s = read("smooth64.p12.zfp");
    let mut big = s[..16].to_vec();
    big[5] = 0xff; // claim a larger field than the data can hold
    assert_eq!(
        zgy_zfp::decompress(&big).unwrap_err(),
        zgy_zfp::Error::Truncated
    );
    assert_eq!(
        zgy_zfp::decompress(&s[..s.len() / 2]).unwrap_err(),
        zgy_zfp::Error::Truncated
    );
}

#[test]
fn corrupt_streams_do_not_panic() {
    let mut seed = 0x9e3779b97f4a7c15u64;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for name in [
        "noise_5x7x9.p12.zfp",
        "noise_5x7x9.rev.zfp",
        "noise_5x7x9.rate=1.zfp",
        "int3d_6x9x7.rev.zfp",
        "smooth16.p0.zfp",
    ] {
        let s = read(name);
        for _ in 0..300 {
            let mut c = s.clone();
            for _ in 0..1 + rnd() % 8 {
                let i = (rnd() % c.len() as u64) as usize;
                c[i] ^= 1 << (rnd() % 8);
            }
            let cut = (rnd() % (c.len() as u64 + 1)) as usize;
            let _ = zgy_zfp::decompress(&c[..cut.max(c.len() / 2)]);
        }
    }
}
