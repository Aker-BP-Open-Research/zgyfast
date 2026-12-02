//! Single-thread throughput of decode/encode on fixture streams.
//! Usage: cargo run --release --example bench -- <stream.zfp>...
//! MB/s counts uncompressed f32 bytes (1 MB = 1e6 bytes).

use std::time::{Duration, Instant};

fn rate(bytes: usize, f: &mut dyn FnMut()) -> f64 {
    f(); // warm up
    let (mut n, t0) = (0u32, Instant::now());
    while t0.elapsed() < Duration::from_millis(1500) {
        f();
        n += 1;
    }
    bytes as f64 * n as f64 / t0.elapsed().as_secs_f64() / 1e6
}

fn main() {
    for path in std::env::args().skip(1) {
        let stream = std::fs::read(&path).unwrap();
        let (data, shape) = zgy_zfp::decompress(&stream).unwrap();
        let bytes = data.len() * 4;
        let dec = rate(bytes, &mut || {
            std::hint::black_box(zgy_zfp::decompress(std::hint::black_box(&stream)).unwrap());
        });
        let name = path.rsplit('/').next().unwrap();
        let param = name.split('.').nth(1).unwrap();
        let enc = match param {
            "rev" => rate(bytes, &mut || {
                std::hint::black_box(zgy_zfp::compress_reversible(&data, shape));
            }),
            p if p.starts_with('p') => {
                let prec: u32 = p[1..].parse().unwrap();
                rate(bytes, &mut || {
                    std::hint::black_box(zgy_zfp::compress_precision(&data, shape, prec));
                })
            }
            _ => f64::NAN,
        };
        println!(
            "{name:28} ratio {:5.2}  decode {dec:7.1} MB/s  encode {enc:7.1} MB/s",
            bytes as f64 / stream.len() as f64
        );
    }
}
