# zgy-zfp

Pure-Rust ZFP codec (no C, no `unsafe`, no dependencies) for the compressed
bricks in ZGY seismic files. The streams are the ones that
`zfpy.compress_numpy` makes: full header (magic `zfp` + codec 5, 52-bit
field metadata, 12- or 64-bit mode), 64-bit stream words. Builds for
`x86_64` and `wasm32-unknown-unknown`.

## API

```rust
pub fn decompress(data: &[u8]) -> Result<(Vec<f32>, [usize; 3]), Error>;
pub fn compress_precision(data: &[f32], shape: [usize; 3], precision: u32) -> Vec<u8>;
pub fn compress_reversible(data: &[f32], shape: [usize; 3]) -> Vec<u8>;
```

- Shapes are numpy C order (`[s0, s1, s2]`, last axis fastest). ZFP gets
  `nx = s2, ny = s1, nz = s0`, the same mapping as zfpy.
- `decompress` reads float32 and int32 fields (int32 converted to f32) in
  1D, 2D and 3D, in all modes: fixed rate, fixed precision, fixed accuracy,
  expert (64-bit mode word) and reversible. 1D/2D shapes are returned as
  `[1, 1, nx]` / `[1, ny, nx]`.
- `compress_precision(.., p)` = `zfpy.compress_numpy(arr, precision=p)` and
  `compress_reversible` = `zfpy.compress_numpy(arr)`, byte for byte, for 3D
  float32 arrays. They panic if `data.len()` does not match `shape` or an
  axis is not in `1..=65536`.

## Tests

`tests/gen_fixtures.py` (zfpy 1.0.1) writes the streams in `tests/fixtures`;
`cargo test` checks that the Rust decode is bit-identical to the zfpy decode
(70 streams) and that the Rust encode is byte-identical to zfpy (51 streams).
Cases: smooth, seismic-like, noise, zeros with -0.0, mixed magnitudes
(1e-30..1e30), tiny values (< 2^-98), shapes 64^3, 16^3, 5x7x9, 9x6x11,
8^3, 6x5x4, 1x1x13, 13x1x2, 1D 37, 2D 10x13, int32 6x9x7; precision
0/4/8/12/16/20/32/64, reversible, rate 0.25/1/2/4/8/16, tolerance.

```sh
uv venv --python 3.12 .venv && uv pip install --python .venv numpy zfpy
.venv/bin/python tests/gen_fixtures.py   # optional, fixtures are committed
cargo test
cargo build --target wasm32-unknown-unknown
```

## Benchmark

Single thread, pinned core (`taskset -c 7`), Xeon Gold 6342, 64^3 float32
bricks (1 MB = 1e6 bytes of uncompressed f32). Run
`cargo run --release --example bench -- <streams>` and
`.venv/bin/python examples/bench_zfpy.py <streams>`.

| stream            | ratio | decode Rust | decode zfpy | encode Rust | encode zfpy |
|-------------------|------:|------------:|------------:|------------:|------------:|
| smooth64 p4       | 110.0 |        1264 |        1584 |         790 |         631 |
| smooth64 p8       |  34.1 |         958 |         990 |         661 |         374 |
| smooth64 p12      |  12.8 |         747 |         581 |         546 |         258 |
| smooth64 p16      |   6.3 |         613 |         384 |         472 |         196 |
| smooth64 p20      |   3.8 |         517 |         283 |         416 |         160 |
| seismic64 p8      |   8.2 |         977 |         570 |         647 |         345 |
| seismic64 p16     |   2.7 |         805 |         294 |         561 |         210 |
| smooth64 reversible | 1.3 |         569 |         152 |         384 |         116 |
| seismic64 reversible | 1.4 |        825 |         179 |         493 |         147 |

The Rust codec builds all bit planes of a block with one bit-matrix
transpose, so it is faster than the C code except at very low precision
(p4 decode: 0.8x).

## Not supported

- double and int64 fields (`Error::UnsupportedType`), 4D fields
  (`Error::UnsupportedDims`).
- Encoding other than 3D float32 precision/reversible.
- Codec versions other than 5, and ZFP builds with non-default options
  (`ZFP_ROUNDING_MODE`, `ZFP_WITH_TIGHT_ERROR`, `ZFP_WITH_DAZ`, non-64-bit
  stream words).
- Blocks whose max |x| is below 2^-98: ZFP's scale factor overflows to
  infinity there; this crate copies the x86 result (`cvttss2si` gives
  `i32::MIN`), so streams match x86 zfpy, not other CPUs.
