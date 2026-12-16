# zgyfast

Fast reader and writer for ZGY seismic files (the format of Petrel and
[OpenZGY](https://community.opengroup.org/osdu/platform/domain-data-mgmt-services/seismic/open-zgy)),
written in Rust, with Python and JavaScript (WebAssembly) bindings.

- **Drop-in for pyzgy:** the Python API follows [pyzgy](https://github.com/equinor/pyzgy)
  (`zgyfast.open`, `SeismicReader`, `SeismicWriter`, `tools.cube`), and its tests run against zgyfast.
- **Compatible files:** the writer produces the same LOD bricks, statistics and histogram as
  OpenZGY/Python, bit for bit (`tests/test_openzgy_compat.py`).
- **Formats:** ZGY versions 1-4 for reading; int8, int16 and float32 samples; ZFP-compressed
  bricks (read and write, with a pure-Rust ZFP codec in `crates/zfp`, so no C library is needed).
- **Cloud reads:** Azure Blob and other http(s) storage, with parallel range requests.
- **Safe writes:** a file appears only when it is complete; writes can come in any order.
- **Documented format:** [SPEC.md](https://github.com/Aker-BP-Open-Research/zgyfast/blob/main/SPEC.md) describes the file format byte by byte.

## Performance

zgyfast compared with pyzgy 0.1.1 (OpenZGY/Python), with the same calls. Reads: a 940 x 2245 x
2001 survey (6.5 GB) on a local NVMe disk, median of 5 random positions. Writes: a 512³ float32
volume with all LODs, statistics and histogram. 16 threads (`RAYON_NUM_THREADS=16`) on a Xeon
Gold 6248R; pyzgy uses one thread.

| Operation | pyzgy | zgyfast | Speed-up |
|---|---:|---:|---:|
| Inline (2245 x 2001) | 7.87 s | 0.147 s | 54x |
| Crossline (940 x 2001) | 2.30 s | 0.063 s | 37x |
| Z-slice (940 x 2245) | 2.48 s | 0.069 s | 36x |
| Subvolume 128³ | 0.127 s | 0.0061 s | 21x |
| Write 512³, uncompressed (614 MB) | 13.5 s | 2.87 s | 4.7x |
| Write 512³, ZFP snr 30 (100 MB) | 37.0 s | 0.81 s | 45x |

Both libraries write files of the same size. pyzgy runs on OpenZGY/Python, which has no thread
option for local files (`threads = 1` in `openzgy/impl/file.py`) and decodes and computes LODs
in Python. Several processes can raise its throughput for many reads, not the time of one read.

## Install

Prebuilt wheels for Python >= 3.10, no Rust toolchain needed:

- Linux: x86_64 and aarch64, glibc >= 2.28
- macOS: Apple silicon (arm64, macOS >= 11) and Intel (x86_64, macOS >= 10.12)
- Windows: x64


```sh
pip install zgyfast
# or
uv add zgyfast
```

Other platforms: install from source (needs a C linker and Rust >= 1.88; maturin downloads Rust
if `cargo` is missing):

```sh
pip install "zgyfast @ git+https://github.com/Aker-BP-Open-Research/zgyfast"
```

## Python

```python
import numpy as np
import zgyfast

with zgyfast.open("in.zgy") as f:              # segyio-like, as pyzgy.open
    il = f.iline[f.ilines[0]]
    xl = f.xline[f.xlines[3]]
    z = f.depth_slice[10]
    tr = f.trace[5]
    hdr = f.header[5]                          # dict keyed by segyio TraceField byte

with zgyfast.SeismicReader("in.zgy") as r:     # as pyzgy.read.SeismicReader
    a = r.read_inline_number(r.ilines[0])
    b = r.read_subvolume(min_il=0, max_il=2, min_xl=0, max_xl=2, min_z=0, max_z=20)
    cube = r.read_volume()

data = np.zeros((10, 10, 10), np.float32)
with zgyfast.SeismicWriter("out.zgy", data.shape, 0.0, 4.0, (100, 100), (1, 2)) as w:
    w.write_volume(data)                       # LODs, statistics, histogram on close

zgyfast.tools.cube("in.zgy")
```

`SeismicWriter` takes three keyword arguments that pyzgy does not have:
`datatype="float" | "int16" | "int8"`, `datarange=(lo, hi)` (needed for int
types), and `snr=` (ZFP compression in dB; 30 is a common value).

The writer writes to `<filename>.tmp` and renames it to `filename` on close, after
an fsync. If the `with` block ends with an exception, or the process stops before
close, `filename` is not changed (a killed process can leave the `.tmp` file).
Writes can come in any order and shape, for example one inline at a time, also for
compressed files: bricks that are written only in part stay in memory until they
are complete or the writer closes.

Brick reads, writes and LOD generation use all CPUs that the process can use
(rayon). Set `RAYON_NUM_THREADS` to use fewer, for example to the slot count of a
batch job, or when several worker processes run on one node. A worker made with
`fork` after the parent read a file runs single-threaded.

Lower level: `zgyfast.ZgyReader(path).read(start, size, lod=0)` returns any box
at any LOD as a float32 array. The `size`, `nlods`, `corners`, `statistics` and
`histogram` properties give the metadata.
`ZgyReader.read_traces(ij, k0, nk, lod=0)` reads samples `k0 .. k0+nk` of
any list of traces (`ij` int array, shape (n, 2)), for example along a polyline;
each brick is decoded once and all bricks are read in parallel. `zgyfast.ZgyWriter` is the matching
writer; call `close()` to finish the file, or `discard()` to delete the `.tmp` file.
`ZgyWriter.writeconst(start, value, size, is_storage=False)` sets a box to one value, as OpenZGY
`writeconst`; bricks that the box covers completely are stored as constants, with no sample data.
`ZgyReader.readconst(start, size, lod=0, as_float=True)` returns the value of a box if the brick
table shows that all its samples are the same, else `None`, as OpenZGY `readconst`; it reads no
sample data.
`ZgyWriter.write(start, data)` takes float32 values, or for int8/int16 files also an array of that
type with storage values (no scaling, 1 or 2 bytes per sample instead of 4).

### Azure Blob and other http(s) storage

`ZgyReader`, `SeismicReader` and `open` also take an http(s) URL, or a list of URLs of
blobs that hold the file back to back (a Seismic Store dataset is split into the blobs
`0`, `1`, ...). Use a URL with a SAS token or a public URL, or pass
`credential=azure.identity.DefaultAzureCredential()` (any object with `get_token`); the
token is renewed 5 minutes before it expires.

```python
with zgyfast.open([f"https://ACCOUNT.blob.core.windows.net/CONTAINER/ds/{i}?{sas}" for i in range(n)]) as f:
    il = f.iline[f.ilines[0]]
```

Blob reads are parallel: 64 download threads send range
requests over kept-alive connections and give each brick to the rayon threads to decode as
soon as it arrives. Requests for nearby bricks are joined up to 1 MiB (at most twice the
bytes the bricks need), and reads larger than 1 MiB are split into 1 MiB parts. A request
that gets no bytes for 2 s is tried again, 3 times at most. Open reads the first 1 MiB
(headers and usually the brick LUT) in one request.

Differences from pyzgy: `header[i]` is a plain `dict`, not a `segyio.Field`.
There is no xarray backend.

## JavaScript (browser)

```sh
wasm-pack build crates/zgy-wasm --release --target web --out-dir ../../js/pkg --out-name zgyfast
```

```html
<script type="module">
import init, { SeismicReader, SeismicWriter } from "./pkg/zgyfast.js";
await init();
const r = new SeismicReader(new Uint8Array(await file.arrayBuffer()));
const inline = r.readInline(0);          // Float32Array, nXlines * nSamples, sample fastest
const w = new SeismicWriter([r.nIlines, r.nXlines, r.nSamples], r.samples[0], r.zinc,
                            r.annotstart, r.annotinc, r.corners);
w.writeVolume(r.readVolume());
const bytes = w.finish();                // Uint8Array with the .zgy file
</script>
```

The methods are camelCase forms of the pyzgy names (`readInline`, `readCrosslineNumber`,
`readZslice`, `getTrace`, `readSubvolume`, `readVolume`, ...). Arrays are flat, in C order.
`js/index.html` is a small viewer. Serve the `js` folder over HTTP; then open a
file, or use `index.html?url=file.zgy`. The whole file is held in memory, so files
are limited to about 2-4 GiB in the browser.

## Rust

```rust
let r = zgy::Reader::open("in.zgy")?;
let inline = r.read(0, [10, 0, 0], [1, r.meta().size[1], r.meta().size[2]])?;
```

Brick decode, encode and LOD generation run in parallel (rayon, feature `parallel`, on by default).
`zgy::Writer` must be closed with `close()`; dropping it without `close()` deletes the
`.tmp` file that `Writer::create` made.

## Development

```sh
uv run pytest                                        # pyzgy tests + wasm check (if js/pkg is built)
PYTHONPATH=<pyzgy checkout> python -m pytest tests/test_openzgy_compat.py   # vs OpenZGY (+ zfpy)
cargo test -p zgy-zfp                                # ZFP codec vs zfpy fixtures
```

`.github/workflows/release.yml` builds and tests the wheels on Linux (x86_64, aarch64),
Windows (x86_64) and macOS (arm64, x86_64) for every push to main and every pull request.
New release: push a `v*` tag; the same workflow attaches the wheels and an sdist to the release.

## License

MIT ([LICENSE](https://github.com/Aker-BP-Open-Research/zgyfast/blob/main/LICENSE)). The ZFP codec in `crates/zfp` is a port of
[ZFP](https://github.com/LLNL/zfp) 1.0 and keeps its BSD-3-Clause license
([crates/zfp/LICENSE](https://github.com/Aker-BP-Open-Research/zgyfast/blob/main/crates/zfp/LICENSE), [NOTICE](https://github.com/Aker-BP-Open-Research/zgyfast/blob/main/crates/zfp/NOTICE)). Some tests and
the test data in `tests/` come from [pyzgy](https://github.com/equinor/pyzgy) and keep its Apache-2.0
license ([tests/LICENSE](https://github.com/Aker-BP-Open-Research/zgyfast/blob/main/tests/LICENSE)).
