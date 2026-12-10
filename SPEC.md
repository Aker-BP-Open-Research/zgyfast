# ZGY file format: byte-level specification (versions 1–4)

Audience: an engineer who must implement a ZGY **reader and writer in Rust** without reading the
Python source. The authority is OpenZGY/Python (`pyzgy/openzgy`). OpenZGY/C++ (`native/src/impl`, master
branch) was used to confirm unclear points. Each claim marked **[verified]** was checked with a hexdump or a
round trip with the files in `pyzgy/test_data/` or with files that OpenZGY/Python wrote.

Conventions:

* All integers and floats are **little-endian**. Structs are **packed** (no alignment padding).
* Types: `u8 i32 u32 i64 u64 f32 f64`. `char[16]` is a raw 16-byte array.
* "Brick" = a 3-D block of samples, default 64×64×64. "LOD" = level of detail. LOD 0 = full resolution.
* Axis order is always `(i, j, k)` = (inline, crossline, sample/vertical).
* "Storage value" = the raw value in the file (int8/int16/float32). "Float value" = the value the API returns.

---------------------------------------------------------------------------------------------------

## 0. File layout at a glance

```
v2 / v3 / v4  (all headers contiguous, offsets implicit)
 offset            size                      section
 0                 8                         FileHeader
 8                 1                         OffsetHeader (one byte, value 0x00, ignored)
 9                 337                       InfoHeader
 346               S = InfoHeader.slbufsize  StringList
 346+S             2064                      HistHeader
 2410+S            8*NA                      Alpha lookup table (NA entries, u64)
 2410+S+8*NA       8*NB                      Brick lookup table (NB entries, u64)
 H = 2410+S+8*(NA+NB)                        end of headers
 H .. P            zero bytes                padding: P = ceil(H / BB) * BB   (writer convention)
 P ..              brick data                uncompressed bricks are BB bytes each; compressed bricks are variable
```

`BB` = bytes in one uncompressed brick = `bs0*bs1*bs2*itemsize` (64³ → 262 144 for int8, 524 288 for int16,
1 048 576 for float32). `NA`, `NB` are derived from the survey size (section 3.1).

```
v1  (offsets explicit; only FileHeader and OffsetHeader are known to be contiguous)
 0      8     FileHeader
 8      32    OffsetHeaderV1 (4 offsets)
 infoff 146   InfoHeaderV1
 histoff 1032 HistHeaderV1
 alphalupoff  8*NA   Alpha LUT  (u64 entries with hi/lo 32-bit words swapped)
 bricklupoff  8*NB   Brick LUT  (same quirk)
 (no StringList in v1)
```

Version summary:

| Version | Header layout | LUT entry encoding | Compressed bricks | Notes |
|---|---|---|---|---|
| 1 | explicit offsets, V1 structs | hi/lo words swapped | no | bricks 8×8 trace sub-tiled ("scrambled"), bricksize fixed 64³ |
| 2 | contiguous, V2 structs | plain u64 LE | no | identical byte layout to v3 |
| 3 | same as v2 | same as v2 | no | current uncompressed version |
| 4 | same as v2 | same as v2, plus 0xC0 tag | yes (ZFP) | OpenZGY/Python writes v4 when a compressor is given; OpenZGY/C++ writes v4 when compressed **or** when LOD>0 data is missing |

v2, v3 and v4 have **byte-identical** header structures in both reference implementations. The version
number tells old readers what features to expect. The old ZGY-Public library (Petrel) cannot read v4.

---------------------------------------------------------------------------------------------------

## 1. FileHeader (8 bytes at offset 0, all versions)

| Off | Type | Field | Value |
|---|---|---|---|
| 0 | `u8[4]` | magic | `56 42 53 00` = `"VBS\0"` (uncompressed ZGY). `"VCS\0"` = old compressed ZGY, **not supported** → reject. |
| 4 | `u32` | version | 1, 2, 3 or 4. Reject other values. |

### 1.1 OffsetHeader

* **v2/v3/v4**: exactly **1 byte** at offset 8 (value 0, ignore on read, write 0). It is an artefact of an
  empty C++ class. All later offsets are implicit (section 0) and depend on `slbufsize` and on `size`.
* **v1**: 32 bytes at offset 8 = eight `u32` LE words `w[0..8]`. Each offset is `(w[2n] << 32) | w[2n+1]`
  (high word stored first, each word little-endian):

| Off | Field |
|---|---|
| 8  | `infoff`      (w0 hi, w1 lo) |
| 16 | `alphalupoff` (w2, w3) |
| 24 | `bricklupoff` (w4, w5) |
| 32 | `histoff`     (w6, w7) |

Section sizes in v1: info 146, hist 1032, alpha LUT 8·NA, brick LUT 8·NB. v1 has no string list.

How to locate each section (reader algorithm):
1. Read FileHeader. 2. Read OffsetHeader (1 byte or 32 bytes). 3. Read InfoHeader (at 9, or `infoff`).
4. Compute `S = slbufsize` (v2+), lodsizes, NA, NB from the InfoHeader. 5. Compute or read the other offsets.
6. Read StringList, HistHeader, alpha LUT, brick LUT.

---------------------------------------------------------------------------------------------------

## 2. InfoHeader

### 2.1 InfoHeader v2/v3/v4 (337 bytes at file offset 9) [verified]

`rel` = offset inside the header, `abs` = file offset (= rel + 9).

| rel | abs | Type | Field | Meaning / writer value (OpenZGY) |
|---|---|---|---|---|
| 0 | 9 | `i32[3]` | bricksize | Brick size (i,j,k). Always (64,64,64) in practice. OpenZGY accepts any power of 2 ≥ 4 on write. |
| 12 | 21 | `u8` | datatype | `RawDataType`: 0=int8, 1=uint8, 2=int16, 3=uint16, 4=int32, 5=uint32, 6=float32, 7=IBM float (not supported). Only 0, 2, 6 are used in practice. Invalid value → file is unusable. |
| 13 | 22 | `f32[2]` | file_codingrange (lo, hi) | Int types: float value of the lowest/highest storage value (section 4.3). Float: writer sets it to `(smin, smax)` from the statistics, or `(-1, +1)` if no valid sample (and `(0,0)` if finalize never ran). |
| 21 | 30 | `u8[16]` | dataid | GUID set at creation (random v4 UUID, see 8.3). |
| 37 | 46 | `u8[16]` | verid | GUID set at creation (random). API exposes it as a string (8.3). |
| 53 | 62 | `u8[16]` | previd | All zero in OpenZGY files. |
| 69 | 78 | `u8` | srctype | Writer: same as datatype. Reader: invalid → use datatype. |
| 70 | 79 | `f32[3]` | orig | (annotstart_il, annotstart_xl, zstart). |
| 82 | 91 | `f32[3]` | inc | (annotinc_il, annotinc_xl, zinc). |
| 94 | 103 | `i32[3]` | size | Survey size in samples (ni, nj, nk). |
| 106 | 115 | `i32[3]` | curorig | Unused. Write (0,0,0). Ignore on read. |
| 118 | 127 | `i32[3]` | cursize | Unused. OpenZGY writes `size`; Petrel wrote (64,64,64). Ignore on read. |
| 130 | 139 | `i64` | scnt | Statistics: number of finite LOD-0 samples (section 6). |
| 138 | 147 | `f64` | ssum | Sum of float values. |
| 146 | 155 | `f64` | sssq | Sum of squared float values. |
| 154 | 163 | `f32` | smin | Minimum float value. |
| 158 | 167 | `f32` | smax | Maximum float value. |
| 162 | 171 | `f32[3]` | srvorig | Unused. Write `orig`. |
| 174 | 183 | `f32[3]` | srvsize | Unused. Write `size[n]*inc[n]` for n=0,1,2. |
| 186 | 195 | `u8` | gdef | `RawGridDefinition`: 0 Unknown, 1 Parametric, 2 ThreePoint, 3 FourPoint. Write 3. Ignore on read (always treat as ThreePoint). |
| 187 | 196 | `f64[2]` | gazim | Unused. Write 0. |
| 203 | 212 | `f64[2]` | gbinsz | Unused. Write 0. |
| 219 | 228 | `f32[4]` | gpiline | Inline annotation of 4 control points. |
| 235 | 244 | `f32[4]` | gpxline | Crossline annotation of 4 control points. |
| 251 | 260 | `f64[4]` | gpx | World X of 4 control points. |
| 283 | 292 | `f64[4]` | gpy | World Y of 4 control points. |
| 315 | 324 | `u8` | hdim | `RawHorizontalDimension`: 0 Unknown, 1 Length, 2 ArcAngle. |
| 316 | 325 | `f64` | hunitfactor | Storage → SI factor for gpx/gpy. Writer default 1. (C++ reader: ≤0 → 1.) |
| 324 | 333 | `u8` | vdim | `RawVerticalDimension`: 0 Unknown, 1 Depth, 2 SeismicTWT, 3 SeismicOWT. |
| 325 | 334 | `f64` | vunitfactor | Storage → SI factor for orig[2]/inc[2] (e.g. 0.001 for ms). Writer default 1. (C++ reader: ≤0 → 1.) |
| 333 | 342 | `u32` | slbufsize | Byte size of the StringList that follows. |
| 337 | 346 | — | end | |

Invalid values of srctype, gdef, hdim, vdim are replaced by defaults on read (no error).
There is **no hash, checksum, or timestamp** anywhere in the ZGY format. The three GUIDs are the only identity fields.

Derived values (not stored; compute them):

| Name | Formula |
|---|---|
| `lodsizes[L]` (bricks per dim) | section 3.1 |
| `nlods` | `len(lodsizes)` |
| `brickoffsets[L]`, `alphaoffsets[L]` | section 3.1 |
| `safe_codingrange` | for int datatypes: if lo/hi not finite or `hi <= lo` → `(imin, imax)` of the storage type (no scaling). Else `file_codingrange`. Float: unchanged. |
| `ocp_world / ocp_annot / ocp_index` | section 2.4 |
| API `datarange` | float file: `(smin, smax)`; int file: `safe_codingrange` |
| API `zunitdim` | vdim 1 → length; 2,3 → time; else unknown |
| API `hunitdim` | hdim 1 → length; 2 → arcangle; else unknown |

### 2.2 InfoHeader v1 (146 bytes at `infoff`)

| rel | Type | Field | Notes |
|---|---|---|---|
| 0 | `i32[3]` | size | |
| 12 | `i32[3]` | orig | integers only |
| 24 | `i32[3]` | inc | integers only |
| 36 | `f32[3]` | incfactor | unused (write 1,1,1) |
| 48 | `i32[4]` | gpiline | |
| 64 | `i32[4]` | gpxline | |
| 80 | `f64[4]` | gpx | |
| 112 | `f64[4]` | gpy | |
| 144 | `u8` | datatype | as v2 |
| 145 | `u8` | coordtype | 0 unknown, 1 m, 2 ft, 3 arcsec, 4 deg, 5 DMS |

v1 derived values: bricksize = (64,64,64); codingrange = `(HistHeaderV1.min, HistHeaderV1.max)` (section 3.3);
statistics: none (C++ returns cnt=0, sum=0, ssq=0, smin/smax = histogram range); GUIDs zero; strings empty; vdim Unknown, vunitfactor 1.
coordtype → (hdim, hunitname, hunitfactor): 1 → (Length,"m",1.0); 2 → (Length,"ft",0.3048);
3 → (ArcAngle,"arcsec", Python 1.0 / C++ 3600.0); 4 → (ArcAngle,"deg", Python 3600.0 / C++ 1.0); 5 → unknown; else Unknown,"",1.0.
(The two reference implementations disagree for 3 and 4. v1 files with arc units are unlikely.)

### 2.3 StringList (v2+, `slbufsize` bytes at offset 346)

Five NUL-terminated ASCII strings, in this order:

| # | Field | API |
|---|---|---|
| 0 | srcname | — (Petrel writes "Petrel ZGY") |
| 1 | srcdesc | — |
| 2 | hprjsys | projection text (free form) |
| 3 | hunitname | `hunitname` (e.g. "m") |
| 4 | vunitname | `zunitname` (e.g. "ms") |

Writer: `s0 \0 s1 \0 s2 \0 s3 \0 s4 \0`; `slbufsize` = total byte length including all 5 NULs (all empty → 5).
Reader: split the buffer on `\0`; take entries 0..4; ignore trailing data. Non-ASCII bytes → replacement character.
Python reader requires at least 5 entries if `slbufsize > 0` (always write 5 NULs). If `slbufsize == 0`, all strings are empty.

### 2.4 Corners: stored control points ⇄ API `corners`

API `corners` = world (X,Y) of the 4 ordered corner points (OCP), in this order:

| # | index (i,j) | annotation (il, xl) |
|---|---|---|
| 0 | (0, 0) | (orig0, orig1) |
| 1 | (ni-1, 0) | (last0, orig1) |
| 2 | (0, nj-1) | (orig0, last1) |
| 3 | (ni-1, nj-1) | (last0, last1) |

with `last0 = orig0 + inc0*(ni-1)`, `last1 = orig1 + inc1*(nj-1)` (orig/inc as f32 widened to f64).
`indexcorners` and `annotcorners` are exactly these tables.

**Writing** (OpenZGY, gdef = FourPoint):
```
gpx     = (c0.x, c1.x, c2.x, c3.x)      # user corners, in API order, f64
gpy     = (c0.y, c1.y, c2.y, c3.y)
gpiline = (orig0, last0, orig0, last0)  # f32
gpxline = (orig1, orig1, last1, last1)  # f32
```

**Reading** (treat every file as ThreePoint; ignore the 4th control point):
```
no_world = isclose(gpx[0],gpx[1]) && isclose(gpy[0],gpy[1])          # Python math.isclose, rel_tol 1e-9
no_annot = isclose(gpiline[0],gpiline[1]) && isclose(gpxline[0],gpxline[1])
if no_annot && !no_world:  corners = [(gpx[n], gpy[n]) for n in 0..4]   # trust raw points
else: corners = affine map of the 4 annotation corners, defined by control points 0,1,2:
   a = (gpiline[0], gpxline[0]); a1 = (gpiline[1],gpxline[1]) - a; a2 = (gpiline[2],gpxline[2]) - a
   w = (gpx[0], gpy[0]);         w1 = (gpx[1],gpy[1]) - w;          w2 = (gpx[2],gpy[2]) - w
   det = a1.x*a2.y - a2.x*a1.y ;  if |det| < 1e-6: corners = None (no world coordinates)
   for each annotation corner q:
      d = q - a
      s = (d.x*a2.y - a2.x*d.y) / det
      t = (a1.x*d.y - d.x*a1.y) / det
      corner = w + s*w1 + t*w2                                # all in f64
```
Consequences [verified]: for a file written as above, corners 0..2 come back unchanged and corner 3 is always
`c1 + c2 - c0` (a parallelogram), whatever the writer passed as `c3`. Example `small-32bit_rotated.zgy`:
stored gpx[3] = -13.435028842544401, returned corners[3].x = -13.435028842544403.
With the default corners ((0,0)×4) the result is all-zero corners. With annotinc = 0 (degenerate) or ni = 1
the affine solve fails; then the raw gpx/gpy are used if they are not degenerate, else `None`.
Coordinate conversion in the API (`indexToWorld`, `annotToWorld`, …) uses the same 3-point affine map
between any two of the three corner tables.

---------------------------------------------------------------------------------------------------

## 3. Lookup tables and histogram

### 3.1 LOD sizes and LUT indexing [verified]

```
lodsizes[0] = ( ceil(ni/bs0), ceil(nj/bs1), ceil(nk/bs2) )         # bricks
while max(lodsizes[-1]) > 1:
    lodsizes.append( tuple((n+1)//2 for n in lodsizes[-1]) )
nlods = len(lodsizes)            # 1 if the whole survey fits in one brick
```
Survey size in **samples** at LOD L: `size_L[d] = ceil(size[d] / 2^L)` (= `(size+2^L-1) >> L`).
`lodsizes[L] == ceil(size_L / bs)` for every L.

Both tables store the **highest LOD first** (LOD nlods-1, one entry), then LOD nlods-2, …, LOD 0 last.
```
brickoffsets[L] = Σ_{l > L} nx_l*ny_l*nz_l          NB = Σ_l nx_l*ny_l*nz_l   (= brickoffsets[0] + entries of LOD 0)
alphaoffsets[L] = Σ_{l > L} nx_l*ny_l                NA = Σ_l nx_l*ny_l
brick LUT index (L,i,j,k) = brickoffsets[L] + i + nx_L*j + nx_L*ny_L*k     # i fastest, k slowest
alpha LUT index (L,i,j)   = alphaoffsets[L] + i + nx_L*j
```
Note: `i` is fastest in the LUT, but `k` is fastest inside a brick (section 4.1).
Example (size 130×70×100): lodsizes = (3,2,2),(2,1,1),(1,1,1); NB = 1+2+12 = 15; NA = 1+2+6 = 9;
LOD 0 entries are indices 3..14; brick (1,0,0) of LOD 0 is index 4, brick (0,0,1) is index 9.

### 3.2 Brick LUT entry encoding (u64)

v1: each entry is stored as two u32 LE words, **high word first**: `value = (w0 << 32) | w1`
(equivalently: read u64 LE, then swap the two 32-bit halves). v2+: plain u64 LE.

Decode with `tag = value >> 56`:

| Condition (tested in this order) | Status | Meaning |
|---|---|---|
| `value == 0` | Missing | Never written. Read as the default value (4.4). |
| `value == 1` | Constant | All samples = storage value 0 (v1 form). |
| `tag == 0x80` | Constant | All samples = constant stored in the **low bytes**: interpret the u64's little-endian bytes 0..itemsize-1 as the storage type (int8: byte 0; int16: bytes 0–1; float32: bytes 0–3, IEEE bits). Writer sets the other bits to 0. `0x8000000000000000` = constant storage 0. |
| `tag == 0xC0` | Compressed (v4) | File offset = `value & 0x00FFFFFFFFFFFFFF`. Size: see below. |
| `value & (1<<63)` (other tags) | — | Error "unknown brick type". |
| otherwise | Normal | `value` is the file offset of an uncompressed brick of exactly `BB` bytes. |

Examples [verified]: `0x0000000000100000` normal brick at 1 MiB; `0x80000000000002fc` constant int16 764;
`0xc0000000001d6ef0` compressed brick at 0x1d6ef0.

**Compressed brick size** (the size is not stored). Build a list of the start offsets of all brick LUT entries,
where Missing/Constant/unknown tags count as offset 0 and Compressed entries are masked. Sort by offset.
End of entry = start offset of the next entry in sorted order; the last real entry ends at EOF.
Then `size = max(0, min(end, EOF, start + BB) - start)`. The ZFP stream is self-delimiting, so trailing extra bytes are harmless.
Alpha tiles are not included in this calculation.

C++ reader checks (the file fails to open if they are not met): the largest real start offset must be `< EOF`
("file truncated"); two non-zero entries must not have the same start offset ("bricks overlap").
Python reader: a Normal brick must be fully inside the file (`len == BB`), else error.

### 3.3 HistHeader

v2/v3/v4 (2064 bytes, right after the StringList):

| Off | Type | Field | Meaning |
|---|---|---|---|
| 0 | `i64` | cnt | Σ bins (writer). |
| 8 | `f32` | min | **Centre** value of bin 0 (float domain). |
| 12 | `f32` | max | **Centre** value of bin 255. |
| 16 | `i64[256]` | bins | Counts. |

Bin width `w = (max-min)/255`. Bin n covers `[min + (n-0.5)w, min + (n+0.5)w)`; bin 255 also includes its upper edge.

v1 (1032 bytes at `histoff`): `f32 a @0`, `f32 b @4`, `u32 bins[256] @8`; `cnt = Σ bins`.
Both reference implementations name `a` = "max" and `b` = "min" and use them as `codingrange = (b, a)`.
(The field comment says "a = centre of first bin", which conflicts with the name. No v1 test file was available. See open questions.)

### 3.4 Alpha lookup table

Same entry encoding as the brick LUT (v1 words swapped), indexed `(L, i, j)`. An alpha tile is
`bs0*bs1` bytes (u8 per trace; dead-trace flag). **OpenZGY never reads alpha tiles and always writes all
entries = 0.** Petrel files contain `0x8000000000000001` (constant 1). Readers: ignore. Writers: write zeros.

---------------------------------------------------------------------------------------------------

## 4. Brick data

### 4.1 In-brick memory order [verified]

A brick is a C-order array `brick[i][j][k]` with shape `bricksize` (64,64,64): **k (vertical) is fastest, i slowest.**
```
byte_offset_in_brick(i,j,k) = ((i*bs1 + j)*bs2 + k) * itemsize          # local i,j,k in 0..63
global sample (I,J,K) at LOD L → brick (I/bs0, J/bs1, K/bs2), local (I%bs0, J%bs1, K%bs2)
```
Samples are LE int8 / int16 / float32 (`itemsize` 1/2/4). Verified on `small-32bit.zgy` (values ≈ 1 + i + 0.01 j + 1e-5 k):
brick[1][0][0] = 2.2, brick[0][1][0] = 1.21, brick[0][0][1] = 1.2000093.

**v1 only (sub-tiling):** a normal v1 brick stores traces in 8×8 tiles. File sample index
`f = (((ti*8 + tj)*8 + si)*8 + sj)*64 + k` holds the sample at `i = ti*8+si`, `j = tj*8+sj` (ti,tj,si,sj ∈ 0..7).
This is the same as swapping bit fields `si` and `tj` of the C-order index, so the permutation is its own inverse.

### 4.2 Edge bricks and padding

Every brick has the full `bricksize` shape in the file, even at the survey edge. Readers must ignore samples
outside `size_L`. Content of the padding area (informative; readers must not rely on it):

* OpenZGY writer, per brick and per dimension d in order 0,1,2: first set samples `[used_d, 64)` to the
  default storage value (4.4); then, again per d = 0,1,2, copy the last valid plane `used_d-1` into
  `[used_d, min(roundup4(used_d), 64))`. `used_d = clamp(size_L[d] - brickpos_d*64, 0, 64)`.
  Numpy form: `data[used0:end0,:,:] = data[used0-1:used0,:,:]` etc. Example `small-32bit_rotated.zgy`:
  k = 50, 51 repeat k = 49; k ≥ 52 are 0.0.
* Petrel files: NaN padding for float32, 0 for int types.

### 4.3 Storage ⇄ float conversion (int8, int16)

Let `(lo, hi) = safe_codingrange` (f32 values widened to f64), `imin, imax` the storage type limits
(int8 −128..127, int16 −32768..32767).
```
a = (hi - lo) / (imax - imin)          # slope, f64
b = lo - a * imin                      # intercept, f64    → storage imin ↦ lo, imax ↦ hi
float32 file: a = 1, b = 0 (no conversion; codingrange is ignored)
```
**Read:** `y = a*x + b`. Python does this in float32: `y = f32(f32(x)*f32(a)) + f32(b)` (numpy array ops).
C++ uses f64 `slope, intercept` then casts. Results differ by ≤ 1 ULP; either is acceptable.

**Write (float → storage):**
```
t = (f32(v) - f32(b)) * f32(1/a)        # Python: float32 ops
t = clamp(t, imin, imax)
s = round_half_to_even(t)  → storage type              # Python np.rint
```
C++ (`RoundAndClip`) rounds half away from zero. NaN input is undefined behaviour; a writer should map
NaN to the default storage value. Example [verified]: codingrange (−300, 300) int16 → a = 0.009155413,
b = 0.0045776367; value 7.0 → 764.07 → 764 (`0x2fc`).

A caller may also write storage values directly (no scaling); then the buffer type must match the file type.

### 4.4 Missing bricks and the default value

* Float file: default = 0.0.
* Int file: `defaultstorage = clamp(rint((0 - b)/a), imin, imax)`; returned float = `a*defaultstorage + b`
  (the representable value closest to 0). Example int8 with range (−300, 300): defaultstorage = −1.
* A Missing brick (`0`) reads as `defaultstorage` in every sample. Constant `1`/`0x80..00` reads as storage 0
  (not necessarily float 0 for int files).

### 4.5 Constant bricks

Writer rule (OpenZGY): when a brick is written for the first time and all samples **inside the survey** have the
same value (NaN == NaN counts as equal), store no data; set the LUT entry to `(1<<63) | raw_bits(value)`.
This applies to every LOD and also in v4 files. An all-constant file has no brick data at all
(example: 130×70×100 int16 constant 7.0 → file is 524 288 bytes = header + padding only [verified]).

---------------------------------------------------------------------------------------------------

## 5. LOD pyramid

### 5.1 Sizes and order

`nlods` and `size_L` as in 3.1. LOD L sample `(I,J,K)` is made from LOD L-1 samples `(2I..2I+1, 2J..2J+1, 2K..2K+1)`.

Physical order in an OpenZGY/Python file [verified with `f32.zgy`]:
1. header + padding;
2. LOD 0 bricks in the order the application wrote them. Each write call emits its bricks with
   i outermost, then j, then k innermost (opposite to LUT order);
3. LOD ≥ 1 bricks, produced during finalize (5.3), lowest LOD first within each recursion step;
   the single top brick (LOD nlods-1) is written last.

Example (130×70×100 float, one whole-volume write): LOD0 (0,0,0)@0x100000, (0,0,1)@0x200000,
(0,1,0)@0x300000 … (2,1,1)@0xC00000; LOD1 (0,0,0)@0xD00000, (1,0,0)@0xE00000; LOD2 @0xF00000.
Brick LUT = `f00000 d00000 e00000 100000 500000 900000 300000 700000 b00000 200000 600000 a00000 400000 800000 c00000`.
Readers must not depend on the physical order.

### 5.2 Are LOD > 0 bricks required?

* **OpenZGY/Python reader:** no. Missing LOD bricks read as the default value; `nlods` is still computed from `size`.
* **OpenZGY/C++ reader:** no. If LUT entry 0 (the top-LOD brick) is Missing and the file is not all-constant,
  the file is "not finalized" and the API reports `nlods = 1`.
* **Old ZGY-Public library (used by Petrel before OpenZGY):** cannot handle files without LOD data.
  OpenZGY/C++ therefore marks such files as **v4** so that the old reader rejects them.
  → For Petrel compatibility write **all LODs**, uncompressed, **version 3**. (Petrel itself was not tested.)
* Files with `nlods == 1` (survey ≤ one brick) have no LOD data and are always complete.

### 5.3 OpenZGY/Python finalize algorithm (GenLodC, "plan C") — exact

Finalize runs once, inside `close()`, and only if at least one `write()`/`writeconst()` happened.
It is a **separate pass after all writes**: it reads LOD 0 back **from the file** and makes every LOD ≥ 1 brick
from that data. Statistics and histogram are accumulated in the same pass (section 6).

Terms: a **column block** at LOD L is a region of `128 × 128 × size_L[2]` samples (2×2 bricks in i,j, the
full trace in k), at sample position `(128*ri, 128*rj, 0)`, clipped to `size_L`.
```
calculate(ri=0, rj=0, L=nlods-1)                      # depth-first recursion; one call for the whole file
def calculate(ri, rj, L):                             # returns the block decimated to LOD L+1, or None
    S = size_L                                        # survey size in samples at LOD L
    if 128*ri >= S[0] or 128*rj >= S[1]: return None  # block fully outside the survey: "missing child"
    shape = (min(128, S[0]-128*ri), min(128, S[1]-128*rj), S[2])   # never includes samples outside the survey
    if L == 0:
        data = read LOD-0 samples of this block from the file (storage values for int files, float32 for float
               files). Missing bricks give the default storage value (4.4); compressed bricks are decoded.
               If every brick in the block is Constant/Missing with one common value → a constant block.
        accumulate statistics and histogram with data (section 6)
    else:
        q = [calculate(2ri+0, 2rj+0, L-1), calculate(2ri+0, 2rj+1, L-1),      # order: (0,0) (0,1) (1,0) (1,1)
             calculate(2ri+1, 2rj+0, L-1), calculate(2ri+1, 2rj+1, L-1)]      # j before i
        data = paste: q00 at [0,0], q01 at [0, q00.nj], q10 at [q00.ni, 0], q11 at [q00.ni, q00.nj]
               None children are skipped (they lie outside the survey; data shape = shape above).
               If all non-None children are constants with the same value → constant block.
               Otherwise a dense array; a constant child fills its part with its value.
        write data to LOD L at (128ri, 128rj, 0) per 64³ brick: constant test (4.5), padding (4.2),
               optional lodcompressor (7)
    if L == nlods-1: return None
    if data is constant v: return constant v with shape ceil(shape/2)            # no algorithm is run
    pad: for each dim with odd length append one copy of the last plane (numpy mode='edge')
    return WeightedAverage(data, H_now)            # H_now = histogram accumulated SO FAR (see 5.3.3)
```
Facts used by a parallel (octree) implementation:

* **Locality.** WeightedAverage uses only the 2×2×2 group of each output sample. A LOD L+1 brick
  `(bi,bj,bk)` depends only on the 8 LOD L bricks `(2bi+a, 2bj+b, 2bk+c)`, a,b,c ∈ {0,1}. The 128-column
  grouping only controls *which histogram* is used (5.3.3), not which samples are combined.
* **Values outside the survey are never used** for samples inside the survey. Only the in-survey samples and,
  for an odd `size_L[d]`, one copy of the last in-survey sample (edge replication) enter the computation.
  OpenZGY's stored padding (4.2: replicate the last plane up to a multiple of 4, then the default value) puts
  exactly that copy at index `size_L[d]` inside the brick. So decimating **the stored, padded child bricks**
  gives bit-identical results for every in-survey output sample [verified: LOD 1 of float32 and int8 surveys
  100×70×90 and 101×71×91]. An octree writer must pad each brick per 4.2 *before* it decimates it.
* **Missing children** (a child brick index ≥ `lodsizes[L]`, i.e. fully outside the LOD L survey) contribute
  only to LOD L+1 samples that are outside the LOD L+1 survey: if `(2b+1)*64 ≥ size_L` then
  `b*64+32 ≥ ceil(size_L/2) = size_{L+1}`. Fill them with anything (e.g. the default value); the writer
  overwrites that area with padding (4.2) before it stores the brick.
* **Missing bricks inside the survey** (never written) are read as the default storage value and take part
  in decimation, statistics and histogram as ordinary samples.

#### 5.3.1 WeightedAverage (Python `_decimate_WeightedAverage`, exact)
Input: block `x` with even shape, in the storage domain (int8/int16 storage values, or float32);
histogram `H[0..255]` with bin centres `hmin..hmax` in the **same domain** (int files: `hmin = imin, hmax = imax`,
i.e. not scaled; float files: 6.2). Default value `dv = 0`.
```
factor = 255.0 / (hmax - hmin)          # f64
offset = -hmin * factor
for every input sample v (as f64):
    if float file and v is NaN/±Inf:  v = 0, wt = 0   (marked "ugly")
    else: bin = clamp(rint(v*factor + offset), 0, 255)         # rint = round half to even
          wt  = 1.0 / max(H[bin], 1)                           # f64
for every output sample (I,J,K):
    G   = the 8 inputs x[2I+a, 2J+b, 2K+c], a,b,c ∈ {0,1}
    num = Σ_G v*wt ;  den = Σ_G wt          # f64, tree order, see below
    if float file and den == 0: num = dv, den = 1
    r = num / den
    float file: out = (f32) r                       # round to nearest
    int file:   out = (int) rint(clamp(r, imin, imax))
```
Summation order (numpy `nansum` over 8 contiguous values uses this tree; measured: identical to numpy for
100 % of 200 000 random rows, a left-to-right sum matched only 57 %): with
`g0..g7` = the 8 terms for `(a,b,c)` = 000, 001, 010, 011, 100, 101, 110, 111,
`Σ = ((g0+g1)+(g2+g3)) + ((g4+g5)+(g6+g7))`. After the cast to f32/int, a different order rarely changes the
result. If `Σ H == 0` Python raises an error. During finalize this happens only if every LOD-0 sample read so far
is non-finite or outside the histogram range (e.g. a block of never-written bricks in a float file whose
range does not contain 0).

Example int8: `hmin=-128, hmax=127` → `factor = 1, offset = 128`, so `bin = v + 128` and `wt = 1/max(H[v+128],1)`.

#### 5.3.2 Default algorithm per level
Default list = `[LowPass, WeightedAverage]`. Python picks `list[min(L_out, len-1)]` with `L_out ≥ 1` → always
index 1 → **WeightedAverage for every LOD** (LowPass is never used by default) [verified bit-exact, all LODs].
`ZgyWriter.finalize(decimation=[...])` can override the list (same indexing: entry 0 is never used).
OpenZGY/C++ picks `list[min(L_out-1, len-1)]` → **LowPass for LOD 1, WeightedAverage for LOD ≥ 2** (5.3.5).

#### 5.3.3 Which histogram WeightedAverage uses (Python) — "running" histogram
`H_now` is the histogram object that statistics accumulation fills (6.2), **at the moment of the decimation**.
Because the recursion is depth-first, LOD 0 column blocks are read in a Morton (Z-curve) order, and a
LOD L block is decimated directly after the last LOD 0 block inside its footprint was read. So:

```
morton(i, j) = Σ_b ( bit_b(i) << (2b+1) ) | ( bit_b(j) << 2b )       # i bit is the more significant one
h0[m]        = 256-bin histogram (range 6.2) of LOD-0 column block (ri,rj) with morton(ri,rj) = m
               (blocks outside the survey do not exist)
H used to decimate LOD-L column block (ri, rj) into LOD L+1
             = Σ h0[m]  over all existing m < (morton(ri, rj) + 1) * 4^L
```
This is computable in parallel: build all `h0` first (the range is known before finalize; 6.2), then take
prefix sums. [verified: this rule reproduces every LOD brick bit-exact for float32 300×300×40 (nlods 4) and
int8 300×520×40 (nlods 5).] With the **full** histogram instead, 111 995 of 113 750 LOD-1 samples of a
130×70×100 float32 test differ (max |Δ| = 8.3 for data std 100.9). Both results are valid ZGY files; only
bit-exact reproduction of OpenZGY/Python needs the running histogram.

The output LOD L+1 brick column `(bi, bj)` comes from LOD-L column block `(ri, rj) = (bi, bj)` (a 128×128 block
at LOD L becomes a 64×64 block at LOD L+1).

#### 5.3.4 LowPass (Python `_decimate_LowPass`, not used by default)
```
c = [0.4672808624706246, 0.1321538713635014, -0.1101237230689921, -0.07241458842975843, 0.08310357766462455]
    (= the 10-tap filter [0.07996591908598821, -0.06968050331585399, -0.10596589191287473,
       0.12716426995479813, 0.4496382067876111, mirror...] × 1.0392374478340252; Σ = 1)
s = x[0::2, 0::2, :] as float32          # horizontal: plain decimation, take even i and even j
per trace (length 2N, even after edge padding):
    reflect index: s[-q] = s[q], s[2N-1+q] = s[2N-1-q]   (numpy mode='reflect', 5 samples each end)
    out[t] = Σ_{n=0..4} c[n] * ( s[2t+n] + s[2t-1-n] )    for t = 0..N-1, computed in f64
result = out cast to the storage type (float: round to f32; int: numpy truncation, no clipping)
```
[verified bit-exact against `_decimate_LowPass` on random float32 data]. NaN propagates.

#### 5.3.5 OpenZGY/C++ differences (informative)
* C++ is brick-based (an octree): it reads the 8 child bricks (full 64³, including stored padding) and decimates
  **each child brick separately** into one octant of the output brick. If all 8 children are constants with
  the same value, the output is that constant.
* C++ LowPass (`LodSampling::downSample1D`) works on each 64-sample trace segment of one child brick
  (`src[0..2N-1]`, 2N = 64, output N = 32), all in f64, `a = c` above:
  ```
  out[0]   = Σ_n a[n]*(s[n]   + s[n+1])
  out[1]   = a0(s2+s3) + a1(s1+s4) + a2(s0+s5) + a3(s1+s6) + a4(s2+s7)
  out[t]   = Σ_n a[n]*(s[2t-n] + s[2t+1+n])            2 ≤ t < N-2
  out[N-2] = a0(s[e-3]+s[e-2]) + a1(s[e-4]+s[e-1]) + a2(s[e-5]+s[e]) + a3(s[e-6]+s[e-1]) + a4(s[e-7]+s[e-2])
  out[N-1] = Σ_n a[n]*(s[e-1-n] + s[e-n])              e = 2N-1
  non-finite out[t] → mean(s[2t], s[2t+1]) (if that is non-finite: s[2t+1], then s[2t])
  int result: round and clip to the storage type
  ```
  Horizontal: `x[2I, 2J, :]`. If the input has fewer than 5 samples in k, C++ uses plain decimation.
* C++ WeightedAverage: weights `hsum/freq` (`hsum = max(1, ΣH)`), samples outside the histogram range get
  frequency 1, result clamped to `[hmin, hmax]`, int result truncated. Its histogram is the incrementally
  tracked LOD-0 histogram (6.3), i.e. normally complete when finalize runs.

#### 5.3.6 Constant LOD bricks (answer: yes)
LOD ≥ 1 bricks go through the same brick writer as LOD 0 (4.5). A brick is stored as a **Constant LUT entry**
(`0x80…` + value bits) when either the whole block was constant (constant propagation above) or the decimated
array happens to have the same value in every in-survey sample (NaN counts as equal to NaN).
[verified: 256×64×64 float32 with i < 128 constant 5.0 → LOD-1 brick (0,0,0) LUT = `0x8000000040a00000`;
an all-constant file has only constant entries in every LOD.] Constant bricks are never compressed.
For 8 equal inputs v, WeightedAverage returns `fl(fl(v*w)*8 / (8w))`; the f64 error is far below half an
f32/int step, so the cast gives v exactly. A short-cut for constant inputs is therefore only a speed-up.

#### 5.3.7 Compressed files (answer: LODs come from the decoded LOD 0)
LOD 0 is read back from the file, so in a ZFP file LOD 1 is computed from the **decompressed (lossy) LOD 0**,
not from the data the application passed to `write()` [verified: LOD 1 of a ZFP snr=20 file equals
WeightedAverage(decoded LOD 0) bit-exact and differs from WeightedAverage(original)]. Higher LODs are computed
from the **in-memory** LOD L result *before* it is compressed with the `lodcompressor` (Python passes the
array on; it does not read LOD ≥ 1 back). OpenZGY/C++ reads every input level back from the file (decoded).
LOD bricks are compressed with `lodcompressor` (default = the LOD-0 compressor); a compressor that returns
nothing stores the brick uncompressed.

### 5.4 Recommended LOD implementation for a Rust writer
1. After all LOD-0 writes: pass A (parallel over LOD-0 column blocks): read each block back as stored
   (decode ZFP), accumulate per-block statistics and histogram `h0` (6). Int files can instead count each
   LOD-0 brick when it is stored (the histogram range is fixed, 6.2) and read back only blocks with a brick
   stored twice; zgyfast does this.
2. Bit-exact OpenZGY/Python: per output column use the Morton prefix histogram (5.3.3).
   Simpler and equally valid: use the full histogram `Σ h0` for every level.
3. Octree pass per level L = 0 .. nlods-2 (parallel over output bricks): for each LOD L+1 brick take its
   8 children (padded per 4.2; children outside the survey = default value); if all are constant with one
   value → Constant entry; else WeightedAverage (5.3.1) → constant test (4.5) → pad (4.2) → store.
   zgyfast makes LOD 1 one row of brick columns at a time from LOD-0 columns read in large joined reads,
   and keeps one row of decimated columns per higher LOD; on a network file system large sequential reads
   are much faster than one read per brick (measured on BeeGFS: 16 MiB 1.1 GB/s, random 256 KiB 39 MB/s).
4. Statistics and histogram never use LOD ≥ 1 data.

### 5.5 Physical order of LOD bricks written by Python (informative)
The order of `write` calls in 5.3 is: for each column block (in recursion post-order) its 64³ bricks with
i outermost, then j, then k. Readers must not depend on it.

---------------------------------------------------------------------------------------------------

## 6. Statistics and histogram written on close

**When:** computed **during finalize**, from the LOD-0 data **read back from the file** (5.3, pass at `close()`),
not during `write()`. Consequences:
* **Overwrites:** only the final content counts (the last write to a sample wins; earlier values are not
  in the statistics or bins). [verified: write 100.0 everywhere, then overwrite with U(−1,1) → scnt 262 144,
  smin −0.99999, smax 0.99998.] But the histogram **range** (6.2) uses every value ever written, so it can be
  wider than the final data [same test: histogram range (−0.99999, 100.0)].
* **Never-written bricks inside the survey** count as the default value (float 0.0) in the statistics; in the
  histogram they count only if 0 is inside the histogram range [verified: half-written 128×64×64 file:
  scnt 524 288 and smin 0.0, histogram cnt 262 144].
* **Quantisation / compression:** int files are measured on storage values; ZFP files on decoded values
  [verified: `zfp.zgy` statistics min −443.47 vs written min −441.91]. Decoded values outside the histogram range
  (taken from the original data) are dropped from the histogram but kept in the statistics.
* **Samples outside the survey (padding) are never counted.** Statistics and histogram use LOD 0 only.

Order of accumulation: LOD-0 column blocks in Morton order (5.3.3); within a block numpy sums
(pairwise). Only the last bits of `ssum/sssq` depend on this order. zgyfast uses compensated summation, so its
`ssum/sssq` are within a few ulp of the exact sums [measured: 1.16e9 samples, exact sssq 7781035236617659,
OpenZGY/Python +4, plain sequential f64 sum +13783].

### 6.1 Statistics (InfoHeader scnt, ssum, sssq, smin, smax)
```
valid = finite samples (all samples for int types)
cnt = count(valid);  sum = Σ x (f64);  ssq = Σ x² (f64);  min = min x;  max = max x
constant region of n samples with value v: cnt += n, sum += n*v, ssq += n*v²  (only if v is finite)
no valid samples: cnt=0, sum=0, ssq=0, min=1, max=-1
scale to float (a,b from 4.3; float file a=1,b=0):
    ssq' = cnt*b² + 2*a*b*sum + a²*ssq ;  sum' = cnt*b + a*sum ;  min' = b + a*min ;  max' = b + a*max
```
`smin/smax` are stored as f32. Float file: then `file_codingrange = (smin, smax)` if `smin <= smax`, else `(-1, 1)`.
If finalize never ran (nothing written): scnt=0, ssum=0, sssq=0, smin=smax=0, histogram all zero.

### 6.2 Histogram (256 bins)
The range (bin centres `hmin..hmax`) is fixed **before** accumulation starts and never changes:
* int8/int16: `(imin, imax)` of the storage type (the data is not inspected). After accumulation it is scaled
  for the header: `hmin' = a*imin + b = lo`, `hmax' = a*imax + b = hi` (= codingrange). For int8 each bin is exactly
  one storage value; for int16 each bin covers 257 storage values (`bin = floor((x + 32896.5)/257)`).
* float32: `(rmin, rmax)` = running min/max over **all finite values passed to LOD-0 `write()`/`writeconst()`
  calls during the session**, before compression, including overwritten values. For a write that is not
  brick-aligned, the whole brick-aligned read/modify/write buffer is included (existing file content, default
  values of never-written bricks, and 0 for samples outside the survey). Special cases: nothing finite → (−128, 127);
  `rmin == rmax = v` → `(0, v)` if v > 0, `(v, 0)` if v < 0, (−128, 127) if v == 0.
  Implementation: update `rmin/rmax` inside the Rust `write()`; read them at finalize.

Binning (numpy `histogram`, bins=256, range `(hmin - w/2, hmax + w/2)`, `w=(hmax-hmin)/255`):
`bin = floor((x - (hmin - w/2)) / w)`; `x == upper edge` → 255; values outside the range,
NaN and ±Inf are **not counted**. Constant regions add `n` to one bin. `cnt = Σ bins` (can be < scnt).
Float edge values are computed in f32 by numpy; tiny differences at exact bin edges are acceptable.
The same bins (in the storage domain, unscaled) are `H` for WeightedAverage (5.3.1).

### 6.3 OpenZGY/C++ difference (informative)
C++ tracks statistics and histogram **incrementally inside `write()`**: for each touched brick it subtracts the
old content and adds the new content (storage domain), with a histogram builder that can widen its range.
The result after finalize describes the final content, like Python, but range and bin boundaries can differ.

---------------------------------------------------------------------------------------------------

## 7. Compressed bricks (v4, ZFP)

* **Detection:** brick LUT tag `0xC0` (3.2). The payload starts with bytes `7A 66 70` (`"zfp"`), then the ZFP codec
  version byte (`05` for zfp 0.5.x/1.0.x). A reader can confirm the magic and must otherwise fail.
* **Payload** = `zfp_write_header(ZFP_HEADER_FULL)` + `zfp_compress()` output, exactly as
  `zfpy.compress_numpy(arr)` produces for a C-contiguous `float32[64][64][64]`:
  32-bit magic, 52-bit metadata (type float, 3-D, nx = bs2 (k, fastest), ny = bs1, nz = bs0 (i)), then the mode
  (12 or 64 bits), then the stream (padded to a 64-bit word). Bits are LSB-first in 64-bit LE words.
  Example [verified]: `7a 66 70 05 fa 03 f0 03 f0 03 90 80 …` → type bits `10` (float), dims bits `10` (3-D),
  nx-1 = ny-1 = nz-1 = 63.
* **Decode:** `zfp_read_header(FULL)`; require type float, 3 dims, sizes = bricksize (k,j,i); `zfp_decompress`
  into `float32[64][64][64]` (same C order as 4.1). Use the zfp C library (e.g. `zfp-sys` crate) — do not reimplement.
* **dtype rules:** OpenZGY/Python refuses compression unless the file datatype is float32. The compressor always
  works on float32; decompressed data is float32 (no codingrange scaling is needed for float files).
* **Encoder parameter (snr → precision):**
  ```
  if 10 <= snr <= 70 and all samples finite:  precision = (int(snr) + 23) // 5      # zfp fixed-precision mode
      (snr 30 → precision 10; snr 70 → 18)
  else: precision = 0 (skip lossy)
  1. if precision > 0: c = zfp(precision);  accept if len(c) <= 0.9*BB   (C++: < 0.9*BB)
  2. else/fallback: c = zfp lossless (Python: zfpy reversible mode; C++: default stream = max precision);
     accept if len(c) <= 0.9*BB
  3. else store the brick uncompressed (Normal entry, raw float32, still in the v4 file)
  ```
  `snr <= 0` → no compressor (file is v3).
* The input to the compressor is the full padded brick (4.2). All-constant bricks are stored as Constant, not compressed.
* **Placement:** compressed bricks are appended back-to-back at EOF, no alignment. The header is still padded to `BB`.
  Uncompressed fallback bricks: Python appends them unaligned; C++ aligns them to a multiple of `BB`.
* LOD bricks use the `lodcompressor` (defaults to the same compressor).
* Compressed files may not be updated after a brick is written (OpenZGY update mode "Constant").

---------------------------------------------------------------------------------------------------

## 8. Writer: what OpenZGY writes, in what order

### 8.1 Sequence (OpenZGY/Python, local file)

1. **Create:** validate (size ≥ 1 in each dim; bricksize power of 2 ≥ 4; int types need finite `datarange` with lo < hi;
   float ignores `datarange`). Build headers with empty histogram/statistics and all-zero LUTs. Write
   `FH + OH + IH + SL + HH + ALUT + BLUT + zero padding to a multiple of BB` at offset 0.
2. **write()/writeconst():** for each touched LOD-0 brick: convert to storage (4.3); constant → LUT only (4.5);
   else pad (4.2), optionally compress (7), append at EOF, set LUT entry. (Unaligned writes do read/modify/write.)
3. **close() → finalize()** (only if something was written): 5.3 generates LOD ≥ 1 bricks (appended at EOF),
   statistics and histogram (6).
4. **close() → flush headers:** recompute `slbufsize`, codingrange (float), and write the complete header block
   (same size, same padding) again at offset 0. There is no trailing padding after the last brick.

### 8.2 Header defaults written by OpenZGY

| Field | Value |
|---|---|
| magic / version | `VBS\0`; 3, or 4 if a compressor was given |
| OffsetHeader byte | 0 |
| bricksize | (64,64,64) |
| datatype, srctype | user datatype (float32 = 6 via pyzgy SeismicWriter) |
| file_codingrange | int: user `datarange`; float: (smin,smax) or (-1,1) |
| dataid, verid | random 16 bytes with `b[7] = (b[7] & 0x0F) | 0x40`, `b[8] = (b[8] & 0x3F) | 0x80` |
| previd | 16 zero bytes |
| orig / inc | (annotstart0, annotstart1, zstart) / (annotinc0, annotinc1, zinc) |
| curorig / cursize | (0,0,0) / size |
| srvorig / srvsize | orig / size·inc |
| gdef / gazim / gbinsz | 3 / (0,0) / (0,0) |
| gpiline, gpxline, gpx, gpy | section 2.4 |
| hdim, vdim | from API: length→1, arcangle→2, unknown→0; vertical time→2 (TWT), length→1 |
| hunitfactor, vunitfactor | user value, 0/None → 1.0 |
| strings | srcname "", srcdesc "", hprjsys "", hunitname, vunitname (default "") |
| statistics, histogram | section 6 |
| alpha LUT | all 0 |
| timestamps, hashes | none exist |

### 8.3 GUID display format
`verid` string = bytes `3 2 1 0 - 5 4 - 7 6 - 8 9 - 10 11 12 13 14 15` in lowercase hex
(first three groups byte-swapped as u32/u16/u16). Example: `small-32bit.zgy` verid bytes `e2 f9 0b 12 35 cf 29 42 b3 f5 …`
→ `120bf9e2-cf35-4229-b3f5-d69ed74b6c9a` [verified].

### 8.4 Minimum file that OpenZGY (Python and C++) can read [verified with an independent Python writer + `ZgyReader` + `pyzgy.open`]

1. FileHeader `VBS\0`, version 3 (no compression).
2. One zero byte, then a 337-byte InfoHeader with: bricksize (64,64,64), datatype, valid codingrange
   (int: finite, lo < hi), orig/inc/size, gpiline/gpxline/gpx/gpy per 2.4, hunitfactor = vunitfactor = 1,
   `slbufsize = 5`. Other fields may be 0 (write the 8.2 values to be safe).
3. StringList `\0\0\0\0\0`.
4. HistHeader (may be all zero; better: real values).
5. Alpha LUT: NA zero entries. Brick LUT: NB entries; every brick may be Missing/Constant/Normal.
6. Zero padding to a multiple of BB (recommended, not required by readers).
7. Each Normal brick: full `BB` bytes, offset < EOF, no two entries with the same offset.
For Petrel/old ZGY-Public compatibility additionally write all LOD bricks (5.2), real statistics and histogram,
and keep version 3.

---------------------------------------------------------------------------------------------------

## 9. Checklist: fields used by the pyzgy API

`pyzgy.open()` → `SegyioEmulator(SeismicReader)` → `openzgy.api.ZgyReader`.

| pyzgy use | ZgyReader property | Source in file |
|---|---|---|
| `n_ilines, n_xlines, n_samples`, `tracecount` | `size` | IH.size |
| `ilines` = `arange(int(orig0), int(orig0+ni*inc0), int(inc0))`; `xlines` likewise | `annotstart`, `annotinc` | IH.orig[0:2], IH.inc[0:2] |
| `samples` = `arange(zstart, zstart+nk*zinc, zinc)`; header sample interval = `int(zinc*1000)` | `zstart`, `zinc` | IH.orig[2], IH.inc[2] |
| `corners`, `gen_cdp_x/y`, trace headers (CDP_X/Y ×100, scalar −100) | `corners` | gpiline/gpxline/gpx/gpy (2.4) |
| `read_*` (float32 data, 64-aligned chunks, `zeroed_data=True`) | `read(start, buf, lod=0)` | brick LUT + bricks + codingrange (4) |
| xarray: datatype, `coord_scalar` | `meta["datatype"]`, `hunitfactor` | IH.datatype, IH.hunitfactor |
| ZgyReader open also needs | — | FH, OH, full IH, StringList (≥5 strings), HistHeader, both LUTs readable |
| Other API properties | `datarange, zunitdim/hunitdim, zunitname/hunitname, zunitfactor/hunitfactor, bricksize, brickcount, nlods, verid, statistics, histogram, indexcorners, annotcorners` | 2.1, 3.3, 6 |

`pyzgy.SeismicWriter(filename, size, zstart, zinc, annotstart, annotinc, corners=None)` →
`ZgyWriter(datatype=float, size, zstart, zinc, annotstart, annotinc, corners or ((0,0)×4))`, units unknown,
factors 1, names "". `write_subvolume(data, il, xl, z)` → `write((il,xl,z), float32 data)`; `close()` → finalize (5.3, 6)
and header flush (8.1). Output: v3 float32 file.

---------------------------------------------------------------------------------------------------

## 10. Worked example: `small-32bit.zgy` and `small-8bit.zgy` (written by Petrel) [verified]

File sizes 2 097 152 and 524 288 bytes. Both: version 3, size 5×5×50, one brick, nlods = 1, NA = NB = 1.

```
small-8bit.zgy
00000000: 5642 5300 0300 0000 0040 0000 0040 0000  VBS......@...@..   magic, version=3, OH byte=00, bricksize 64,
00000010: 0040 0000 0000 9899 993f 18b2 a740 396b  .@.......?...@9k   ..64, datatype=00 (int8) @0x15, codingrange @0x16
00000150: 0000 0000 f03f 2700 0000 5065 7472 656c  .....?'...Petrel   vunitfactor=1.0, slbufsize=0x27 @0x156, strings @0x15a
00000180: 00e2 0400 0000 0000 0098 9999 3f18 b2a7  ................   hist cnt=1250 @0x181, min @0x189, max @0x18d
00000990: 0001 0000 0000 0000 8000 0004 0000 0000  ................   alpha LUT @0x991 = 0x8000000000000001,
                                                                       brick LUT @0x999 = 0x0000000000040000
```

| Field (abs offset) | small-32bit.zgy | small-8bit.zgy |
|---|---|---|
| magic, version (0) | `VBS\0`, 3 | `VBS\0`, 3 |
| bricksize (9) | (64,64,64) | (64,64,64) |
| datatype (21) | 6 float32 | 0 int8 |
| codingrange (22) | (1.1999998, 5.2404900) | (1.1999998, 5.2404900) → a = 0.015845, b = 3.2281 |
| dataid (30) | `b9c2cffc-319a-4075-b548-ed79a0fb83d0` | `247e6b39-77af-4ce2-b12b-c3d51eb52c88` |
| verid (46) | `120bf9e2-cf35-4229-b3f5-d69ed74b6c9a` | `bdd07b3b-da24-4587-9c89-a0f843b8a640` |
| previd (62) | non-zero (Petrel) | non-zero (Petrel) |
| srctype (78) | 6 | 0 |
| orig (79) | (1.0, 20.0, -0.0) | same |
| inc (91) | (1.0, 1.0, 4.0) | same |
| size (103) | (5, 5, 50) | same |
| curorig / cursize (115/127) | (0,0,0) / (64,64,64) | same |
| scnt (139) | 1250 | 1250 |
| ssum (147) | 4025.305853843689 | 4025.3061056137085 |
| sssq (155) | 15462.720037888274 | 15458.747535103483 |
| smin, smax (163,167) | 1.1999998, 5.2404900 | same |
| srvorig / srvsize (171/183) | (1,20,-0) / (5,5,200) | same |
| gdef (195) | 3 | 3 |
| gpiline (228) | (1, 5, 1, 5) | same |
| gpxline (244) | (20, 20, 24, 24) | same |
| gpx (260) | (0, 100, 0, 100) | same |
| gpy (292) | (0, 0, 100, 100) | same |
| hdim, hunitfactor (324,325) | 0, 1.0 | same |
| vdim, vunitfactor (333,334) | 0, 1.0 | same |
| slbufsize (342) | 39 | 39 |
| strings (346) | "Petrel ZGY", "Petrel Geophysics (BASE)", "", "", "" | same |
| HistHeader (385) | cnt 1250, min 1.1999998, max 5.2404900; non-zero bins 0–3, 63–66, 126–129, 189–192, 252–255 (sum 1250) | identical |
| alpha LUT (2449) | `0x8000000000000001` | same |
| brick LUT (2457) | `0x100000` (normal, 1 MiB) | `0x40000` (normal, 256 KiB) |
| header end / padding | 2465 → padded to 0x100000 | 2465 → padded to 0x40000 |
| brick | float32; brick[0][0][0..2] = 1.1999998, 1.2000093, 1.2000198; padding NaN | int8; brick[0][0][0] = −128 (→ 1.2), brick[4][4][49] = 127 (→ 5.24049), brick[1][0][0] = −65 (→ 2.198); padding 0 |

API values: `corners` = ((0,0),(100,0),(0,100),(100,100)); `annotcorners` = ((1,20),(5,20),(1,24),(5,24));
`indexcorners` = ((0,0),(4,0),(0,4),(4,4)); `datarange` = (1.1999998, 5.24049); units unknown, factors 1.
`small-32bit_rotated.zgy` / `_translated.zgy` were written by OpenZGY (cursize = size, empty strings,
alpha LUT 0, header 2431 bytes, padding edge-replicated then 0.0).

---------------------------------------------------------------------------------------------------

## 11. Open questions / not verified

1. **v1 files**: no test file. Layout comes from both reference implementations (which agree), but the v1
   histogram field names (first f32 = "max") conflict with their comment; arcsec/deg unit factors differ between
   Python and C++.
2. **Petrel behaviour** with files lacking LOD data or with v4 was not tested; the statement in 5.2 comes from
   OpenZGY/C++ comments ("the old reader cannot handle that").
3. **LOD decimation** differs between Python (WeightedAverage everywhere, running histogram) and C++
   (LowPass for LOD 1 per 64-sample brick segment, WeightedAverage above). Readers do not care; exact match with
   either requires porting that implementation.
4. **ZFP lossless mode** differs: Python uses zfp reversible mode, C++ uses the default (max precision) stream.
   Both decode with the standard zfp decoder.
5. **Rounding**: Python rounds half-to-even and computes some conversions in f32; C++ rounds half away from zero in f64.
   Values at exact .5 boundaries can differ by one storage unit.
6. Data types other than int8/int16/float32 (enum 1, 3, 4, 5, 7) are defined but were never seen; treat as unsupported.
7. The C++ incremental histogram builder (range widening, bin mapping) and the C++ finalize call that passes the
   WeightedAverage histogram were not read in full; section 6.3 and the C++ notes in 5.3.5 are summaries.
8. The WeightedAverage summation tree (5.3.1) is numpy's current pairwise-sum behaviour for 8 contiguous values
   (numpy 2.5.5); other numpy versions could differ in rare last-bit cases.
