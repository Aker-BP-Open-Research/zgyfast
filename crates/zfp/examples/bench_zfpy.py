"""zfpy (C) single-thread throughput on the same fixture streams.
Usage: .venv/bin/python examples/bench_zfpy.py <stream.zfp>...
Encode uses the original input (decoded from the matching .rev.zfp)."""
import sys
import time

import zfpy


def rate(nbytes, f):
    f()
    n, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < 1.5:
        f()
        n += 1
    return nbytes * n / (time.perf_counter() - t0) / 1e6


for path in sys.argv[1:]:
    stream = open(path, "rb").read()
    name = path.rsplit("/", 1)[-1]
    base, param = name.split(".")[:2]
    arr = zfpy.decompress_numpy(open(path.replace(name, base + ".rev.zfp"), "rb").read())
    dec = rate(arr.nbytes, lambda: zfpy.decompress_numpy(stream))
    kw = {} if param == "rev" else dict(precision=int(param[1:]))
    enc = rate(arr.nbytes, lambda: zfpy.compress_numpy(arr, **kw))
    print(f"{name:28} ratio {arr.nbytes / len(stream):5.2f}  decode {dec:7.1f} MB/s  encode {enc:7.1f} MB/s")
