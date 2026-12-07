"""Reads over http(s): a ZGY file split into blobs, served with range requests, reads the
same as the local file."""

import http.server
import os
import sys
import threading

import numpy as np
import pytest
import zgyfast

DATA = os.path.join(os.path.dirname(__file__), "data", "small-32bit.zgy")


class RangeHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"  # keep-alive, as Azure
    blobs = {}

    def do_HEAD(self):
        body = self.blobs[self.path.split("?")[0]]
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()

    def do_GET(self):
        body = self.blobs[self.path.split("?")[0]]
        a, b = self.headers["Range"].removeprefix("bytes=").split("-")
        a, b = int(a), min(int(b), len(body) - 1)
        self.send_response(206)
        self.send_header("Content-Range", f"bytes {a}-{b}/{len(body)}")
        self.send_header("Content-Length", str(b - a + 1))
        self.end_headers()
        self.wfile.write(body[a : b + 1])

    def log_message(self, *args):
        pass


@pytest.fixture(scope="module")
def urls():
    data = open(DATA, "rb").read()
    cut = [0, 5000, 70000, len(data)]  # blob 0 is smaller than the header part; uneven blobs
    RangeHandler.blobs = {f"/ds/{i}": data[cut[i] : cut[i + 1]] for i in range(len(cut) - 1)}
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), RangeHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield [f"http://127.0.0.1:{server.server_port}/ds/{i}?sig=x" for i in range(len(cut) - 1)]
    server.shutdown()


def test_blobs_read_as_the_local_file(urls):
    local, remote = zgyfast.ZgyReader(DATA), zgyfast.ZgyReader(urls)
    assert remote.size == local.size and remote.corners == local.corners
    n = local.size
    for start, size in [((0, 0, 0), n), ((2, 0, 0), (1, n[1], n[2])), ((0, 3, 1), (n[0], 1, n[2] - 1))]:
        np.testing.assert_array_equal(remote.read(start, size), local.read(start, size))
    ij = np.array([[0, 0], [n[0] - 1, n[1] - 1]])
    np.testing.assert_array_equal(remote.read_traces(ij, 0, n[2]), local.read_traces(ij, 0, n[2]))
    with zgyfast.open(urls) as f:
        np.testing.assert_array_equal(f.iline[f.ilines[1]], local.read((1, 0, 0), (1, n[1], n[2]))[0])


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no fork()")
def test_forked_child_reads_with_its_own_connections(urls):
    """A child made by fork() after a remote read opens its own connections."""
    import multiprocessing

    global _remote
    _remote = zgyfast.ZgyReader(urls)
    n = _remote.size
    want = _remote.read((0, 0, 0), n)
    with multiprocessing.get_context("fork").Pool(1) as pool:
        got = pool.apply(_forked_read, ((1, 0, 0), (1, n[1], n[2])))
    np.testing.assert_array_equal(got, want[1:2])


def _forked_read(start, size):
    return _remote.read(start, size)
