//! Range reads of a ZGY file over http(s), for example Azure blobs: parallel 1 MiB
//! parts over one process-wide pool of kept-alive connections.

use pyo3::prelude::*;
use std::io;
use std::sync::Mutex;
use std::time::Duration;

/// Part size of a parallel read and most bytes of one joined brick read. Measured on a 21 MB
/// range of an Azure blob: 1 MiB parts 234 ms, 4 MiB parts 304 ms.
const PART: usize = 1 << 20;
/// A request fails when no bytes arrive for this long (then it is tried again). Healthy 1 MiB
/// parts of an Azure blob took at most 2.3 s in total under 82 parallel parts, with bytes arriving all
/// the time; stalls lasted 5 s or forever.
const STALL_S: u64 = 2;
/// Limit to open a connection (TCP and TLS); a normal open takes well under 1 s.
const CONNECT_S: u64 = 5;
/// Parallel requests (download threads and kept-alive connections), whatever the CPU count.
/// Measured on 8 rayon threads from a Linux server (ZFP survey, 5 blobs): 8 requests,
/// crossline 1709 ms and z-slice 4651 ms; 32: 494 and 1341 ms; 64: 285-435 and 579-1019 ms;
/// 128 and 256 were no faster.
const IO_THREADS: usize = 64;
/// Renew the token this many seconds before it expires (as the Azure SDKs do).
const TOKEN_MARGIN_S: i64 = 300;
/// Tries per request.
const TRIES: usize = 3;

fn io_err(e: impl std::fmt::Display) -> io::Error {
    io::Error::other(e.to_string())
}

/// The agent of this process. A child made by fork() (Python multiprocessing) gets its own:
/// sharing the parent's TLS connections would mix both processes' bytes on one session.
fn agent() -> ureq::Agent {
    static AGENT: Mutex<Option<(u32, ureq::Agent)>> = Mutex::new(None);
    let mut a = AGENT.lock().unwrap();
    let pid = std::process::id();
    if a.as_ref().is_none_or(|(p, _)| *p != pid) {
        // Forget the parent's agent: dropping it would close the parent's TLS sessions.
        std::mem::forget(a.take());
        let n = IO_THREADS; // one connection per download thread
        let s = Duration::from_secs;
        let new = ureq::Agent::config_builder()
            .max_idle_connections(n)
            .max_idle_connections_per_host(n)
            .timeout_per_read(Some(s(STALL_S)))
            .timeout_connect(Some(s(CONNECT_S)))
            .build()
            .into();
        *a = Some((pid, new));
    }
    a.as_ref().unwrap().1.clone()
}

type Request = ureq::RequestBuilder<ureq::typestate::WithoutBody>;

/// One file stored as one or more blobs, back to back (a Seismic Store dataset is split
/// into the blobs `0`, `1`, ...). Each URL has a SAS token, is public, or is read with
/// `credential` (an object with `get_token(scope)`, such as DefaultAzureCredential()).
pub struct Http {
    urls: Vec<String>,
    /// File offset of each blob, then the file length.
    starts: Vec<u64>,
    /// The first bytes of the file, read at open: the headers and usually the brick LUT, so
    /// parsing them costs no round trips.
    head: Vec<u8>,
    credential: Option<Py<PyAny>>,
    /// Bearer token and its expiry (Unix seconds).
    token: Mutex<(String, i64)>,
}

impl Http {
    /// Open the blobs: the first part of blob 0 and the sizes of the others, in parallel.
    pub fn open(urls: Vec<String>, credential: Option<Py<PyAny>>) -> io::Result<Self> {
        if urls.is_empty() {
            return Err(io_err("no blob URLs"));
        }
        let mut h = Http {
            urls,
            starts: vec![],
            head: vec![],
            credential,
            token: Mutex::new((String::new(), 0)),
        };
        let hr = &h;
        let (head, sizes) = std::thread::scope(|s| {
            let head = s.spawn(move || hr.first_part());
            let sizes: Vec<_> = (1..hr.urls.len())
                .map(|b| s.spawn(move || hr.size(b)))
                .collect();

            let sizes: io::Result<Vec<u64>> =
                sizes.into_iter().map(|t| t.join().unwrap()).collect();
            (head.join().unwrap(), sizes)
        });
        let (head, size0) = head?;
        h.head = head;
        // Open the other pooled connections in the background, so the first read does not
        // wait for TLS handshakes (from a Linux server: first inline 1137 ms, later
        // 267-293 ms; with this, 161-192 ms). The answer does not matter (no credential).
        let url = h.urls[0].clone();
        std::thread::spawn(move || {
            std::thread::scope(|s| {
                for _ in 1..IO_THREADS {
                    s.spawn(|| _ = agent().head(&url).call());
                }
            })
        });
        h.starts = std::iter::once(0)
            .chain([size0].into_iter().chain(sizes?).scan(0, |end, n| {
                *end += n;
                Some(*end)
            }))
            .collect();
        Ok(h)
    }

    fn request(&self, r: Request) -> io::Result<Request> {
        let r = r.header("x-ms-version", "2023-11-03"); // bearer tokens need 2017-11-09 or later
        let Some(c) = &self.credential else {
            return Ok(r);
        };
        // Held while get_token waits for the GIL: safe because every read releases the GIL.
        let mut t = self.token.lock().unwrap();
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs() as i64;
        if t.1 - now < TOKEN_MARGIN_S {
            *t = Python::attach(|py| -> PyResult<(String, i64)> {
                let a = c.call_method1(py, "get_token", ("https://storage.azure.com/.default",))?;
                Ok((
                    a.getattr(py, "token")?.extract(py)?,
                    a.getattr(py, "expires_on")?.extract(py)?,
                ))
            })
            .map_err(io_err)?;
        }
        Ok(r.header("Authorization", format!("Bearer {}", t.0)))
    }

    fn size(&self, b: usize) -> io::Result<u64> {
        let resp = self
            .request(agent().head(&self.urls[b]))?
            .call()
            .map_err(io_err)?;
        let n = resp
            .headers()
            .get("content-length")
            .and_then(|v| v.to_str().ok()?.parse().ok());
        n.ok_or_else(|| io_err("blob size is missing"))
    }

    /// The first part of blob 0 and the size of blob 0 (from Content-Range).
    fn first_part(&self) -> io::Result<(Vec<u8>, u64)> {
        let mut resp = self
            .request(agent().get(&self.urls[0]))?
            .header("Range", format!("bytes=0-{}", PART - 1))
            .call()
            .map_err(io_err)?;
        if resp.status() != 206 {
            return Err(io_err(format!(
                "range request returned status {}",
                resp.status()
            )));
        }
        let size = resp
            .headers()
            .get("content-range")
            .and_then(|v| v.to_str().ok()?.rsplit('/').next()?.parse().ok());
        let size = size.ok_or_else(|| {
            io_err(format!(
                "range request returned status {} without a size",
                resp.status()
            ))
        })?;
        let head = resp
            .body_mut()
            .with_config()
            .limit(PART as u64)
            .read_to_vec()
            .map_err(io_err)?;
        Ok((head, size))
    }

    /// Bytes `off ..` of blob `b` into `buf`, with up to TRIES tries.
    fn part(&self, b: usize, off: u64, buf: &mut [u8]) -> io::Result<()> {
        let range = format!("bytes={off}-{}", off + buf.len() as u64 - 1);
        let mut last = None;
        for _ in 0..TRIES {
            // ponytail: immediate tries for stalled or dropped connections; add backoff if Azure throttles (503).
            let got = self
                .request(agent().get(&self.urls[b]))?
                .header("Range", &range)
                .call()
                .map_err(io_err)
                .and_then(|mut resp| {
                    if resp.status() != 206 {
                        return Err(io_err(format!(
                            "range request returned status {}",
                            resp.status()
                        )));
                    }
                    let mut body = resp.body_mut().as_reader();
                    io::Read::read_exact(&mut body, buf)?;
                    // Read to the end, so that ureq puts the connection back into the pool.
                    io::copy(&mut body, &mut io::sink()).map(drop)
                });
            match got {
                Ok(()) => return Ok(()),
                Err(e) => last = Some(e),
            }
        }
        Err(last.unwrap())
    }
}

impl zgy::Storage for Http {
    fn read_at(&self, off: u64, buf: &mut [u8]) -> io::Result<()> {
        let end = off + buf.len() as u64;
        if end > self.len()? {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        if end <= self.head.len() as u64 {
            buf.copy_from_slice(&self.head[off as usize..end as usize]);
            return Ok(());
        }
        // Parts of at most PART bytes that do not cross a blob end: (blob, offset in blob, bytes).
        let mut parts = vec![];
        let (mut pos, mut rest) = (off, buf);
        while !rest.is_empty() {
            let b = self.starts.partition_point(|&s| s <= pos) - 1;
            let n = (rest.len() as u64)
                .min(self.starts[b + 1] - pos)
                .min(PART as u64) as usize;
            let (now, later) = rest.split_at_mut(n);
            parts.push((b, pos - self.starts[b], now));
            (pos, rest) = (pos + n as u64, later);
        }
        if parts.len() == 1 {
            let (b, o, p) = parts.pop().unwrap();
            return self.part(b, o, p); // on the calling thread
        }
        // The parts download on their own threads, not on rayon: with every rayon thread
        // waiting for a read, a rayon download would never start.
        let n = IO_THREADS.min(parts.len()); // one per pooled connection
        let mut lanes: Vec<Vec<_>> = (0..n).map(|_| vec![]).collect();
        for (i, p) in parts.into_iter().enumerate() {
            lanes[i % n].push(p);
        }
        std::thread::scope(|s| {
            let lanes: Vec<_> = lanes
                .into_iter()
                .map(|l| {
                    s.spawn(move || l.into_iter().try_for_each(|(b, o, p)| self.part(b, o, p)))
                })
                .collect();
            lanes.into_iter().try_for_each(|l| l.join().unwrap())
        })
    }
    fn write_at(&self, _: u64, _: &[u8]) -> io::Result<()> {
        Err(io::ErrorKind::Unsupported.into())
    }
    fn len(&self) -> io::Result<u64> {
        Ok(*self.starts.last().unwrap())
    }
    fn join_limit(&self) -> usize {
        PART
    }
    fn io_threads(&self) -> usize {
        IO_THREADS
    }
}
