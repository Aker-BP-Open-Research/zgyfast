//! Fast reader and writer for ZGY seismic files (OpenZGY compatible).
//!
//! Layout and algorithms follow OpenZGY/Python; see SPEC.md.

mod meta;
mod reader;
mod writer;

pub use meta::{DataType, Histogram, InfoHeader, Meta};
pub use reader::Reader;
pub use writer::{Writer, WriterOptions};

use std::{fmt, io, sync::RwLock};

#[derive(Debug)]
pub enum Error {
    Io(io::Error),
    /// The file is not a valid or supported ZGY file.
    Format(String),
    /// Bad arguments from the caller.
    User(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Error::Io(e) => write!(f, "I/O error: {e}"),
            Error::Format(s) => write!(f, "ZGY format error: {s}"),
            Error::User(s) => write!(f, "{s}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<io::Error> for Error {
    fn from(e: io::Error) -> Self {
        Error::Io(e)
    }
}

impl From<zgy_zfp::Error> for Error {
    fn from(e: zgy_zfp::Error) -> Self {
        Error::Format(format!("zfp: {e}"))
    }
}

pub type Result<T> = std::result::Result<T, Error>;

/// Random-access byte storage. `&self` methods so threads can share it.
#[allow(clippy::len_without_is_empty)] // file length, never "empty"
pub trait Storage: Send + Sync {
    fn read_at(&self, off: u64, buf: &mut [u8]) -> io::Result<()>;
    fn write_at(&self, off: u64, buf: &[u8]) -> io::Result<()>;
    fn len(&self) -> io::Result<u64>;
    /// Make written data durable and report deferred write errors (called by `Writer::close`).
    fn sync(&self) -> io::Result<()> {
        Ok(())
    }
    /// Most bytes of one joined read: a region read joins the byte ranges of nearby bricks
    /// into one `read_at` while the run is shorter than this (remote storage, where each
    /// request costs a round trip). 0 = one read per brick (local files).
    fn join_limit(&self) -> usize {
        0
    }
    /// Threads that only read, so that bricks decode on the rayon threads while later reads
    /// still download (remote storage). 0 = the rayon threads read (local files).
    fn io_threads(&self) -> usize {
        0
    }
}

impl<S: Storage + ?Sized> Storage for Box<S> {
    fn read_at(&self, off: u64, buf: &mut [u8]) -> io::Result<()> {
        (**self).read_at(off, buf)
    }
    fn write_at(&self, off: u64, buf: &[u8]) -> io::Result<()> {
        (**self).write_at(off, buf)
    }
    fn len(&self) -> io::Result<u64> {
        (**self).len()
    }
    fn sync(&self) -> io::Result<()> {
        (**self).sync()
    }
    fn join_limit(&self) -> usize {
        (**self).join_limit()
    }
    fn io_threads(&self) -> usize {
        (**self).io_threads()
    }
}

#[cfg(unix)]
impl Storage for std::fs::File {
    fn read_at(&self, off: u64, buf: &mut [u8]) -> io::Result<()> {
        std::os::unix::fs::FileExt::read_exact_at(self, buf, off)
    }
    fn write_at(&self, off: u64, buf: &[u8]) -> io::Result<()> {
        std::os::unix::fs::FileExt::write_all_at(self, buf, off)
    }
    fn len(&self) -> io::Result<u64> {
        Ok(self.metadata()?.len())
    }
    fn sync(&self) -> io::Result<()> {
        self.sync_all()
    }
}

#[cfg(windows)]
impl Storage for std::fs::File {
    fn read_at(&self, mut off: u64, mut buf: &mut [u8]) -> io::Result<()> {
        use std::os::windows::fs::FileExt;
        while !buf.is_empty() {
            let n = self.seek_read(buf, off)?;
            if n == 0 {
                return Err(io::ErrorKind::UnexpectedEof.into());
            }
            buf = &mut buf[n..];
            off += n as u64;
        }
        Ok(())
    }
    fn write_at(&self, mut off: u64, mut buf: &[u8]) -> io::Result<()> {
        use std::os::windows::fs::FileExt;
        while !buf.is_empty() {
            let n = self.seek_write(buf, off)?;
            if n == 0 {
                return Err(io::ErrorKind::WriteZero.into());
            }
            buf = &buf[n..];
            off += n as u64;
        }
        Ok(())
    }
    fn len(&self) -> io::Result<u64> {
        Ok(self.metadata()?.len())
    }
    fn sync(&self) -> io::Result<()> {
        self.sync_all()
    }
}

/// In-memory file (used by the WebAssembly bindings and tests).
#[derive(Default)]
pub struct MemFile(pub RwLock<Vec<u8>>);

impl MemFile {
    pub fn new(bytes: Vec<u8>) -> Self {
        MemFile(RwLock::new(bytes))
    }
    pub fn into_inner(self) -> Vec<u8> {
        self.0.into_inner().unwrap()
    }
}

impl Storage for MemFile {
    fn read_at(&self, off: u64, buf: &mut [u8]) -> io::Result<()> {
        let v = self.0.read().unwrap();
        let s = usize::try_from(off)
            .ok()
            .and_then(|o| v.get(o..o.checked_add(buf.len())?))
            .ok_or(io::ErrorKind::UnexpectedEof)?;
        buf.copy_from_slice(s);
        Ok(())
    }
    fn write_at(&self, off: u64, buf: &[u8]) -> io::Result<()> {
        let mut v = self.0.write().unwrap();
        let off = usize::try_from(off).map_err(|_| io::ErrorKind::InvalidInput)?;
        let end = off + buf.len();
        if v.len() < end {
            v.resize(end, 0);
        }
        v[off..end].copy_from_slice(buf);
        Ok(())
    }
    fn len(&self) -> io::Result<u64> {
        Ok(self.0.read().unwrap().len() as u64)
    }
}

thread_local! {
    static SCRATCH: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Run `f` with a reused per-thread byte buffer of length `n`, so brick-sized
/// buffers are not allocated and zero-filled for every brick.
/// `f` must not call `with_scratch` or start parallel work.
pub(crate) fn with_scratch<R>(n: usize, f: impl FnOnce(&mut [u8]) -> R) -> R {
    SCRATCH.with(|s| {
        let mut v = s.borrow_mut();
        if v.len() < n {
            v.resize(n, 0);
        }
        f(&mut v[..n])
    })
}

/// Round half to even without a libm call (`round_ties_even` is a call to
/// `rint` on baseline x86-64). Exact under the default rounding mode.
#[inline]
pub(crate) fn rint(x: f64) -> f64 {
    const BIG: f64 = 4503599627370496.0; // 2^52: above it every f64 is an integer
    if x.abs() < BIG {
        let c = BIG.copysign(x);
        (x + c) - c
    } else {
        x
    }
}

/// True if rayon can run jobs: false in a child made by fork() (Python multiprocessing),
/// where rayon's global pool has no threads.
/// ponytail: forked children are single-threaded; a per-process pool if that is too slow.
#[cfg(feature = "parallel")]
pub(crate) fn parallel() -> bool {
    static PID: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *PID.get_or_init(std::process::id) == std::process::id()
}

/// Threads that `par_map` uses.
pub(crate) fn threads() -> usize {
    #[cfg(feature = "parallel")]
    if parallel() {
        return rayon::current_num_threads();
    }
    1
}

/// Parallel map over a Vec when `parallel()`, sequential otherwise.
pub(crate) fn par_map<T: Send, R: Send>(items: Vec<T>, f: impl Fn(T) -> R + Sync + Send) -> Vec<R> {
    #[cfg(feature = "parallel")]
    if parallel() {
        use rayon::prelude::*;
        return items.into_par_iter().map(f).collect();
    }
    items.into_iter().map(f).collect()
}
