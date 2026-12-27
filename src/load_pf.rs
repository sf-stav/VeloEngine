//! Whole-file reads that keep several I/Os in flight, with io_uring.
//!
//! WHY: `read_to_end` (and a one-pread-at-a-time loop) keeps a single read in flight, so how fast
//! it goes is decided by the block layer's read-ahead. Queueing `DEPTH` reads on the shard's own
//! fd (`dsv41::engram::uring::Ring`) saturates NVMe queue depth regardless of kernel read-ahead,
//! and reading straight into the caller's buffer skips the extra pass a page-cache warmup would
//! cost on UMA.
//!
//! Nothing here interprets the file. If `io_uring_setup` fails (old kernel, seccomp), the read
//! falls back to `read_exact_at`: identical bytes, single-queue speed.

use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{channel, Receiver};

/// One queued read. 4 MiB keeps the queue long enough to cover NVMe latency.
const CHUNK: usize = 4 << 20;
/// Reads kept in flight. 8 saturates NVMe queues without ballooning kernel state.
const DEPTH: usize = 8;

/// Resolved `--load-workers` count for parallel TFP5/VeloQ1 host I/O & XXH64 verification
/// (`1..=8`, default `8`), clamped to `max_items.max(1)` so small workloads never spawn idle
/// threads and `--load-workers 1` stays strictly serial.
pub fn tfq5_io_workers(max_items: usize) -> usize {
    let asked = crate::opts::var(crate::opt!("load-workers"))
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(8);
    let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    asked.clamp(1, cores.clamp(1, 8)).min(max_items.max(1))
}

/// Chunked `pread` directly into a `u16` slice in little-endian wire order (zero staging buffer
/// and zero byte-swap copy on little-endian hosts).
pub fn pread_u16_into(
    file: &std::fs::File,
    mut byte_off: u64,
    dst: &mut [u16],
    chunk_bytes: usize,
) -> std::io::Result<()> {
    use std::os::unix::fs::FileExt;
    if dst.is_empty() {
        return Ok(());
    }
    let chunk = chunk_bytes.max(4096) & !1usize;
    let bytes: &mut [u8] = bytemuck::cast_slice_mut(dst);
    let mut pos = 0usize;
    while pos < bytes.len() {
        let take = (bytes.len() - pos).min(chunk);
        file.read_exact_at(&mut bytes[pos..pos + take], byte_off)?;
        byte_off += take as u64;
        pos += take;
    }
    if cfg!(target_endian = "big") {
        for v in dst.iter_mut() {
            *v = u16::from_le(*v);
        }
    }
    Ok(())
}

/// Chunked `pread` directly into a `u32` slice in little-endian wire order (zero staging buffer
/// and zero byte-swap copy on little-endian hosts).
pub fn pread_u32_into(
    file: &std::fs::File,
    mut byte_off: u64,
    dst: &mut [u32],
    chunk_bytes: usize,
) -> std::io::Result<()> {
    use std::os::unix::fs::FileExt;
    if dst.is_empty() {
        return Ok(());
    }
    let chunk = chunk_bytes.max(4096) & !3usize;
    let bytes: &mut [u8] = bytemuck::cast_slice_mut(dst);
    let mut pos = 0usize;
    while pos < bytes.len() {
        let take = (bytes.len() - pos).min(chunk);
        file.read_exact_at(&mut bytes[pos..pos + take], byte_off)?;
        byte_off += take as u64;
        pos += take;
    }
    if cfg!(target_endian = "big") {
        for v in dst.iter_mut() {
            *v = u32::from_le(*v);
        }
    }
    Ok(())
}

/// Drain all remaining in-flight SQEs before releasing `dst` or returning an error.
pub(crate) fn drain_ring(ring: &mut crate::dsv41::engram::uring::Ring, inflight: &mut usize) {
    while *inflight > 0 {
        while ring.pop().is_some() {
            *inflight = inflight.saturating_sub(1);
        }
        if *inflight == 0 {
            break;
        }
        match ring.submit_and_wait(1) {
            Ok(()) => {}
            Err(e) if matches!(e.raw_os_error(), Some(libc::EAGAIN) | Some(libc::EBUSY)) => {
                std::thread::yield_now();
            }
            Err(_) => {
                while ring.pop().is_some() {
                    *inflight = inflight.saturating_sub(1);
                }
                break;
            }
        }
    }
}

/// Read `dst.len()` bytes at `off` of `file` into `dst` with up to `DEPTH` reads in flight.
///
/// Equivalent to `file.read_exact_at(dst, off)`; only the queue depth differs. Handles short reads
/// by re-queueing the remaining tail, retries transient `EINTR`/`EAGAIN`/`EBUSY`, and drains all
/// in-flight SQEs before returning on any error so `dst` is never freed while referenced by the
/// kernel.
fn read_into_at(file: &std::fs::File, off: u64, dst: &mut [u8]) -> std::io::Result<()> {
    let len = dst.len();
    if len == 0 {
        return Ok(());
    }
    use std::os::unix::fs::FileExt;
    let mut ring = match crate::dsv41::engram::uring::Ring::new(DEPTH as u32) {
        Ok(r) => r,
        Err(_) => return file.read_exact_at(dst, off),
    };
    let base = dst.as_mut_ptr();
    let mut slots: [(usize, usize); DEPTH] = [(0, 0); DEPTH];
    let mut free_mask: u32 = (1u32 << DEPTH) - 1;
    let mut retries: Vec<(usize, usize)> = Vec::new();
    let mut queued = 0usize;
    let mut inflight = 0usize;
    let mut done = 0usize;

    while done < len {
        while inflight < DEPTH && (queued < len || !retries.is_empty()) {
            let slot = free_mask.trailing_zeros() as usize;
            if slot >= DEPTH {
                break;
            }
            let (boff, n) = if let Some(pair) = retries.pop() {
                pair
            } else {
                let n = CHUNK.min(len - queued);
                let boff = queued;
                queued += n;
                (boff, n)
            };
            let file_off = off.checked_add(boff as u64).ok_or_else(|| {
                drain_ring(&mut ring, &mut inflight);
                std::io::Error::new(std::io::ErrorKind::InvalidInput, "read offset overflow")
            })?;
            // SAFETY: every active slot covers a disjoint subslice `[boff, boff + n)` inside `dst`,
            // and all in-flight SQEs are drained before `read_into_at` returns (on Ok or Err).
            if !ring.push_read(
                file.as_raw_fd(),
                unsafe { base.add(boff) },
                n as u32,
                file_off,
                slot as u64,
            ) {
                retries.push((boff, n));
                break;
            }
            slots[slot] = (boff, n);
            free_mask &= !(1u32 << slot);
            inflight += 1;
        }
        if inflight == 0 {
            break;
        }
        match ring.submit_and_wait(1) {
            Ok(()) => {}
            Err(e) if matches!(e.raw_os_error(), Some(libc::EAGAIN) | Some(libc::EBUSY)) => {}
            Err(e) => {
                drain_ring(&mut ring, &mut inflight);
                return Err(e);
            }
        }
        let mut popped_any = false;
        while let Some((ud, res)) = ring.pop() {
            popped_any = true;
            // Decrement BEFORE error/EOF handling so drain_ring never waits for this completed CQE.
            inflight -= 1;
            let slot = ud as usize;
            let (boff, req_len) = slots[slot];
            free_mask |= 1u32 << slot;
            if res < 0 {
                let err_no = -res;
                if err_no == libc::EINTR || err_no == libc::EAGAIN {
                    retries.push((boff, req_len));
                    continue;
                }
                drain_ring(&mut ring, &mut inflight);
                return Err(std::io::Error::from_raw_os_error(err_no));
            }
            if res == 0 {
                drain_ring(&mut ring, &mut inflight);
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    format!("short read at offset {}", off + boff as u64),
                ));
            }
            let got = res as usize;
            if got > req_len {
                drain_ring(&mut ring, &mut inflight);
                return Err(std::io::Error::other(format!(
                    "io_uring read returned {got} > requested {req_len}"
                )));
            }
            done += got;
            if got < req_len {
                retries.push((boff + got, req_len - got));
            }
        }
        if !popped_any {
            std::thread::yield_now();
        }
    }
    if inflight > 0 {
        drain_ring(&mut ring, &mut inflight);
    }
    if done != len {
        return Err(std::io::Error::new(
            std::io::ErrorKind::UnexpectedEof,
            format!("short read: {done} of {len} bytes at offset {off}"),
        ));
    }
    Ok(())
}

/// Read a whole file into memory with up to `DEPTH` reads in flight, and evict its page-cache
/// pages immediately afterward so UMA hosts do not accumulate stale shard caches.
pub fn read_file(path: &Path) -> std::io::Result<Vec<u8>> {
    let file = std::fs::File::open(path)?;
    let len = file.metadata()?.len() as usize;
    // A zeroed buffer: pages are first-touched here rather than inside the kernel read, avoiding
    // `set_len` on uninitialised memory.
    let mut buf = vec![0u8; len];
    if len > 0 {
        unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_SEQUENTIAL); }
        read_into_at(&file, 0, &mut buf)?;
        unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED); }
    }
    Ok(buf)
}

enum ShardPrefetchInner {
    Thread {
        rx: Receiver<std::io::Result<Vec<u8>>>,
        handle: Option<std::thread::JoinHandle<()>>,
    },
    Sync(PathBuf),
}

/// RAII handle for a background `read_file` prefetch. Joins the worker thread on early drop so
/// error paths never leave detached file-reader threads running.
pub struct ShardPrefetch(ShardPrefetchInner);

impl ShardPrefetch {
    /// Collect the prefetched file bytes (or read synchronously if thread spawn fell back).
    pub fn recv(mut self) -> std::io::Result<Vec<u8>> {
        match &mut self.0 {
            ShardPrefetchInner::Thread { rx, handle } => {
                let res = rx.recv().unwrap_or_else(|e| {
                    Err(std::io::Error::other(format!("shard read thread: {e}")))
                });
                if let Some(h) = handle.take() {
                    let _ = h.join();
                }
                res
            }
            ShardPrefetchInner::Sync(path) => read_file(path),
        }
    }
}

impl Drop for ShardPrefetch {
    fn drop(&mut self) {
        if let ShardPrefetchInner::Thread { handle, .. } = &mut self.0 {
            if let Some(h) = handle.take() {
                let _ = h.join();
            }
        }
    }
}

/// Start `read_file` on its own thread for the next shard and collect it later via `recv()`.
/// Falls back to synchronous `read_file` on `recv()` if thread creation fails.
pub fn spawn_read(path: PathBuf) -> ShardPrefetch {
    let (tx, rx) = channel();
    let p_clone = path.clone();
    match std::thread::Builder::new().name("load-read".into()).spawn(move || {
        let _ = tx.send(read_file(&p_clone));
    }) {
        Ok(h) => ShardPrefetch(ShardPrefetchInner::Thread { rx, handle: Some(h) }),
        Err(_) => ShardPrefetch(ShardPrefetchInner::Sync(path)),
    }
}

#[cfg(test)]
mod tests {
    /// Same bytes as `std::fs::read`, spanning multiple 4 MiB SQEs plus a short tail chunk.
    #[test]
    fn read_file_is_byte_identical() {
        let dir = std::env::temp_dir().join(format!("load_pf_id_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("blob.bin");
        let want: Vec<u8> = (0..(2 * super::CHUNK + 777)).map(|i| (i % 251) as u8).collect();
        std::fs::write(&p, &want).unwrap();
        assert_eq!(super::read_file(&p).unwrap(), want);
        assert_eq!(super::spawn_read(p.clone()).recv().unwrap(), want);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Reading past EOF with multiple SQEs in flight must return `UnexpectedEof` without hanging.
    #[test]
    fn read_into_at_past_eof_returns_err_without_hanging() {
        let dir = std::env::temp_dir().join(format!("load_pf_eof_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("short.bin");
        std::fs::write(&p, vec![0xABu8; 4096]).unwrap();
        let f = std::fs::File::open(&p).unwrap();
        // Ask for > 2 * CHUNK so multiple SQEs are queued and tail SQEs complete with res == 0.
        let mut buf = vec![0u8; 2 * super::CHUNK + 12345];
        let err = super::read_into_at(&f, 0, &mut buf).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::UnexpectedEof);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A negative CQE (`EISDIR` / `EBADF`) with multiple SQEs in flight must return `Err` without hanging.
    #[test]
    fn read_into_at_error_cqe_returns_err_without_hanging() {
        let dir = std::env::temp_dir().join(format!("load_pf_err_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // Opening a directory read-only produces EISDIR on every IORING_OP_READ SQE.
        let f = std::fs::File::open(&dir).unwrap();
        let mut buf = vec![0u8; 2 * super::CHUNK + 4096];
        let err = super::read_into_at(&f, 0, &mut buf).unwrap_err();
        assert!(err.raw_os_error().is_some(), "expected OS error from directory read, got: {err}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
