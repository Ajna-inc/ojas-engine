//! A model's file read into the system's file cache while another model runs, so that the next
//! one loads from memory and not from the disk: a 14 GB expert takes over a minute from a hard
//! drive. The cache is not the process's memory; the system takes it back when it needs it.
//!
//! One file is read at a time in a process, because parallel readers slow a hard drive to a
//! crawl: [`finish`] before loading a model waits for the rest of its file, or stops the reading
//! of another.

use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use anyhow::{ensure, Context, Result};

/// Memory that stays available to everything else.
const SPARE: u64 = 4 << 30;
const PIECE: usize = 4 << 20;

/// A file that is being read, or was.
struct Reading {
    path: PathBuf,
    stop: Arc<AtomicBool>,
    done: Arc<AtomicU64>,
    thread: JoinHandle<std::io::Result<()>>,
}

static READING: Mutex<Option<Reading>> = Mutex::new(None);

/// What [`start`] did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Started {
    Reading,
    /// The file and [`SPARE`] do not fit in the memory available.
    NoRoom,
}

/// The memory available and in all, in bytes.
fn memory() -> Option<(u64, u64)> {
    let info = std::fs::read_to_string("/proc/meminfo").ok()?;
    let field = |name: &str| -> Option<u64> { info.lines().find_map(|l| l.strip_prefix(name)?.trim().strip_suffix("kB")?.trim().parse::<u64>().ok()).map(|kb| kb << 10) };
    Some((field("MemAvailable:")?, field("MemTotal:")?))
}

/// Whether a file of `next` bytes can be cached, and whether the one of `loaded` bytes, now on
/// the device, has to leave the cache for it: the system would otherwise drop the oldest pages,
/// which can be the first of the file being read.
fn plan(available: u64, next: u64, loaded: u64) -> (bool, bool) {
    // cached files count as available
    (next + SPARE <= available, next + loaded + SPARE > available)
}

/// Start reading the file at `path`; it is `loaded`'s turn to leave the cache if both do not
/// fit. A file that is being read already goes on, another is given up.
pub fn start(path: &Path, loaded: Option<&Path>) -> Result<Started> {
    let mut held = READING.lock().unwrap_or_else(|e| e.into_inner());
    if held.as_ref().is_some_and(|r| r.path == path && !r.thread.is_finished()) {
        return Ok(Started::Reading);
    }
    let mut file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let size = |p: &Path| std::fs::metadata(p).map_or(0, |m| m.len());
    let (available, _) = memory().unwrap_or((0, 0));
    let (fits, crowded) = plan(available, size(path), loaded.map_or(0, size));
    if !fits {
        return Ok(Started::NoRoom);
    }
    if let Some(before) = held.take() {
        end(before, true)?;
    }
    if let (true, Some(loaded)) = (crowded, loaded) {
        forget(loaded);
    }
    let (stop, done) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicU64::new(0)));
    let (wish, count) = (stop.clone(), done.clone());
    let thread = std::thread::Builder::new().name("ojas-read-ahead".into()).spawn(move || {
        let mut piece = vec![0; PIECE];
        while !wish.load(Ordering::Relaxed) {
            match file.read(&mut piece) {
                Ok(0) => break,
                Ok(n) => drop(count.fetch_add(n as u64, Ordering::Relaxed)),
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
        Ok(())
    })?;
    *held = Some(Reading { path: path.to_path_buf(), stop, done, thread });
    Ok(Started::Reading)
}

fn end(r: Reading, stop: bool) -> Result<u64> {
    r.stop.store(stop, Ordering::Relaxed);
    let out = r.thread.join();
    ensure!(out.is_ok(), "the thread reading {} panicked", r.path.display());
    // a reading error is met again, and reported, by whoever loads the file
    Ok(r.done.load(Ordering::Relaxed))
}

/// Before `path` is loaded: wait until all of it was read if it is the file being read, or stop
/// reading another. The bytes read ahead of `path`, 0 if it was not read.
pub fn finish(path: &Path) -> Result<u64> {
    // the lock is not held while waiting: a `start` meanwhile is of another file
    let Some(r) = READING.lock().unwrap_or_else(|e| e.into_inner()).take() else { return Ok(0) };
    let wanted = r.path == path;
    let read = end(r, !wanted)?;
    Ok(if wanted { read } else { 0 })
}

/// Let the system drop what it has cached of a file. Data not yet written stays.
fn forget(path: &Path) {
    #[cfg(target_os = "linux")]
    if let Ok(f) = File::open(path) {
        use std::os::fd::AsRawFd;
        // SAFETY: a call on an open descriptor that reads and writes no memory of this process
        unsafe { libc::posix_fadvise(f.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
    }
    #[cfg(not(target_os = "linux"))]
    let _ = path;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_fits_in_memory() {
        let gb = |n: u64| n * 1_000_000_000;
        // two experts of 14.3 GB on a machine with 24 GB to spare: one at a time
        assert_eq!(plan(gb(24), gb(14), gb(14)), (true, true));
        // with 64 GB both stay
        assert_eq!(plan(gb(60), gb(14), gb(14)), (true, false));
        assert_eq!(plan(gb(16), gb(14), 0), (false, true));
        let (available, total) = memory().unwrap_or((1, 1));
        assert!(available > 0 && available <= total);
    }

    /// One test, since there is one reader in a process.
    #[test]
    fn a_file_is_read_to_its_end_or_given_up() {
        let dir = std::env::temp_dir();
        let [a, b] = ["a", "b"].map(|n| dir.join(format!("ojas-read-ahead-{n}-{}", std::process::id())));
        std::fs::write(&a, vec![1u8; 3 * PIECE + 5]).unwrap();
        // sparse, and too long to be read before it is given up
        File::create(&b).unwrap().set_len(8 << 30).unwrap();
        assert_eq!(finish(&a).unwrap(), 0);
        assert_eq!(start(&a, None).unwrap(), Started::Reading);
        assert_eq!(finish(&a).unwrap(), 3 * PIECE as u64 + 5);
        assert_eq!(finish(&a).unwrap(), 0, "the reading was taken");

        if start(&b, Some(&a)).unwrap() == Started::Reading {
            let clock = std::time::Instant::now();
            assert_eq!(finish(&a).unwrap(), 0, "another file was being read");
            assert!(clock.elapsed().as_secs() < 5);
        }
        assert!(start(&dir.join("ojas-no-such-file"), None).is_err());
        for p in [a, b] {
            std::fs::remove_file(p).unwrap();
        }
    }
}
