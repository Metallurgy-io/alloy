//! Process-local reuse of SHA-256 over a continuously watched file.
//! No timestamps or sidecar receipts are trusted across daemon launches.
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs::{File, Metadata},
    io::{self, Read},
    os::{
        fd::{AsRawFd, FromRawFd, OwnedFd},
        unix::fs::MetadataExt,
    },
    path::Path,
    sync::Mutex,
};

unsafe extern "C" {
    fn alloy_watch_checkpoint(fd: i32) -> i32;
    fn alloy_checkpoint_unchanged(queue: i32) -> bool;
}

type Identity = (u64, u64);
fn identity(m: &Metadata) -> Identity {
    (m.dev(), m.ino())
}
fn stamp(m: &Metadata) -> (u64, i64, i64, i64, i64) {
    (
        m.len(),
        m.mtime(),
        m.mtime_nsec(),
        m.ctime(),
        m.ctime_nsec(),
    )
}

struct Watch {
    queue: OwnedFd,
    file: File,
    initial: Metadata,
}

impl Watch {
    fn start(file: &File) -> Option<Self> {
        let file = file.try_clone().ok()?;
        // SAFETY: file remains open for the lifetime of this private queue.
        let fd = unsafe { alloy_watch_checkpoint(file.as_raw_fd()) };
        if fd < 0 {
            return None;
        }
        // SAFETY: the native function transfers one fresh queue descriptor.
        let queue = unsafe { OwnedFd::from_raw_fd(fd) };
        let initial = file.metadata().ok()?;
        Some(Self {
            queue,
            file,
            initial,
        })
    }

    fn unchanged(&self, current: &Metadata) -> bool {
        identity(&self.initial) == identity(current)
            && stamp(&self.initial) == stamp(current)
            && self.file.metadata().is_ok_and(|m| stamp(&m) == stamp(current))
            // SAFETY: queue is owned and never polled concurrently. Any
            // event or syscall error permanently discards the watch.
            && unsafe { alloy_checkpoint_unchanged(self.queue.as_raw_fd()) }
    }
}

static VERIFIED: Mutex<BTreeMap<Identity, (Watch, [u8; 32])>> = Mutex::new(BTreeMap::new());

pub(super) fn cached(m: &Metadata) -> Option<[u8; 32]> {
    let mut cache = VERIFIED.lock().ok()?;
    let key = identity(m);
    let (watch, digest) = cache.get(&key)?;
    if watch.unchanged(m) {
        return Some(*digest);
    }
    cache.remove(&key);
    None
}

/// Compute the full startup digest. Watch large weight files before reading
/// so later admission checks can reuse this exact digest until the first edit.
pub fn hash_checkpoint(path: &Path) -> io::Result<(u64, [u8; 32])> {
    let mut file = File::open(path)?;
    let watch = (path.extension().is_some_and(|ext| ext == "safetensors"))
        .then(|| Watch::start(&file))
        .flatten();
    let mut hash = Sha256::new();
    let mut buffer = vec![0u8; 1024 * 1024];
    let mut bytes = 0;
    loop {
        let n = file.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        hash.update(&buffer[..n]);
        bytes += n as u64;
    }
    let digest = hash.finalize().into();
    if let Some(watch) = watch {
        let m = file.metadata()?;
        if bytes != m.len() || !watch.unchanged(&m) {
            return Err(io::Error::other("checkpoint changed while hashing"));
        }
        if let Ok(mut cache) = VERIFIED.lock() {
            if cache.len() >= 64 {
                cache.pop_first();
            }
            cache.insert(identity(&m), (watch, digest));
        }
    }
    Ok((bytes, digest))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn edits_and_replacements_invalidate_verified_weights() {
        let dir = std::env::temp_dir().join(format!("alloy-watch-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let path = dir.join("model.safetensors");
        std::fs::write(&path, b"one").unwrap();
        let (_, digest) = hash_checkpoint(&path).unwrap();
        let before = path.metadata().unwrap();
        assert_eq!(cached(&before), Some(digest));
        std::fs::write(&path, b"two").unwrap();
        assert_eq!(cached(&before), None);
        assert_eq!(cached(&path.metadata().unwrap()), None);
        hash_checkpoint(&path).unwrap();
        let next = dir.join("next");
        std::fs::write(&next, b"six").unwrap();
        std::fs::rename(next, &path).unwrap();
        assert_eq!(cached(&path.metadata().unwrap()), None);
        std::fs::remove_dir_all(dir).unwrap();
    }
}
