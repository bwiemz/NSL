//! The files this process keeps mapped, and what a writer does before it
//! truncates one. Truncating takes the file's pages away, so the next read of a
//! map of it is a bus error. [`detach`] first turns every map of the file into
//! a private copy of the same bytes at the same address: the tensors that point
//! into it keep their values, and the writer then runs as it would have.
//!
//! Windows refuses to truncate a mapped file, so there is nothing to do there.
//!
//! Every runtime writer that truncates a file calls [`detach`] first. Appending
//! and renaming over a file leave its maps whole and need no call.

use std::path::Path;

/// One map of a file, there for as long as the process is.
#[cfg(unix)]
#[derive(Clone, Copy)]
struct Mapping {
    /// The file's device and inode, which every name of it leads to.
    file: (u64, u64),
    addr: usize,
    len: usize,
}

#[cfg(unix)]
static MAPPINGS: std::sync::Mutex<Vec<Mapping>> = std::sync::Mutex::new(Vec::new());

#[cfg(unix)]
fn mappings() -> std::sync::MutexGuard<'static, Vec<Mapping>> {
    MAPPINGS.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Record `map`, a read-only map of `file` from its first byte. An entry must
/// not outlive its mapping, so only a `'static` one is taken.
pub(crate) fn record(file: &std::fs::File, map: &'static [u8]) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        // An empty map is never read.
        if !map.is_empty()
            && let Ok(found) = file.metadata()
        {
            mappings().push(Mapping {
                file: (found.dev(), found.ino()),
                addr: map.as_ptr() as usize,
                len: map.len(),
            });
        }
    }
    #[cfg(not(unix))]
    let _ = (file, map);
}

/// Call before truncating the file at `path`. Every recorded map of the file
/// that `path` leads to becomes a private copy. Where a copy cannot be made,
/// the program stops, with the file as it was.
pub(crate) fn detach(path: impl AsRef<Path>) {
    #[cfg(unix)]
    {
        let path = path.as_ref();
        // The lock is released by now: exiting runs handlers that write files.
        if let Err(why) = copy_maps_of(path) {
            crate::nsl_log!(ERROR, "nsl", "nsl: cannot write '{}': the program has this file mapped, \
                and there is no private copy of it to keep: {why}. The file is unchanged.",
                path.display()
            );
            std::process::exit(1);
        }
    }
    #[cfg(not(unix))]
    let _ = path;
}

#[cfg(unix)]
fn copy_maps_of(path: &Path) -> std::io::Result<()> {
    use std::os::unix::fs::MetadataExt;
    let mut mappings = mappings();
    if mappings.is_empty() {
        return Ok(());
    }
    // A path that leads to no file has no map behind it.
    let Ok(found) = std::fs::metadata(path) else { return Ok(()) };
    let file = (found.dev(), found.ino());
    let mut i = 0;
    while i < mappings.len() {
        let map = mappings[i];
        if map.file != file {
            i += 1;
            continue;
        }
        // What another process has already cut off cannot be read.
        let readable = map.len.min(found.len() as usize);
        // SAFETY: a recorded map is still mapped, all `len` bytes of it, and
        // `readable` of them are within the file.
        unsafe { make_private(map.addr as *mut u8, map.len, readable)? };
        mappings.swap_remove(i);
    }
    Ok(())
}

/// `len` bytes of zeroed private memory, readable and writable: anywhere, or at
/// `at` where `fixed` is `MAP_FIXED`.
///
/// # Safety
/// With `MAP_FIXED`, whatever is mapped in `at..at + len` is replaced.
#[cfg(unix)]
unsafe fn anonymous(at: *mut u8, len: usize, fixed: libc::c_int) -> std::io::Result<*mut u8> {
    let flags = libc::MAP_PRIVATE | libc::MAP_ANON | fixed;
    // SAFETY: the caller's, for `at`; no file is involved.
    let made = unsafe {
        libc::mmap(at.cast(), len, libc::PROT_READ | libc::PROT_WRITE, flags, -1, 0)
    };
    if made == libc::MAP_FAILED {
        return Err(std::io::Error::last_os_error());
    }
    Ok(made.cast())
}

/// Replace the read-only file map at `addr` by private memory holding its first
/// `readable` bytes, in one step: a thread reading it meanwhile sees the same.
///
/// # Safety
/// `addr..addr + len` is a mapping of its own, and `readable <= len` bytes of it
/// can be read.
#[cfg(target_os = "linux")]
unsafe fn make_private(addr: *mut u8, len: usize, readable: usize) -> std::io::Result<()> {
    // SAFETY: a new mapping, filled, made read-only and moved onto `addr`,
    // which the caller says is the file map's alone.
    unsafe {
        let copy = anonymous(std::ptr::null_mut(), len, 0)?;
        std::ptr::copy_nonoverlapping(addr, copy, readable);
        let how = libc::MREMAP_MAYMOVE | libc::MREMAP_FIXED;
        if libc::mprotect(copy.cast(), len, libc::PROT_READ) != 0
            || libc::mremap(copy.cast(), len, len, how, addr.cast::<libc::c_void>())
                == libc::MAP_FAILED
        {
            let why = std::io::Error::last_os_error();
            libc::munmap(copy.cast(), len);
            return Err(why);
        }
    }
    Ok(())
}

/// Replace the read-only file map at `addr` by private memory holding its first
/// `readable` bytes. There is no `mremap` here, so the bytes are set aside,
/// and `addr` reads as zeros until they are back.
///
/// # Safety
/// `addr..addr + len` is a mapping of its own, `readable <= len` bytes of it can
/// be read, and no other thread reads it meanwhile.
#[cfg(all(unix, not(target_os = "linux")))]
unsafe fn make_private(addr: *mut u8, len: usize, readable: usize) -> std::io::Result<()> {
    // SAFETY: new memory beside the map, then private memory over `addr`,
    // which the caller says is the file map's alone.
    unsafe {
        let aside = anonymous(std::ptr::null_mut(), len, 0)?;
        std::ptr::copy_nonoverlapping(addr, aside, readable);
        let made = anonymous(addr, len, libc::MAP_FIXED).and_then(|_| {
            std::ptr::copy_nonoverlapping(aside, addr, len);
            match libc::mprotect(addr.cast(), len, libc::PROT_READ) {
                0 => Ok(()),
                _ => Err(std::io::Error::last_os_error()),
            }
        });
        libc::munmap(aside.cast(), len);
        made
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::path::PathBuf;

    /// A recorded map of a new file holding `bytes`.
    fn mapped(dir: &Path, name: &str, bytes: &[u8]) -> (PathBuf, &'static [u8]) {
        let path = dir.join(name);
        std::fs::write(&path, bytes).unwrap();
        let file = std::fs::File::open(&path).unwrap();
        // SAFETY: the tests cut the file short only after detaching it.
        let map = unsafe { memmap2::Mmap::map(&file) }.unwrap();
        let map: &'static memmap2::Mmap = Box::leak(Box::new(map));
        record(&file, map);
        (path, map)
    }

    fn recorded(map: &[u8]) -> bool {
        mappings().iter().any(|m| m.addr == map.as_ptr() as usize)
    }

    /// The permissions and the inode of the mapping that holds `at`.
    #[cfg(target_os = "linux")]
    fn mapping_at(at: *const u8) -> (String, String) {
        let maps = std::fs::read_to_string("/proc/self/maps").unwrap();
        for line in maps.lines() {
            let mut fields = line.split_whitespace();
            let (start, end) = fields.next().unwrap().split_once('-').unwrap();
            let range = usize::from_str_radix(start, 16).unwrap()..usize::from_str_radix(end, 16).unwrap();
            if range.contains(&(at as usize)) {
                let permissions = fields.next().unwrap().to_string();
                return (permissions, fields.nth(2).unwrap().to_string());
            }
        }
        panic!("nothing is mapped at {at:p}");
    }

    /// Three pages and a part, so that a cut file leaves whole pages behind it.
    fn pattern() -> Vec<u8> {
        (0..3 * 65536 + 5).map(|i| (i % 251) as u8).collect()
    }

    #[test]
    fn a_detached_map_keeps_its_bytes_when_the_file_is_cut_short() {
        let dir = tempfile::tempdir().unwrap();
        let bytes = pattern();
        // Each name of the file: its own, a symlink, a hard link, another spelling.
        for (i, name) in ["itself", "symlink", "hard link", "spelling"].into_iter().enumerate() {
            let (path, map) = mapped(dir.path(), &format!("w{i}"), &bytes);
            let other = dir.path().join(format!("other{i}"));
            let by = match name {
                "itself" => path.clone(),
                "symlink" => {
                    std::os::unix::fs::symlink(&path, &other).unwrap();
                    other
                }
                "hard link" => {
                    std::fs::hard_link(&path, &other).unwrap();
                    other
                }
                _ => dir.path().join(".").join(format!("w{i}")),
            };
            assert!(recorded(map), "{name}");
            detach(&by);
            assert!(!recorded(map), "{name}");
            std::fs::write(&by, b"new").unwrap();
            assert!(map == bytes, "{name}");
            assert_eq!(std::fs::read(&path).unwrap(), b"new", "{name}");
            #[cfg(target_os = "linux")]
            assert_eq!(mapping_at(map.as_ptr()), ("r--p".to_string(), "0".to_string()), "{name}");
        }
    }

    #[test]
    fn every_map_of_the_file_is_detached_and_no_other() {
        let dir = tempfile::tempdir().unwrap();
        let bytes = pattern();
        let (path, first) = mapped(dir.path(), "w", &bytes);
        let file = std::fs::File::open(&path).unwrap();
        // SAFETY: as in `mapped`.
        let second = unsafe { memmap2::Mmap::map(&file) }.unwrap();
        let second: &'static memmap2::Mmap = Box::leak(Box::new(second));
        record(&file, second);
        let (_, other) = mapped(dir.path(), "other", &bytes);
        let (_, empty) = mapped(dir.path(), "empty", b"");
        assert!(!recorded(empty));

        detach(dir.path().join("missing"));
        detach(&path);
        assert!(!recorded(first) && !recorded(second) && recorded(other));
        std::fs::write(&path, b"").unwrap();
        assert!(first == bytes && second[..] == bytes);
    }

    /// Reading past the new end would be the bus error this is here to prevent.
    #[test]
    fn a_file_already_cut_short_is_copied_as_far_as_it_goes() {
        let dir = tempfile::tempdir().unwrap();
        let bytes = pattern();
        let (path, map) = mapped(dir.path(), "w", &bytes);
        std::fs::OpenOptions::new().write(true).open(&path).unwrap().set_len(10).unwrap();
        detach(&path);
        assert!(map[..10] == bytes[..10]);
        assert!(map[10..].iter().all(|&b| b == 0));
    }
}
