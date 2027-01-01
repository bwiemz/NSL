//! The files this process keeps mapped, and what a writer does before it
//! truncates one. Truncating takes the file's pages away, so the next read of a
//! map of it is a bus error. [`detach`] first copies the file's bytes into a
//! file with no name and maps that over every map of the file, at the same
//! address and in one step: the tensors that point into it keep their values,
//! and the writer then runs as it would have.
//!
//! Another process may be truncating the file too, so the bytes are read from
//! the file and never through a map. Where a map's whole length cannot be read,
//! the map is left as it is.
//!
//! Windows refuses to truncate a mapped file, so there is nothing to do there.
//!
//! Every runtime writer that truncates a file calls [`detach`] first. Appending
//! and renaming over a file leave its maps whole and need no call.

use std::fs::File;
use std::path::Path;
#[cfg(unix)]
use std::time::SystemTime;

/// One mapped file.
#[cfg(unix)]
struct Mapped {
    /// Its device and inode, which every name of it leads to.
    id: (u64, u64),
    /// What the bytes are read from. `None` past [`HANDLES`]: they are then
    /// read through the path that is about to be written.
    handle: Option<File>,
    maps: Vec<Map>,
}

/// One map of a file from its first byte, there for as long as the process is.
#[cfg(unix)]
struct Map {
    bytes: &'static [u8],
    /// For a map `load_mmap` made, when the file had last been written: the map
    /// is handed out again while that stands.
    written: Option<SystemTime>,
}

/// The most files kept open: a process may map more files than it may hold open.
#[cfg(unix)]
const HANDLES: usize = 64;

/// A soft limit of the process; no limit where there is none to read.
#[cfg(unix)]
fn limit_of(resource: impl FnOnce(&mut libc::rlimit) -> libc::c_int) -> libc::rlim_t {
    let mut limit = libc::rlimit { rlim_cur: libc::RLIM_INFINITY, rlim_max: libc::RLIM_INFINITY };
    if resource(&mut limit) != 0 {
        return libc::RLIM_INFINITY;
    }
    limit.rlim_cur
}

/// [`HANDLES`], or an eighth of the descriptor limit where that is fewer.
#[cfg(unix)]
fn handles() -> usize {
    // SAFETY: a struct to fill.
    let open = limit_of(|limit| unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, limit) });
    (open / 8).min(HANDLES as libc::rlim_t) as usize
}

#[cfg(unix)]
static MAPPED: std::sync::Mutex<Vec<Mapped>> = std::sync::Mutex::new(Vec::new());

#[cfg(unix)]
fn mapped() -> std::sync::MutexGuard<'static, Vec<Mapped>> {
    MAPPED.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

#[cfg(unix)]
fn identity(of: std::io::Result<std::fs::Metadata>) -> Option<(u64, u64)> {
    use std::os::unix::fs::MetadataExt;
    of.ok().map(|found| (found.dev(), found.ino()))
}

#[cfg(unix)]
fn add(mapped: &mut Vec<Mapped>, file: File, map: Map) {
    // An empty map is never read.
    if map.bytes.is_empty() {
        return;
    }
    let Some(id) = identity(file.metadata()) else { return };
    match mapped.iter_mut().find(|m| m.id == id) {
        Some(known) => known.maps.push(map),
        None => {
            let open = mapped.iter().filter(|m| m.handle.is_some()).count();
            let handle = (open < handles()).then_some(file);
            mapped.push(Mapped { id, handle, maps: vec![map] });
        }
    }
}

/// Record `map`, a read-only map of `file` from its first byte. An entry must
/// not outlive its mapping, so only a `'static` one is taken.
pub(crate) fn record(file: File, map: &'static [u8]) {
    #[cfg(unix)]
    add(&mut mapped(), file, Map { bytes: map, written: None });
    #[cfg(not(unix))]
    let _ = (file, map);
}

/// The bytes `load_mmap` gives out for `file`, of which `map` is a new map.
/// Where an earlier call's map is of the same file, as long and not written
/// since, and no writer has detached it, that one serves again and `map` is
/// dropped. Otherwise `map` is recorded and kept for the life of the process.
pub(crate) fn load(file: File, map: memmap2::Mmap) -> &'static [u8] {
    #[cfg(unix)]
    let mut mapped = mapped();
    #[cfg(unix)]
    let written = file.metadata().and_then(|found| found.modified()).ok();
    #[cfg(unix)]
    if let Some(id) = identity(file.metadata())
        && let Some(earlier) = mapped
            .iter()
            .filter(|m| m.id == id)
            .flat_map(|m| &m.maps)
            .find(|m| written.is_some() && m.written == written && m.bytes.len() == map.len())
    {
        return earlier.bytes;
    }
    let kept: &'static memmap2::Mmap = Box::leak(Box::new(map));
    #[cfg(unix)]
    add(&mut mapped, file, Map { bytes: kept, written });
    #[cfg(not(unix))]
    let _ = file;
    kept
}

/// Call before truncating the file at `path`. Every recorded map of the file
/// that `path` leads to becomes a private map of a copy. Where a copy cannot be
/// made, the program stops, with the file as it was.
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
    use std::os::unix::fs::FileExt;
    let mut mapped = mapped();
    if mapped.is_empty() {
        return Ok(());
    }
    // A path that leads to no file has no map behind it.
    let Some(id) = identity(std::fs::metadata(path)) else { return Ok(()) };
    let Some(at) = mapped.iter().position(|m| m.id == id) else { return Ok(()) };
    let Mapped { handle, maps, .. } = &mut mapped[at];
    let reopened;
    let file = match handle {
        Some(file) => file,
        None => {
            reopened = File::open(path);
            match &reopened {
                Ok(file) if identity(file.metadata()) == Some(id) => file,
                // Nothing to read it by: the maps stay as they are.
                _ => return Ok(()),
            }
        }
    };
    // Shortest first: one copy grows to serve each map that can be read whole.
    maps.sort_by_key(|m| m.bytes.len());
    let copy = nameless_file()?;
    let mut buffer = vec![0; 1 << 20];
    let (mut copied, mut done) = (0, 0);
    // Writing past this limit raises a signal that ends the program unsaid.
    // SAFETY: a struct to fill.
    let file_size = limit_of(|limit| unsafe { libc::getrlimit(libc::RLIMIT_FSIZE, limit) });
    'maps: for map in maps.iter() {
        if map.bytes.len() as libc::rlim_t > file_size {
            return Err(std::io::Error::other("the copy is over the file-size limit (ulimit -f)"));
        }
        while copied < map.bytes.len() {
            let part = &mut buffer[..(map.bytes.len() - copied).min(1 << 20)];
            // Cut short by another process: this map and the longer ones stay.
            if file.read_exact_at(part, copied as u64).is_err() {
                break 'maps;
            }
            copy.write_all_at(part, copied as u64)?;
            copied += part.len();
        }
        // SAFETY: a recorded map is a whole mapping of a file, and `copy` now
        // holds as many bytes.
        unsafe { map_over(map.bytes, &copy)? };
        done += 1;
    }
    maps.drain(..done);
    if maps.is_empty() {
        mapped.swap_remove(at);
    }
    Ok(())
}

/// Map the first bytes of `copy` over `map`, private and read-only, in one step:
/// a thread reading `map` meanwhile finds the same bytes before and after.
///
/// # Safety
/// `map` is a whole mapping of its own, and `copy` is at least as long.
#[cfg(unix)]
unsafe fn map_over(map: &'static [u8], copy: &File) -> std::io::Result<()> {
    use std::os::fd::AsRawFd;
    let at = map.as_ptr().cast_mut().cast::<libc::c_void>();
    let flags = libc::MAP_PRIVATE | libc::MAP_FIXED;
    // SAFETY: the caller says `at..at + len` is this map's alone.
    let made = unsafe { libc::mmap(at, map.len(), libc::PROT_READ, flags, copy.as_raw_fd(), 0) };
    if made == libc::MAP_FAILED {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

/// A new file with no name, in memory.
#[cfg(any(target_os = "linux", target_os = "android"))]
fn nameless_file() -> std::io::Result<File> {
    use std::os::fd::FromRawFd;
    // SAFETY: the name is a C string.
    let fd = unsafe { libc::memfd_create(c"nsl-mapped".as_ptr(), libc::MFD_CLOEXEC) };
    if fd < 0 {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: a new descriptor that nothing else owns.
    Ok(unsafe { File::from_raw_fd(fd) })
}

/// A new file with no name, in the temporary directory.
#[cfg(all(unix, not(any(target_os = "linux", target_os = "android"))))]
fn nameless_file() -> std::io::Result<File> {
    tempfile::tempfile()
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::io::Write;
    use std::path::PathBuf;

    /// A new map of the file at `path`.
    fn map_of(path: &Path) -> (File, memmap2::Mmap) {
        let file = File::open(path).unwrap();
        // SAFETY: the tests read no map past the end of its file.
        let map = unsafe { memmap2::Mmap::map(&file) }.unwrap();
        (file, map)
    }

    /// What `load_mmap` would give out for `path`.
    fn loaded(path: &Path) -> &'static [u8] {
        let (file, map) = map_of(path);
        load(file, map)
    }

    /// A map of `path` recorded as the weights files are.
    fn recorded_map(path: &Path) -> &'static [u8] {
        let (file, map) = map_of(path);
        let map: &'static memmap2::Mmap = Box::leak(Box::new(map));
        record(file, map);
        map
    }

    /// A new file holding `bytes`, and its `load_mmap` map.
    fn mapped_file(dir: &Path, name: &str, bytes: &[u8]) -> (PathBuf, &'static [u8]) {
        let path = dir.join(name);
        std::fs::write(&path, bytes).unwrap();
        let map = loaded(&path);
        (path, map)
    }

    fn recorded(map: &[u8]) -> bool {
        mapped().iter().flat_map(|m| &m.maps).any(|m| m.bytes.as_ptr() == map.as_ptr())
    }

    fn set_len(path: &Path, len: usize) {
        std::fs::OpenOptions::new().write(true).open(path).unwrap().set_len(len as u64).unwrap();
    }

    /// The permissions, inode and path of the mapping that holds `at`.
    #[cfg(target_os = "linux")]
    fn mapping_at(at: *const u8) -> (String, String, String) {
        let maps = std::fs::read_to_string("/proc/self/maps").unwrap();
        for line in maps.lines() {
            let mut fields = line.split_whitespace();
            let (start, end) = fields.next().unwrap().split_once('-').unwrap();
            let range = usize::from_str_radix(start, 16).unwrap()..usize::from_str_radix(end, 16).unwrap();
            if range.contains(&(at as usize)) {
                let permissions = fields.next().unwrap().to_string();
                let inode = fields.nth(2).unwrap().to_string();
                return (permissions, inode, fields.next().unwrap_or("").to_string());
            }
        }
        panic!("nothing is mapped at {at:p}");
    }

    /// Whether `map` is now a private, read-only map of a copy.
    #[cfg(target_os = "linux")]
    fn is_a_copy(map: &[u8]) -> bool {
        let (permissions, _, path) = mapping_at(map.as_ptr());
        permissions == "r--p" && path.starts_with("/memfd:nsl-mapped")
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
            let (path, map) = mapped_file(dir.path(), &format!("w{i}"), &bytes);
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
            assert!(is_a_copy(map), "{name}");
        }
    }

    #[test]
    fn every_map_of_the_file_is_detached_into_one_copy_and_no_other() {
        let dir = tempfile::tempdir().unwrap();
        let bytes = pattern();
        let (path, first) = mapped_file(dir.path(), "w", &bytes);
        let second = recorded_map(&path);
        assert_ne!(first.as_ptr(), second.as_ptr());
        let (_, other) = mapped_file(dir.path(), "other", &bytes);
        let (_, empty) = mapped_file(dir.path(), "empty", b"");
        assert!(!recorded(empty));

        detach(dir.path().join("missing"));
        detach(&path);
        assert!(!recorded(first) && !recorded(second) && recorded(other));
        std::fs::write(&path, b"").unwrap();
        assert!(first == bytes && second == bytes);
        #[cfg(target_os = "linux")]
        assert_eq!(mapping_at(first.as_ptr()).1, mapping_at(second.as_ptr()).1);
    }

    /// Reading through the map would be the bus error this is here to prevent,
    /// and zeros in place of the missing bytes would be wrong values.
    #[test]
    fn a_map_is_left_as_it_is_where_its_whole_length_cannot_be_read() {
        let dir = tempfile::tempdir().unwrap();
        let bytes = pattern();
        let (path, short) = mapped_file(dir.path(), "w", &bytes);
        let mut file = std::fs::OpenOptions::new().append(true).open(&path).unwrap();
        file.write_all(&bytes).unwrap();
        let long = loaded(&path);
        assert_eq!(long.len(), 2 * bytes.len());

        // Another process cuts the file below both maps.
        set_len(&path, 10);
        detach(&path);
        assert!(recorded(short) && recorded(long));
        assert!(short[..10] == bytes[..10]);
        #[cfg(target_os = "linux")]
        assert!(!is_a_copy(short) && !is_a_copy(long));

        // Between the two, the shorter map is copied and the longer one stays.
        std::fs::write(&path, [&bytes[..], &bytes[..100]].concat()).unwrap();
        detach(&path);
        assert!(!recorded(short) && recorded(long));
        assert!(short == bytes && long[..bytes.len()] == bytes);
        #[cfg(target_os = "linux")]
        assert!(is_a_copy(short) && !is_a_copy(long));

        std::fs::write(&path, [&bytes[..], &bytes[..]].concat()).unwrap();
        detach(&path);
        assert!(!recorded(long));
        std::fs::write(&path, b"").unwrap();
        assert!(short == bytes && long[bytes.len()..] == bytes);
    }

    #[test]
    fn load_mmap_hands_out_its_earlier_map_of_the_same_file_only() {
        let dir = tempfile::tempdir().unwrap();
        let bytes = pattern();
        let (path, first) = mapped_file(dir.path(), "w", &bytes);
        assert_eq!(loaded(&path).as_ptr(), first.as_ptr());
        // A weights file's map is not handed out.
        let weights = dir.path().join("weights");
        std::fs::write(&weights, &bytes).unwrap();
        let bound = recorded_map(&weights);
        assert_ne!(loaded(&weights).as_ptr(), bound.as_ptr());

        // Written in place and as long.
        let mut file = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
        file.write_all(b"in place").unwrap();
        // The clock may not have moved since the file was made.
        file.set_modified(std::time::UNIX_EPOCH).unwrap();
        let rewritten = loaded(&path);
        assert!(rewritten.as_ptr() != first.as_ptr() && rewritten.starts_with(b"in place"));
        assert_eq!(loaded(&path).as_ptr(), rewritten.as_ptr());

        // Grown.
        set_len(&path, bytes.len() + 1);
        let grown = loaded(&path);
        assert!(grown.as_ptr() != first.as_ptr() && grown.len() == bytes.len() + 1);

        // Saved over: the detached maps keep what the file held.
        detach(&path);
        std::fs::write(&path, &bytes).unwrap();
        let saved = loaded(&path);
        assert!(saved.as_ptr() != rewritten.as_ptr() && saved == bytes);
        assert!(rewritten.starts_with(b"in place"));

        // Replaced by a rename, as long as before.
        let other = dir.path().join("other");
        std::fs::write(&other, vec![7; bytes.len()]).unwrap();
        std::fs::rename(&other, &path).unwrap();
        let renamed = loaded(&path);
        assert!(renamed.as_ptr() != saved.as_ptr() && renamed[0] == 7 && saved == bytes);
    }

    #[test]
    fn a_file_past_the_open_limit_is_read_through_the_path_written() {
        let dir = tempfile::tempdir().unwrap();
        let bytes = pattern();
        let files: Vec<_> = (0..HANDLES + 16)
            .map(|i| mapped_file(dir.path(), &format!("w{i}"), &bytes))
            .collect();
        assert!(mapped().iter().filter(|m| m.handle.is_some()).count() <= HANDLES);
        let (path, map) = files.last().unwrap();
        let id = identity(std::fs::metadata(path));
        assert!(mapped().iter().any(|m| Some(m.id) == id && m.handle.is_none()));

        detach(path);
        assert!(!recorded(map));
        std::fs::write(path, b"new").unwrap();
        assert!(*map == bytes);
    }
}
