//! Paths to the CPDT calibration weights for the tests that load them.

use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::{Path, PathBuf};

#[path = "cpdt_fixture.rs"]
pub mod cpdt_fixture;

/// The named fixture's file. `calib_tiny` is the committed one; the others are
/// generated into `target/tmp` on first use and reused after that. The file
/// name carries a hash of the generator's source, so editing the generator
/// never leaves a test reading an old file.
pub fn fixture_file(name: &str) -> PathBuf {
    if name == "calib_tiny" {
        return Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/cpdt_calibration/calib_tiny.safetensors");
    }
    let mut h = DefaultHasher::new();
    include_str!("cpdt_fixture.rs").hash(&mut h);
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"));
    let path = dir.join(format!("{name}-{:016x}.safetensors", h.finish()));
    if !path.is_file() {
        // Tests run in parallel, in threads and in processes: write under a
        // private name and rename, so nobody reads a partial file.
        let tmp = tempfile::NamedTempFile::new_in(dir).unwrap();
        std::fs::write(tmp.path(), cpdt_fixture::fixture_bytes(name)).unwrap();
        tmp.persist(&path).unwrap();
    }
    path
}
