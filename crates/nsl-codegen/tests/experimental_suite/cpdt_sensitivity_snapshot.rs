//! Phase 1 Commit 3 — weights-present regression snapshot.
//!
//! Compares unified scorer output on calib_{tiny, small} against
//! tests/fixtures/cpdt_calibration/expected_weights_present.json.
//!
//! Ignored in Commit 3 and unblocked in Commit 4 after gradient_magnitude_est
//! is verified to read weights in the Some-branch. (The Some-branch already
//! exists today; Commit 4 is a green-flip, not a code-add.)

use std::path::PathBuf;

use nsl_codegen::cpdt_sensitivity::{
    assign_tier, classify_layer_kind, gradient_magnitude_est, layer_of, position_criticality,
    CALIB_ALPHA,
};
use nsl_codegen::cpdt_tier_apply::Tier;
use nsl_codegen::weight_aware::WeightMap;
use serde::Deserialize;

#[derive(Deserialize)]
struct TierEntry {
    name: String,
    tier: String,
}

#[derive(Deserialize)]
struct FixtureSnapshot {
    fixture: String,
    tiers: Vec<TierEntry>,
}

/// Workspace root: CARGO_MANIFEST_DIR is crates/nsl-codegen; go up two.
#[path = "../common/cpdt_fixture_file.rs"]
mod cpdt_fixture_file;
use cpdt_fixture_file::{cpdt_fixture::fixture_bytes, fixture_file};

fn workspace_fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/cpdt_calibration")
}

fn load_expected() -> Vec<FixtureSnapshot> {
    let path = workspace_fixture_dir().join("expected_weights_present.json");
    let json = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("expected_weights_present.json not found at {}: {e}", path.display()));
    serde_json::from_str(&json).expect("expected_weights_present.json parse error")
}

fn n_layers_for(fixture: &str) -> u32 {
    match fixture {
        "calib_tiny" => 2,
        "calib_small" => 8,
        other => panic!("unknown fixture: {other}"),
    }
}

#[test]
fn weights_present_matches_expected_snapshot() {
    let expected = load_expected();
    for fs in &expected {
        let wm = WeightMap::load(&fixture_file(&fs.fixture)).unwrap();
        let n_layers = n_layers_for(&fs.fixture);
        for expected_entry in &fs.tiers {
            let entry = wm
                .get(&expected_entry.name)
                .unwrap_or_else(|| panic!("tensor missing: {}", expected_entry.name));
            let layer = layer_of(&expected_entry.name);
            let kind = classify_layer_kind(&expected_entry.name, layer, n_layers);
            let gm = gradient_magnitude_est(Some(entry));
            let pos = position_criticality(layer, n_layers, CALIB_ALPHA);
            let elts = entry.num_elements.max(1) as f64;
            let score = gm * pos / elts;
            let tier = match assign_tier(score, kind) {
                Tier::High => "high",
                Tier::Medium => "medium",
                Tier::Low => "low",
                Tier::VeryLow => "very_low",
            };
            assert_eq!(
                tier,
                expected_entry.tier,
                "tier mismatch on {}/{}: expected {}, got {}",
                fs.fixture,
                expected_entry.name,
                expected_entry.tier,
                tier
            );
        }
    }
}

/// calib_small is generated and calib_tiny is committed, so this is where a
/// changed generator or random stream shows up. Compared as values, not bytes:
/// `ln` and `cos` come from the platform's math library and may differ in the
/// last bit.
#[test]
fn the_generator_reproduces_the_committed_fixture() {
    let committed = std::fs::read(fixture_file("calib_tiny")).unwrap();
    let generated = fixture_bytes("calib_tiny");
    let committed = safetensors::SafeTensors::deserialize(&committed).unwrap();
    let generated = safetensors::SafeTensors::deserialize(&generated).unwrap();
    assert_eq!(committed.len(), generated.len());
    for (name, want) in committed.tensors() {
        let got = generated.tensor(&name).unwrap();
        assert_eq!(got.shape(), want.shape(), "{name}");
        let f32s = |d: &[u8]| -> Vec<f32> {
            d.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()
        };
        for (i, (g, w)) in f32s(got.data()).iter().zip(f32s(want.data())).enumerate() {
            assert!((g - w).abs() <= 1e-6 * w.abs().max(1e-3), "{name}[{i}]: {g} vs {w}");
        }
    }
}
