// M18b: Name mapping conventions + transpose rules

use std::collections::HashMap;

#[cfg(feature = "interop-hub")]
use regex_lite::Regex;

// ─────────────────────────────────────────────────────────────────────────────
// Standard HuggingFace → NSL name mappings
// ─────────────────────────────────────────────────────────────────────────────

const NAME_MAPPINGS: &[(&str, &str)] = &[
    ("self_attn", "attention"),
    ("mlp.gate_proj", "ffn.gate"),
    ("mlp.up_proj", "ffn.up"),
    ("mlp.down_proj", "ffn.down"),
    ("embed_tokens", "embedding"),
    ("lm_head", "head"),
    ("input_layernorm", "norm1"),
    ("post_attention_layernorm", "norm2"),
    ("model.", ""),  // strip common "model." prefix
];

// ─────────────────────────────────────────────────────────────────────────────
// map_hf_name: HuggingFace name → NSL field path
// ─────────────────────────────────────────────────────────────────────────────

/// Map a HuggingFace parameter name to an NSL model field path.
///
/// Applies user overrides first, then standard substitutions, then converts
/// `layers.N.` patterns to `layers[N].` using regex.
pub fn map_hf_name(hf_name: &str, overrides: &HashMap<String, String>) -> String {
    // 1. User overrides take precedence
    if let Some(mapped) = overrides.get(hf_name) {
        return mapped.clone();
    }

    // 2. Apply standard substitutions sequentially
    let mut result = hf_name.to_string();
    for &(from, to) in NAME_MAPPINGS {
        result = result.replace(from, to);
    }

    // 3. Convert layers.N. → layers[N].
    #[cfg(feature = "interop-hub")]
    {
        let re = Regex::new(r"layers\.(\d+)\.").unwrap();
        result = re.replace_all(&result, "layers[$1].").to_string();
    }

    result
}

// ─────────────────────────────────────────────────────────────────────────────
// Tests
// ─────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn no_overrides() -> HashMap<String, String> {
        HashMap::new()
    }

    #[test]
    fn test_map_hf_name_basic() {
        let result = map_hf_name("model.layers.0.self_attn.q_proj.weight", &no_overrides());
        assert_eq!(result, "layers[0].attention.q_proj.weight");
    }

    #[test]
    fn test_map_hf_name_embedding() {
        let result = map_hf_name("model.embed_tokens.weight", &no_overrides());
        assert_eq!(result, "embedding.weight");
    }

    #[test]
    fn test_map_hf_name_with_override() {
        let mut overrides = HashMap::new();
        overrides.insert(
            "model.embed_tokens.weight".to_string(),
            "my_custom_embedding.weight".to_string(),
        );
        let result = map_hf_name("model.embed_tokens.weight", &overrides);
        assert_eq!(result, "my_custom_embedding.weight");
    }

    #[test]
    fn test_layer_index_conversion() {
        let result = map_hf_name("model.layers.5.mlp.gate_proj.weight", &no_overrides());
        assert_eq!(result, "layers[5].ffn.gate.weight");
    }

    #[test]
    fn test_map_hf_name_lm_head() {
        let result = map_hf_name("lm_head.weight", &no_overrides());
        assert_eq!(result, "head.weight");
    }

    #[test]
    fn test_map_hf_name_layernorm() {
        let result = map_hf_name("model.layers.2.input_layernorm.weight", &no_overrides());
        assert_eq!(result, "layers[2].norm1.weight");
    }

}
