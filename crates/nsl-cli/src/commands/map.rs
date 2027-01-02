use serde::Serialize;

use crate::args::CliOutputFormat;
use crate::{resolver, stdlib_reference};

#[derive(Clone, Serialize)]
pub(crate) struct MapSymbol {
    pub(crate) name: String,
    pub(crate) module: String,
    pub(crate) kind: String,
    pub(crate) signature: String,
    pub(crate) effects: String,
    pub(crate) doc: String,
}

pub(crate) fn collect_all_symbols() -> Vec<MapSymbol> {
    let mut out = Vec::new();
    for b in nsl_semantic::builtins::builtin_docs() {
        out.push(MapSymbol {
            name: b.name.to_string(),
            module: format!("builtin.{}", b.category),
            kind: "builtin".to_string(),
            signature: b.signature.to_string(),
            effects: b.effects.to_string(),
            doc: b.summary.to_string(),
        });
    }

    if let Some(root) = resolver::stdlib_roots().into_iter().next()
        && let Ok(mods) = stdlib_reference::collect_modules(&root)
    {
        for m in mods {
            for e in m.entries {
                let raw_name = extract_entry_name(&e.signature);
                let kind = if e.signature.starts_with("model ") {
                    "model"
                } else {
                    "fn"
                };
                out.push(MapSymbol {
                    name: raw_name.clone(),
                    module: m.path.clone(),
                    kind: kind.to_string(),
                    signature: e.signature.clone(),
                    effects: extract_effects(&e.signature),
                    doc: e.docs.join(" "),
                });
                for child in e.children {
                    if child.signature.starts_with("fn ") {
                        let cname = extract_entry_name(&child.signature);
                        out.push(MapSymbol {
                            name: format!("{raw_name}.{cname}"),
                            module: m.path.clone(),
                            kind: "method".to_string(),
                            signature: child.signature.clone(),
                            effects: extract_effects(&child.signature),
                            doc: child.docs.join(" "),
                        });
                    }
                }
            }
        }
    }
    out
}

fn extract_entry_name(sig: &str) -> String {
    let trimmed = sig
        .trim_start_matches("fn ")
        .trim_start_matches("model ");
    trimmed
        .split('(')
        .next()
        .unwrap_or(trimmed)
        .trim()
        .to_string()
}

fn extract_effects(sig: &str) -> String {
    if let Some(idx) = sig.find("needs {")
        && let Some(end) = sig[idx..].find('}')
    {
        return sig[idx + 7..idx + end].trim().to_string();
    }
    "Pure".to_string()
}

fn matches_pattern(sym: &MapSymbol, pat: &str) -> bool {
    let p = pat.trim().to_ascii_lowercase();
    if p.is_empty() || p == "*" {
        return true;
    }
    // Support simple `*` glob or multi-token signature match (`Tensor -> Tensor`)
    if p.contains('*') {
        let parts: Vec<&str> = p.split('*').filter(|s| !s.is_empty()).collect();
        let hay = format!(
            "{} {} {}",
            sym.name.to_ascii_lowercase(),
            sym.signature.to_ascii_lowercase(),
            sym.doc.to_ascii_lowercase()
        );
        return parts.iter().all(|part| hay.contains(part));
    }
    if p.contains("->") {
        let tokens: Vec<&str> = p
            .split("->")
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        let sig_lc = sym.signature.to_ascii_lowercase();
        if let Some((lhs, rhs)) = sig_lc.split_once("->") {
            let lhs_ok = tokens.first().is_none_or(|t| lhs.contains(t));
            let rhs_ok = tokens.get(1).is_none_or(|t| rhs.contains(t));
            return lhs_ok && rhs_ok;
        }
        return false;
    }
    sym.name.to_ascii_lowercase().contains(&p)
        || sym.signature.to_ascii_lowercase().contains(&p)
        || sym.module.to_ascii_lowercase().contains(&p)
        || sym.doc.to_ascii_lowercase().contains(&p)
}

pub(crate) fn run(
    sig: Option<&str>,
    module_filter: Option<&str>,
    effect_filter: Option<&str>,
    format: CliOutputFormat,
) {
    let all = collect_all_symbols();
    let matches: Vec<MapSymbol> = all
        .into_iter()
        .filter(|s| sig.is_none_or(|p| matches_pattern(s, p)))
        .filter(|s| {
            module_filter.is_none_or(|m| {
                s.module
                    .to_ascii_lowercase()
                    .contains(&m.to_ascii_lowercase())
            })
        })
        .filter(|s| {
            effect_filter.is_none_or(|e| {
                s.effects
                    .to_ascii_lowercase()
                    .contains(&e.to_ascii_lowercase())
            })
        })
        .collect();

    use std::io::Write as _;
    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    match format {
        CliOutputFormat::Json => {
            let _ = writeln!(
                out,
                "{}",
                serde_json::to_string_pretty(&matches).unwrap_or_default()
            );
        }
        CliOutputFormat::Compact => {
            for m in &matches {
                if writeln!(out, "{} [{}] ({}): {}", m.name, m.module, m.effects, m.signature).is_err() {
                    return;
                }
            }
        }
        CliOutputFormat::Tty => {
            if matches.is_empty() {
                let _ = writeln!(out, "No matching symbols found.");
                return;
            }
            for m in &matches {
                if writeln!(out, "{}  [{} | {}]", m.signature, m.module, m.effects).is_err() {
                    return;
                }
                if !m.doc.is_empty() && writeln!(out, "    {}", m.doc).is_err() {
                    return;
                }
            }
            let _ = writeln!(out, "\n{} symbol(s) matched.", matches.len());
        }
    }
}
