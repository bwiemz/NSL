use crate::args::CliOutputFormat;
use crate::commands::map;

pub(crate) fn run(symbol: Option<&str>, docs: Option<&str>, format: CliOutputFormat) {
    let query = docs.or(symbol);
    let Some(target) = query.map(str::trim).filter(|s| !s.is_empty()) else {
        if format == CliOutputFormat::Json {
            println!("{{\"error\":\"specify a symbol with `nsl show --docs <symbol>`\"}}");
        } else {
            eprintln!("error: specify a symbol with `nsl show --docs <symbol>`");
        }
        std::process::exit(1);
    };

    let all = map::collect_all_symbols();
    let lower = target.to_ascii_lowercase();
    let exact: Vec<_> = all
        .iter()
        .filter(|s| {
            s.name.eq_ignore_ascii_case(target)
                || format!("{}.{}", s.module, s.name).eq_ignore_ascii_case(target)
        })
        .cloned()
        .collect();
    let hits = if exact.is_empty() {
        all.into_iter()
            .filter(|s| s.name.to_ascii_lowercase().contains(&lower))
            .collect::<Vec<_>>()
    } else {
        exact
    };

    if hits.is_empty() {
        if format == CliOutputFormat::Json {
            println!(
                "{{\"error\":\"symbol not found\",\"symbol\":{}}}",
                serde_json::to_string(target).unwrap_or_default()
            );
        } else {
            eprintln!("error: symbol `{target}` not found in builtins or stdlib");
        }
        std::process::exit(1);
    }

    match format {
        CliOutputFormat::Json => {
            println!("{}", serde_json::to_string_pretty(&hits).unwrap_or_default());
        }
        CliOutputFormat::Compact => {
            for h in &hits {
                println!(
                    "{} [{}] ({}): {} — {}",
                    h.name, h.module, h.effects, h.signature, h.doc
                );
            }
        }
        CliOutputFormat::Tty => {
            for (idx, h) in hits.iter().enumerate() {
                if idx > 0 {
                    println!("---");
                }
                println!("{} ({})", h.name, h.module);
                println!("  Signature: {}", h.signature);
                println!("  Effects:   {}", h.effects);
                if !h.doc.is_empty() {
                    println!("  Docs:      {}", h.doc);
                }
            }
        }
    }
}
