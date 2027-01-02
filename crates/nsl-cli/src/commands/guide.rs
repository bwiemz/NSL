use serde::Serialize;

use crate::args::CliOutputFormat;

struct GuideTopic {
    name: &'static str,
    title: &'static str,
    summary: &'static str,
    body: &'static str,
}

const TOPICS: &[GuideTopic] = &[
    GuideTopic {
        name: "quickstart",
        title: "NeuralScript Quickstart",
        summary: "Project setup, canonical Tensor/param/buffer syntax, and Write-This/Not table.",
        body: include_str!("../guides/quickstart.md"),
    },
    GuideTopic {
        name: "tensors",
        title: "Tensors, Shapes & DTypes",
        summary: "Canonical Tensor<[B, S, D], bf16>, bounded dims, dtypes, and explicit .to() casts.",
        body: include_str!("../guides/tensors.md"),
    },
    GuideTopic {
        name: "models",
        title: "Models, Parameters & Buffers",
        summary: "Explicit `param` and `buffer` field modifiers on models and submodules.",
        body: include_str!("../guides/models.md"),
    },
    GuideTopic {
        name: "effects",
        title: "Effects & Capabilities (needs / provide)",
        summary: "Post-return `needs { Io, Fs, ... }` contracts and local `provide { ... }:` blocks.",
        body: include_str!("../guides/effects.md"),
    },
    GuideTopic {
        name: "errors",
        title: "Error Handling (fails / ? / catch / ?? / fail)",
        summary: "Typed failure propagation, catch arms, optional coalescing, and fail statements.",
        body: include_str!("../guides/errors.md"),
    },
    GuideTopic {
        name: "training",
        title: "Training Loop & Autodiff Scopes",
        summary: "Unified `train(...)` with `step(batch): return loss`, `with grad:`, and `with no_grad:`.",
        body: include_str!("../guides/training.md"),
    },
    GuideTopic {
        name: "ownership",
        title: "Ownership, Borrowing (&T) & FBIP",
        summary: "Read-only `&T` borrows, E0420 mutation protection, FBIP, and `--linear-types`.",
        body: include_str!("../guides/ownership.md"),
    },
    GuideTopic {
        name: "interop",
        title: "Safetensors, Checkpoints & Data Files",
        summary: "`save_safetensors`/`load_safetensors`, `model_save`/`model_load`, and runtime `str` paths.",
        body: include_str!("../guides/interop.md"),
    },
    GuideTopic {
        name: "syntax",
        title: "Canonical NSL Grammar & Syntax Card",
        summary: "Full R2 declaration syntax card and diagnostic code index.",
        body: include_str!("../guides/syntax.md"),
    },
];

#[derive(Serialize)]
struct GuideTopicJson<'a> {
    topic: &'a str,
    title: &'a str,
    summary: &'a str,
    content: &'a str,
}

#[derive(Serialize)]
struct GuideIndexItem<'a> {
    topic: &'a str,
    title: &'a str,
    summary: &'a str,
}

pub(crate) fn run(topic: Option<&str>, format: CliOutputFormat) {
    let Some(name) = topic.filter(|t| !t.eq_ignore_ascii_case("list")) else {
        match format {
            CliOutputFormat::Json => {
                let list: Vec<GuideIndexItem<'_>> = TOPICS
                    .iter()
                    .map(|t| GuideIndexItem {
                        topic: t.name,
                        title: t.title,
                        summary: t.summary,
                    })
                    .collect();
                println!("{}", serde_json::to_string_pretty(&list).unwrap_or_default());
            }
            CliOutputFormat::Compact => {
                for t in TOPICS {
                    println!("{}: {}", t.name, t.summary);
                }
            }
            CliOutputFormat::Tty => {
                println!("Available NeuralScript guides (`nsl guide <topic>`):\n");
                for t in TOPICS {
                    println!("  {:<12} {} — {}", t.name, t.title, t.summary);
                }
            }
        }
        return;
    };

    let key = name.trim().to_ascii_lowercase();
    if let Some(found) = TOPICS.iter().find(|t| t.name == key) {
        match format {
            CliOutputFormat::Json => {
                let payload = GuideTopicJson {
                    topic: found.name,
                    title: found.title,
                    summary: found.summary,
                    content: found.body,
                };
                println!(
                    "{}",
                    serde_json::to_string_pretty(&payload).unwrap_or_default()
                );
            }
            CliOutputFormat::Compact => {
                println!("# {} ({})\n{}", found.title, found.name, found.summary);
            }
            CliOutputFormat::Tty => {
                print!("{}", found.body);
            }
        }
    } else {
        let valid: Vec<&str> = TOPICS.iter().map(|t| t.name).collect();
        if format == CliOutputFormat::Json {
            println!(
                "{{\"error\":\"unknown guide topic\",\"topic\":{},\"available\":{}}}",
                serde_json::to_string(&key).unwrap_or_default(),
                serde_json::to_string(&valid).unwrap_or_default(),
            );
        } else {
            eprintln!(
                "error: unknown guide topic `{name}`\nAvailable topics: {}",
                valid.join(", ")
            );
        }
        std::process::exit(1);
    }
}
