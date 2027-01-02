use codespan_reporting::files::{Files, SimpleFiles};
use codespan_reporting::term;
use codespan_reporting::term::termcolor::{ColorChoice, StandardStream};
use std::fmt::Write as _;
use std::io::IsTerminal;

use crate::diagnostic::{Diagnostic, Label, LabelStyle, Level, OutputFormat};
use crate::span::{FileId, Span};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedLocation {
    pub file: String,
    pub line: usize,
    pub col: usize,
    pub start: u32,
    pub end: u32,
}

pub struct SourceMap {
    files: SimpleFiles<String, String>,
    /// When set, [`emit_diagnostic`](Self::emit_diagnostic) renders nothing.
    /// Diagnostics still reach the caller through the frontend's return
    /// values (the module loader returns `Err` on an error-level one), so
    /// this drops only the stderr rendering — for callers that drive the
    /// frontend many times over the same sources, such as the benches.
    quiet: bool,
}

impl SourceMap {
    pub fn new() -> Self {
        Self {
            files: SimpleFiles::new(),
            quiet: false,
        }
    }

    /// A map whose [`emit_diagnostic`](Self::emit_diagnostic) is a no-op.
    pub fn silent() -> Self {
        Self {
            quiet: true,
            ..Self::new()
        }
    }

    pub fn add_file(&mut self, name: String, source: String) -> FileId {
        let id = self.files.add(name, source);
        FileId(id)
    }

    /// Whether `span` names a file in this map and lies within its source.
    /// `emit_diagnostic` prints nothing for a label it cannot locate (the
    /// renderer fails after the header, and its error is swallowed), so a
    /// caller with a span from elsewhere — a source the map never saw, or a
    /// synthesized node — checks this first and falls back to a plain line.
    /// [`Span::DUMMY`] is never contained: it is the synthesized-node marker,
    /// and it happens to be a valid empty range at the start of file 0, so
    /// without this check it would render a caret at `<first file>:1:1`.
    pub fn contains_span(&self, span: Span) -> bool {
        if span == Span::DUMMY {
            return false;
        }
        self.files
            .get(span.file_id.0)
            .map(|f| span.start <= span.end && (span.end.0 as usize) <= f.source().len())
            .unwrap_or(false)
    }

    pub fn emit_diagnostic(&self, diag: &Diagnostic) {
        self.emit_diagnostic_with_format(diag, OutputFormat::Tty);
    }

    pub fn resolve_location(&self, span: Span) -> Option<ResolvedLocation> {
        if !self.contains_span(span) {
            return None;
        }
        let file = self.files.get(span.file_id.0).ok()?;
        let loc = self
            .files
            .location(span.file_id.0, span.start.0 as usize)
            .ok()?;
        Some(ResolvedLocation {
            file: file.name().clone(),
            line: loc.line_number,
            col: loc.column_number,
            start: span.start.0,
            end: span.end.0,
        })
    }

    pub fn emit_diagnostic_with_format(&self, diag: &Diagnostic, format: OutputFormat) {
        if self.quiet {
            return;
        }
        match format {
            OutputFormat::Tty => self.emit_tty(diag),
            OutputFormat::Compact => eprintln!("{}", self.format_diagnostic_compact(diag)),
            OutputFormat::Json => println!("{}", self.format_diagnostic_json(diag)),
        }
    }

    pub fn format_diagnostic_compact(&self, diag: &Diagnostic) -> String {
        let level = match diag.level {
            Level::Error => "error",
            Level::Warning => "warning",
            Level::Info => "info",
        };
        let code_part = match diag.code {
            Some(c) if !c.is_empty() => format!("[{c}]"),
            _ => String::new(),
        };
        let rule_part = if !diag.rule.is_empty() {
            format!(" ({})", diag.rule)
        } else {
            String::new()
        };
        let loc = diag
            .labels
            .iter()
            .find(|l| l.style == LabelStyle::Primary)
            .or_else(|| diag.labels.first())
            .and_then(|l| self.resolve_location(l.span))
            .map(|r| format!("{}:{}:{}: ", r.file, r.line, r.col))
            .unwrap_or_default();
        let mut out = format!("{loc}{level}{code_part}{rule_part}: {}", diag.message);
        if let Some(s) = &diag.suggestion {
            let _ = write!(out, " | fix: {}: `{}`", s.message, s.replacement);
        }
        out
    }

    pub fn format_diagnostic_json(&self, diag: &Diagnostic) -> String {
        let level = match diag.level {
            Level::Error => "error",
            Level::Warning => "warning",
            Level::Info => "info",
        };
        let mut out = String::from("{");
        let _ = write!(out, "\"level\":\"{}\",", level);
        match diag.code {
            Some(c) => {
                let _ = write!(out, "\"code\":\"{}\",", json_escape(c));
            }
            None => out.push_str("\"code\":null,"),
        }
        let _ = write!(out, "\"rule\":\"{}\",", json_escape(diag.rule));
        let _ = write!(out, "\"message\":\"{}\",", json_escape(&diag.message));
        out.push_str("\"spans\":[");
        for (i, label) in diag.labels.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let primary = label.style == LabelStyle::Primary;
            if let Some(loc) = self.resolve_location(label.span) {
                let _ = write!(
                    out,
                    "{{\"file\":\"{}\",\"line\":{},\"col\":{},\"start\":{},\"end\":{},\"label\":\"{}\",\"primary\":{}}}",
                    json_escape(&loc.file),
                    loc.line,
                    loc.col,
                    loc.start,
                    loc.end,
                    json_escape(&label.message),
                    primary
                );
            } else {
                let _ = write!(
                    out,
                    "{{\"file\":null,\"line\":0,\"col\":0,\"start\":{},\"end\":{},\"label\":\"{}\",\"primary\":{}}}",
                    label.span.start.0,
                    label.span.end.0,
                    json_escape(&label.message),
                    primary
                );
            }
        }
        out.push_str("],");
        match &diag.suggestion {
            Some(s) => {
                let _ = write!(
                    out,
                    "\"suggestion\":{{\"message\":\"{}\",\"replacement\":\"{}\",\"start\":{},\"end\":{}}},",
                    json_escape(&s.message),
                    json_escape(&s.replacement),
                    s.span.start.0,
                    s.span.end.0
                );
            }
            None => out.push_str("\"suggestion\":null,"),
        }
        out.push_str("\"notes\":[");
        for (i, note) in diag.notes.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(out, "\"{}\"", json_escape(note));
        }
        out.push_str("]}");
        out
    }

    fn emit_tty(&self, diag: &Diagnostic) {
        let severity = match diag.level {
            Level::Error => codespan_reporting::diagnostic::Severity::Error,
            Level::Warning => codespan_reporting::diagnostic::Severity::Warning,
            Level::Info => codespan_reporting::diagnostic::Severity::Note,
        };

        let mut msg = diag.message.clone();
        if !diag.rule.is_empty() {
            msg = format!("{msg} ({})", diag.rule);
        }
        let mut cs_diag = codespan_reporting::diagnostic::Diagnostic::new(severity)
            .with_message(msg);

        if let Some(code) = diag.code {
            cs_diag = cs_diag.with_code(code);
        }

        let labels: Vec<_> = diag
            .labels
            .iter()
            .map(convert_label)
            .collect();
        cs_diag = cs_diag.with_labels(labels);

        let mut notes = diag.notes.clone();
        if let Some(s) = &diag.suggestion {
            notes.push(format!("help: {}: `{}`", s.message, s.replacement));
        }
        if !notes.is_empty() {
            cs_diag = cs_diag.with_notes(notes);
        }

        // `ColorChoice::Auto` never asks whether stderr is a terminal: on
        // Unix it declines only when `TERM` is unset or "dumb", and on
        // Windows it emits ANSI escapes unconditionally — so a piped
        // `nsl build 2> log` (or a test capturing stderr) got colour codes
        // spliced into `error: …` there. Decide on the stream, not the env.
        let choice = if std::io::stderr().is_terminal() {
            ColorChoice::Auto
        } else {
            ColorChoice::Never
        };
        let writer = StandardStream::stderr(choice);
        let config = term::Config::default();
        // codespan-reporting 0.13: the old `term::emit` is deprecated AND
        // renders through a plain writer (no colour at all); the termcolor
        // stream is a `WriteStyle`, and this entry point keeps the styling.
        let _ = term::emit_to_write_style(&mut writer.lock(), &config, &self.files, &cs_diag);
    }
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

impl Default for SourceMap {
    fn default() -> Self {
        Self::new()
    }
}

fn convert_label(label: &Label) -> codespan_reporting::diagnostic::Label<usize> {
    let style = match label.style {
        LabelStyle::Primary => codespan_reporting::diagnostic::LabelStyle::Primary,
        LabelStyle::Secondary => codespan_reporting::diagnostic::LabelStyle::Secondary,
    };
    codespan_reporting::diagnostic::Label::new(
        style,
        label.span.file_id.0,
        (label.span.start.0 as usize)..(label.span.end.0 as usize),
    )
    .with_message(&label.message)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::span::BytePos;

    #[test]
    fn contains_span_is_file_and_range_membership() {
        let mut map = SourceMap::new();
        let f = map.add_file("a.nsl".into(), "let x = 1\n".into()); // 10 bytes
        let sp = |file: FileId, s: u32, e: u32| Span::new(file, BytePos(s), BytePos(e));
        assert!(map.contains_span(sp(f, 0, 10)));
        assert!(map.contains_span(sp(f, 4, 5)));
        assert!(!map.contains_span(sp(f, 4, 11)), "past the end of the source");
        assert!(!map.contains_span(sp(f, 6, 5)), "inverted range");
        assert!(!map.contains_span(sp(FileId(7), 0, 1)), "file the map never saw");
        assert!(!SourceMap::new().contains_span(Span::DUMMY), "empty map");
        // DUMMY is (file 0, 0..0): a valid empty range in a non-empty map,
        // which must still be refused or a synthesized node renders at 1:1.
        assert!(!map.contains_span(Span::DUMMY), "DUMMY in a map that has file 0");
        assert!(map.contains_span(sp(f, 1, 1)), "a real empty span elsewhere is fine");
    }

    #[test]
    fn format_diagnostic_json_and_compact() {
        let mut map = SourceMap::new();
        let f = map.add_file("test.nsl".into(), "let x: Tensor<[batch=\"B\"], f32> = z\n".into());
        let span = Span::new(f, BytePos(15), BytePos(24));
        let diag = Diagnostic::error("legacy string dimension syntax")
            .with_code("E0201")
            .with_rule("syntax.legacy_string_dim")
            .with_label(span, "use bare symbolic dim `B`")
            .with_suggestion(crate::Suggestion::new(span, "B", "replace with symbolic dimension"));
        let compact = map.format_diagnostic_compact(&diag);
        assert!(compact.contains("test.nsl:1:16: error[E0201] (syntax.legacy_string_dim)"));
        assert!(compact.contains("fix: replace with symbolic dimension: `B`"));
        let json = map.format_diagnostic_json(&diag);
        assert!(json.contains("\"code\":\"E0201\""));
        assert!(json.contains("\"rule\":\"syntax.legacy_string_dim\""));
        assert!(json.contains("\"line\":1,\"col\":16"));
        assert!(json.contains("\"replacement\":\"B\""));
    }
}
