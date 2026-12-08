//! Responsive width detection, text wrapping/truncation, KV blocks, banners, and unified 72-col table/cards.

use std::io::{self, IsTerminal};

use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

use super::{
    CliColorMode, Glyphs, UiContext, style_bold, style_err, style_muted, style_ok, style_title,
    style_warn,
};
use crate::output::StatusTone;

/// Terminal column threshold switching from stacked cards (`< 72`) to aligned tables (`>= 72`).
pub(crate) const CARD_TABLE_BREAKPOINT: usize = 72;

pub(super) fn detect_terminal_width() -> usize {
    if let Ok(cols_raw) = std::env::var("COLUMNS")
        && let Ok(cols) = cols_raw.trim().parse::<usize>()
        && cols >= 30
    {
        return cols;
    }
    if let Some((terminal_size::Width(w), _)) = terminal_size::terminal_size_of(io::stdout()) {
        return usize::from(w).max(36);
    }
    if let Some((terminal_size::Width(w), _)) = terminal_size::terminal_size_of(io::stderr()) {
        return usize::from(w).max(36);
    }
    80
}

pub(super) fn resolve_color(mode: CliColorMode, is_tty: bool) -> bool {
    match mode {
        CliColorMode::Always => true,
        CliColorMode::Never => false,
        CliColorMode::Auto => is_tty && std::env::var_os("NO_COLOR").is_none_or(|v| v.is_empty()),
    }
}

pub(super) fn detect_unicode_support() -> bool {
    if matches!(std::env::var("TERM").as_deref(), Ok("dumb")) {
        return false;
    }
    let locale = std::env::var("LC_ALL")
        .or_else(|_| std::env::var("LANG"))
        .unwrap_or_default();
    let lower = locale.to_ascii_lowercase();
    if lower == "c" || lower == "posix" {
        return false;
    }
    true
}

pub(super) fn resolve_stdout_stderr_color(mode: CliColorMode) -> (bool, bool) {
    (
        resolve_color(mode, io::stdout().is_terminal()),
        resolve_color(mode, io::stderr().is_terminal()),
    )
}

pub(crate) fn display_width(s: &str) -> usize {
    UnicodeWidthStr::width(s)
}

pub(crate) fn truncate_display(s: &str, max_cols: usize, ellipsis: &str) -> String {
    if display_width(s) <= max_cols {
        return s.to_string();
    }
    let ell_w = display_width(ellipsis);
    if max_cols <= ell_w {
        let mut out = String::new();
        let mut used = 0;
        for ch in ellipsis.chars() {
            let cw = ch.width().unwrap_or(0);
            if used + cw > max_cols {
                break;
            }
            used += cw;
            out.push(ch);
        }
        return out;
    }
    let target = max_cols - ell_w;
    let mut used = 0;
    let mut end_byte = 0;
    for (idx, ch) in s.char_indices() {
        let cw = ch.width().unwrap_or(0);
        if used + cw > target {
            break;
        }
        used += cw;
        end_byte = idx + ch.len_utf8();
    }
    let mut out = String::with_capacity(end_byte + ellipsis.len());
    out.push_str(&s[..end_byte]);
    out.push_str(ellipsis);
    out
}

pub(crate) fn pad_plain(s: &str, target_cols: usize, ellipsis: &str) -> String {
    let tr = truncate_display(s, target_cols, ellipsis);
    let w = display_width(&tr);
    if w >= target_cols {
        tr
    } else {
        let mut out = String::with_capacity(tr.len() + (target_cols - w));
        out.push_str(&tr);
        for _ in 0..(target_cols - w) {
            out.push(' ');
        }
        out
    }
}

pub(crate) fn wrap_plain(text: &str, max_cols: usize) -> Vec<String> {
    let cap = max_cols.max(12);
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut cur_w = 0usize;

    for word in text.split_whitespace() {
        let word_w = display_width(word);
        if word_w > cap {
            if !cur.is_empty() {
                out.push(std::mem::take(&mut cur));
                cur_w = 0;
            }
            for chunk in split_oversized_word(word, cap) {
                if display_width(&chunk) == cap {
                    out.push(chunk);
                } else {
                    cur_w = display_width(&chunk);
                    cur = chunk;
                }
            }
            continue;
        }

        let needed = if cur.is_empty() { word_w } else { 1 + word_w };
        if cur_w + needed <= cap {
            if !cur.is_empty() {
                cur.push(' ');
                cur_w += 1;
            }
            cur.push_str(word);
            cur_w += word_w;
        } else {
            out.push(std::mem::take(&mut cur));
            cur = word.to_string();
            cur_w = word_w;
        }
    }

    if !cur.is_empty() || out.is_empty() {
        out.push(cur);
    }
    out
}

fn split_oversized_word(word: &str, max_cols: usize) -> Vec<String> {
    let mut chunks = Vec::new();
    let mut cur = String::new();
    let mut cur_w = 0usize;
    for ch in word.chars() {
        let cw = ch.width().unwrap_or(0);
        if !cur.is_empty() && cur_w + cw > max_cols {
            chunks.push(std::mem::take(&mut cur));
            cur_w = 0;
        }
        cur.push(ch);
        cur_w += cw;
    }
    if !cur.is_empty() {
        chunks.push(cur);
    }
    chunks
}

pub(super) fn section_banner(ui: &UiContext, title: &str) -> String {
    let g = ui.glyphs();
    let max_w = ui.layout_width();
    let title_budget = max_w.saturating_sub(5).max(8);
    let clean_title = truncate_display(title, title_budget, g.ellipsis);
    let prefix = format!("{}{} {clean_title} ", g.rule, g.rule);
    let prefix_w = display_width(&prefix);
    let tail_len = max_w.saturating_sub(prefix_w);
    let rule_tail: String = std::iter::repeat_n(g.rule, tail_len).collect();
    format!(
        "{}{}{}",
        ui.style(false, style_muted(), &format!("{}{} ", g.rule, g.rule)),
        ui.style(false, style_title(), &clean_title),
        ui.style(false, style_muted(), &format!(" {rule_tail}"))
    )
}

pub(super) fn status_lines(ui: &UiContext, tone: StatusTone, text: &str) -> Vec<String> {
    let g = ui.glyphs();
    let max_w = ui.layout_width();
    let dot_style = match tone {
        StatusTone::Ok => style_ok(),
        StatusTone::Warn => style_warn(),
        StatusTone::Muted => style_muted(),
    };
    let text_style = match tone {
        StatusTone::Ok | StatusTone::Warn => style_bold(),
        StatusTone::Muted => style_muted(),
    };
    let dot_w = display_width(g.dot);
    let avail = max_w.saturating_sub(2 + dot_w + 1);
    let wrapped = wrap_plain(text, avail);
    let mut out = Vec::with_capacity(wrapped.len());
    for (idx, chunk) in wrapped.into_iter().enumerate() {
        if idx == 0 {
            out.push(format!(
                "  {} {}",
                ui.style(false, dot_style, g.dot),
                ui.style(false, text_style, &chunk)
            ));
        } else {
            let indent = " ".repeat(2 + dot_w + 1);
            out.push(format!("{indent}{}", ui.style(false, text_style, &chunk)));
        }
    }
    out
}

pub(super) struct KvRow<'a> {
    pub(super) key: &'a str,
    pub(super) plain: String,
    pub(super) styled: Option<String>,
}

impl<'a> KvRow<'a> {
    pub(super) fn plain(key: &'a str, val: impl Into<String>) -> Self {
        Self {
            key,
            plain: val.into(),
            styled: None,
        }
    }

    pub(super) fn styled(key: &'a str, plain: impl Into<String>, styled: String) -> Self {
        Self {
            key,
            plain: plain.into(),
            styled: Some(styled),
        }
    }
}

pub(super) fn push_kv_block(ui: &UiContext, out: &mut Vec<String>, rows: &[KvRow<'_>]) {
    if rows.is_empty() {
        return;
    }
    let max_w = ui.layout_width();
    let longest_key = rows.iter().map(|r| display_width(r.key)).max().unwrap_or(8);
    let max_label = if max_w < 56 { 10 } else { 14 };
    let label_w = longest_key.clamp(8, max_label);

    for row in rows {
        push_kv_line(ui, out, row.key, label_w, &row.plain, row.styled.as_deref());
    }
}

fn push_kv_line(
    ui: &UiContext,
    out: &mut Vec<String>,
    key: &str,
    label_w: usize,
    plain_val: &str,
    styled_val: Option<&str>,
) {
    let max_w = ui.layout_width();
    let key_padded = pad_plain(key, label_w, ui.glyphs().ellipsis);
    let key_styled = ui.style(false, style_muted(), &key_padded);
    let prefix_w = 2 + label_w + 2;
    let avail = max_w.saturating_sub(prefix_w);

    if let Some(sv) = styled_val
        && display_width(plain_val) <= avail
    {
        out.push(format!("  {key_styled}  {sv}"));
        return;
    }

    let first_word_w = plain_val.split_whitespace().next().map_or(0, display_width);
    if first_word_w > avail && max_w > 6 {
        out.push(format!("  {key_styled}"));
        for line in wrap_plain(plain_val, max_w.saturating_sub(4)) {
            out.push(format!("    {line}"));
        }
        return;
    }

    let indent = " ".repeat(prefix_w);
    let wrapped = wrap_plain(plain_val, avail);
    for (idx, line) in wrapped.into_iter().enumerate() {
        let text_out = if styled_val.is_some() && idx == 0 && line == plain_val {
            styled_val.unwrap_or(&line).to_string()
        } else {
            line
        };
        if idx == 0 {
            out.push(format!("  {key_styled}  {text_out}"));
        } else {
            out.push(format!("{indent}{text_out}"));
        }
    }
}

/// One cell in a unified responsive table row.
pub(super) struct TableCell {
    pub(super) plain: String,
    pub(super) styled: Option<String>,
    pub(super) bold: bool,
}

impl TableCell {
    pub(super) fn plain(text: impl Into<String>) -> Self {
        Self {
            plain: text.into(),
            styled: None,
            bold: false,
        }
    }

    pub(super) fn bold(text: impl Into<String>) -> Self {
        Self {
            plain: text.into(),
            styled: None,
            bold: true,
        }
    }

    pub(super) fn styled(plain: impl Into<String>, styled: String) -> Self {
        Self {
            plain: plain.into(),
            styled: Some(styled),
            bold: false,
        }
    }
}

/// One item formatted either as a stacked card (`< 72` cols) or an aligned table row (`>= 72` cols).
pub(super) struct TableRowSpec {
    pub(super) card_title: String,
    pub(super) card_meta: String,
    pub(super) cells: Vec<TableCell>,
}

/// Column definition for unified `render_table_or_cards`.
pub(super) struct TableCol<'a> {
    pub(super) header: &'a str,
    pub(super) width: usize,
}

pub(super) fn render_table_or_cards(
    ui: &UiContext,
    lines: &mut Vec<String>,
    cols: &[TableCol<'_>],
    rows: &[TableRowSpec],
) {
    let g = ui.glyphs();
    let max_w = ui.layout_width();
    let total_table_w =
        2usize + cols.iter().map(|c| c.width).sum::<usize>() + cols.len().saturating_sub(1) * 2;
    if max_w < CARD_TABLE_BREAKPOINT || total_table_w > max_w {
        for r in rows {
            let head = truncate_display(&r.card_title, max_w.saturating_sub(2), g.ellipsis);
            lines.push(format!("  {}", ui.style(false, style_bold(), &head)));
            for wl in wrap_plain(&r.card_meta, max_w.saturating_sub(4)) {
                lines.push(format!("    {}", ui.style(false, style_muted(), &wl)));
            }
        }
        return;
    }

    let hdr_cells: Vec<String> = cols
        .iter()
        .map(|c| pad_plain(c.header, c.width, g.ellipsis))
        .collect();
    let hdr = format!("  {}", hdr_cells.join("  "));
    lines.push(ui.style(false, style_muted(), &hdr));

    for r in rows {
        let mut rendered_cells = Vec::with_capacity(cols.len());
        for (idx, col) in cols.iter().enumerate() {
            let cell = &r.cells[idx];
            let padded = pad_plain(&cell.plain, col.width, g.ellipsis);
            let out_cell = if let Some(ref custom) = cell.styled {
                if display_width(&cell.plain) <= col.width {
                    let pad_len = col.width.saturating_sub(display_width(&cell.plain));
                    format!("{custom}{}", " ".repeat(pad_len))
                } else {
                    padded
                }
            } else if cell.bold {
                ui.style(false, style_bold(), &padded)
            } else {
                padded
            };
            rendered_cells.push(out_cell);
        }
        lines.push(format!("  {}", rendered_cells.join("  ")));
    }
}

/// Collapse contiguous sorted CPU indices into compact ranges (e.g., `2, 4-5, 12-15`).
#[must_use]
pub(crate) fn collapse_cpu_ids(ids: &[usize]) -> String {
    if ids.is_empty() {
        return "-".to_string();
    }
    let mut sorted = ids.to_vec();
    sorted.sort_unstable();
    sorted.dedup();

    let mut parts = Vec::new();
    let mut start = sorted[0];
    let mut end = sorted[0];
    for &id in &sorted[1..] {
        if id == end + 1 {
            end = id;
        } else {
            parts.push(format_cpu_range(start, end));
            start = id;
            end = id;
        }
    }
    parts.push(format_cpu_range(start, end));
    parts.join(", ")
}

fn format_cpu_range(start: usize, end: usize) -> String {
    if start == end {
        start.to_string()
    } else {
        format!("{start}-{end}")
    }
}

pub(crate) fn format_u64(n: u64) -> String {
    let s = n.to_string();
    if s.len() <= 3 {
        return s;
    }
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (idx, ch) in s.chars().rev().enumerate() {
        if idx > 0 && idx % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    out.chars().rev().collect()
}

pub(super) fn render_ratio_bar(pct: u64, cells: usize, g: Glyphs) -> String {
    let clamped = pct.min(100);
    let filled = usize::try_from((clamped.saturating_mul(cells as u64) + 50) / 100)
        .unwrap_or(0)
        .min(cells);
    let mut out = String::with_capacity(cells * 3);
    for idx in 0..cells {
        out.push(if idx < filled { g.fill } else { g.empty });
    }
    out
}

pub(super) fn tone_for_mem_pct(pct: u64) -> anstyle::Style {
    if pct < 15 {
        style_err()
    } else if pct < 35 {
        style_warn()
    } else {
        style_ok()
    }
}
