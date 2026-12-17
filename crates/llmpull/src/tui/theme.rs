//! Colours and the small recurring pieces of text. The app wears the Dracula
//! palette on its own background, whatever the terminal's theme is.

use std::cell::Cell;

use llmpull_core::hardware::Hardware;
use llmpull_core::{Fit, FitInfo, Format, Runtime, quant};
use ratatui::buffer::Buffer;
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::Span;

use crate::palette::{self, Rgb};

const fn rgb(color: Rgb) -> Color {
    Color::Rgb(color.0, color.1, color.2)
}

pub const BACKGROUND: Color = rgb(palette::BACKGROUND);
pub const FOREGROUND: Color = rgb(palette::FOREGROUND);
/// The accent of what no runtime owns: the download queue.
pub const ACCENT: Color = rgb(palette::PURPLE);
pub const MUTED: Color = rgb(palette::COMMENT);
pub const GOOD: Color = rgb(palette::GREEN);
pub const WARN: Color = rgb(palette::ORANGE);
pub const BAD: Color = rgb(palette::RED);
pub const STAR: Color = rgb(palette::YELLOW);
/// The unfilled part of a progress bar.
pub const TRACK: Color = rgb(palette::CURRENT_LINE);

/// Give every cell the theme's background and text colour where nothing set
/// one, so panels, pop-ups and blank space all sit on the same surface. When
/// the terminal can't show 24-bit colour, swap in the nearest of its 256.
pub fn paint(buffer: &mut Buffer) {
    paint_as(buffer, palette::truecolor());
}

pub fn paint_as(buffer: &mut Buffer, truecolor: bool) {
    let nearest = |color: Color| match color {
        Color::Rgb(r, g, b) if !truecolor => Color::Indexed(palette::to_256((r, g, b))),
        other => other,
    };
    for cell in buffer.content.iter_mut() {
        cell.fg = nearest(if cell.fg == Color::Reset { FOREGROUND } else { cell.fg });
        cell.bg = nearest(if cell.bg == Color::Reset { BACKGROUND } else { cell.bg });
    }
}

pub fn muted() -> Style {
    Style::new().fg(MUTED)
}

thread_local! {
    /// The accent of the tab on screen: its runtime's colour.
    static TINT: Cell<Color> = const { Cell::new(ACCENT) };
}

/// Borders, keys and highlights are drawn in this colour until it is set again.
pub fn set_accent(color: Color) {
    TINT.with(|tint| tint.set(color));
}

pub fn accent_color() -> Color {
    TINT.with(Cell::get)
}

pub fn accent() -> Style {
    Style::new().fg(accent_color())
}

pub fn bold() -> Style {
    Style::new().add_modifier(Modifier::BOLD)
}

pub fn header() -> Style {
    Style::new().fg(MUTED).add_modifier(Modifier::BOLD)
}

pub fn selected(focused: bool) -> Style {
    if focused { Style::new().bg(rgb(palette::CURRENT_LINE)).add_modifier(Modifier::BOLD) } else { Style::new().bg(rgb(palette::RAISED)) }
}

pub fn runtime_color(runtime: Runtime) -> Color {
    rgb(palette::runtime(runtime))
}

pub fn runtime_span(runtime: Runtime) -> Span<'static> {
    Span::styled(runtime.label(), Style::new().fg(runtime_color(runtime)))
}

pub fn format_color(format: Format) -> Color {
    match format {
        Format::Mlx => rgb(palette::PURPLE),
        Format::Gguf => FOREGROUND,
        Format::Other => MUTED,
    }
}

pub fn format_span(format: Format) -> Span<'static> {
    Span::styled(format.label(), Style::new().fg(format_color(format)))
}

fn fit_look(fit: &FitInfo) -> (&'static str, &'static str, Color) {
    match fit.verdict {
        Fit::Full => ("●", "● fits", GOOD),
        Fit::Tight => ("◕", "◕ tight", WARN),
        Fit::Partial => ("◔", "◔ partial", WARN),
        Fit::TooBig => ("✕", "✕ too big", BAD),
        Fit::Unsupported => ("✕", "✕ can't run", BAD),
        Fit::Unknown => ("·", "·", MUTED),
    }
}

/// '● fits', '◕ tight', '✕ too big'…
pub fn fit_span(fit: &FitInfo) -> Span<'static> {
    let (_, text, color) = fit_look(fit);
    Span::styled(text, Style::new().fg(color))
}

/// The mark alone, for a screen too narrow for the word.
pub fn fit_mark(fit: &FitInfo) -> Span<'static> {
    let (mark, _, color) = fit_look(fit);
    Span::styled(mark, Style::new().fg(color))
}

/// What a fit verdict means on this hardware, for the line under a table.
pub fn fit_words(fit: &FitInfo, hw: &Hardware) -> &'static str {
    // Memory a graphics card has to itself, as against a Mac's, which the GPU shares.
    let card = !hw.is_mac() && hw.vram > 0;
    match (fit.verdict, hw.is_mac()) {
        (Fit::Full, true) => "fits in the memory Metal may use",
        (Fit::Full, false) if card => "fits in the graphics card's memory",
        (Fit::Full, false) => "fits in memory, with no graphics card to run it on",
        (Fit::Tight, true) => "loads, but past the Metal budget: expect it to crowd out other apps",
        (Fit::Tight, false) if card => "loads, but past the graphics card's memory: the rest runs from main memory, slower",
        (Fit::Tight, false) => "loads, but leaves little memory for anything else",
        (Fit::Partial, _) => "the runtime expects only part of it on the GPU",
        (Fit::TooBig, true) => "needs more memory than this Mac has",
        (Fit::TooBig, false) => "needs more memory than this machine has",
        (Fit::Unsupported, true) => "can't run on this Mac",
        (Fit::Unsupported, false) => "can't run on this machine",
        (Fit::Unknown, _) => "",
    }
}

pub fn meter_span(label: &str, bits: f32) -> Span<'static> {
    let (level, _) = if bits > 0.0 && quant::bits(label) == 0.0 { quant::quality_of_bits(bits) } else { quant::quality(label) };
    let color = match level {
        0 => MUTED,
        1 | 2 => WARN,
        _ => GOOD,
    };
    Span::styled(quant::meter(level), Style::new().fg(color))
}

/// A block turning through the four corners. Like every symbol the app
/// draws, it is one JetBrains Mono has, so nothing falls back to another font.
const SPINNER: [&str; 4] = ["▖", "▘", "▝", "▗"];

pub fn spinner(ticks: u64) -> &'static str {
    SPINNER[(ticks % SPINNER.len() as u64) as usize]
}
