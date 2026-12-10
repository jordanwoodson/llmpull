//! The Dracula palette (draculatheme.com), shared by the full-screen app and
//! the plain commands.

use std::sync::OnceLock;

pub type Rgb = (u8, u8, u8);

pub const BACKGROUND: Rgb = (0x28, 0x2a, 0x36);
/// A step lighter than the background, for a selection that doesn't have the keyboard.
pub const RAISED: Rgb = (0x34, 0x37, 0x46);
pub const CURRENT_LINE: Rgb = (0x44, 0x47, 0x5a);
pub const FOREGROUND: Rgb = (0xf8, 0xf8, 0xf2);
pub const COMMENT: Rgb = (0x62, 0x72, 0xa4);
pub const CYAN: Rgb = (0x8b, 0xe9, 0xfd);
pub const GREEN: Rgb = (0x50, 0xfa, 0x7b);
pub const ORANGE: Rgb = (0xff, 0xb8, 0x6c);
pub const PINK: Rgb = (0xff, 0x79, 0xc6);
pub const PURPLE: Rgb = (0xbd, 0x93, 0xf9);
pub const RED: Rgb = (0xff, 0x55, 0x55);
pub const YELLOW: Rgb = (0xf1, 0xfa, 0x8c);

/// The colour each runtime's name is written in, everywhere, and the colour
/// its tab wears in the full-screen app: a hue each, so they are told apart at a glance.
pub fn runtime(runtime: llmpull_core::Runtime) -> Rgb {
    use llmpull_core::Runtime;
    match runtime {
        Runtime::LmStudio => CYAN,
        Runtime::Ollama => PINK,
        Runtime::HfCache => YELLOW,
    }
}

/// Whether the terminal says it shows 24-bit colour. Without that the
/// palette is drawn with the nearest of the 256 colours every terminal has.
pub fn truecolor() -> bool {
    static ANSWER: OnceLock<bool> = OnceLock::new();
    *ANSWER.get_or_init(|| std::env::var("COLORTERM").is_ok_and(|value| matches!(value.as_str(), "truecolor" | "24bit")))
}

/// The nearest of the 256 colours: the 6×6×6 cube or the grey ramp, whichever is closer.
pub fn to_256((r, g, b): Rgb) -> u8 {
    const STEPS: [u8; 6] = [0, 95, 135, 175, 215, 255];
    let step = |value: u8| (0..6).min_by_key(|&i| (STEPS[i] as i32 - value as i32).abs()).unwrap_or(0);
    let distance = |(x, y, z): Rgb| {
        let d = |a: u8, b: u8| (a as i32 - b as i32).pow(2);
        d(x, r) + d(y, g) + d(z, b)
    };
    let (ri, gi, bi) = (step(r), step(g), step(b));
    let cube = (STEPS[ri], STEPS[gi], STEPS[bi]);
    let average = (r as u32 + g as u32 + b as u32) / 3;
    let shade = ((average.saturating_sub(8) + 5) / 10).min(23) as u8;
    let grey = 8 + 10 * shade;
    if distance((grey, grey, grey)) < distance(cube) { 232 + shade } else { (16 + 36 * ri + 6 * gi + bi) as u8 }
}

/// `text` in this colour for a plain terminal line, or untouched when `on` is false.
pub fn ink(text: &str, color: Rgb, on: bool) -> String {
    if !on || text.is_empty() {
        return text.to_string();
    }
    if truecolor() { format!("\x1b[38;2;{};{};{}m{text}\x1b[39m", color.0, color.1, color.2) } else { format!("\x1b[38;5;{}m{text}\x1b[39m", to_256(color)) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nearest_of_256() {
        assert_eq!(to_256(BACKGROUND), 236);
        assert_eq!(to_256((0, 0, 0)), 16);
        assert_eq!(to_256((255, 255, 255)), 231);
        assert_eq!(to_256(PURPLE), 141);
        assert_eq!(to_256(GREEN), 84);
        assert_eq!(to_256(RED), 203);
    }

    #[test]
    fn ink_is_off_when_asked() {
        assert_eq!(ink("fits", GREEN, false), "fits");
        assert!(ink("fits", GREEN, true).contains("fits\x1b[39m"));
    }
}
