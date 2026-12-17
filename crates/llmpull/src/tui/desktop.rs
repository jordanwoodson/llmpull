//! What is around the terminal: a file manager, a browser, a clipboard.
//!
//! A Mac always has all three. A Linux machine has them when there is a
//! desktop session; a server reached over SSH has none of its own, and then
//! the clipboard is the one of the terminal at the other end and a page or a
//! folder can only be named for someone to open themselves.

use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

/// Whether there is a desktop to open things on.
fn has_desktop() -> bool {
    cfg!(target_os = "macos") || ["WAYLAND_DISPLAY", "DISPLAY"].iter().any(|name| std::env::var_os(name).is_some_and(|value| !value.is_empty()))
}

/// Start a program that puts something on the desktop, with nothing of its own printed over the screen.
fn start(program: &str, arguments: &[&std::ffi::OsStr]) -> Result<(), String> {
    Command::new(program).args(arguments).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).spawn().map(|_| ()).map_err(|error| format!("couldn't run {program}: {error}"))
}

/// Show a file or folder in the file manager. The error says why not, in words for the status line.
pub fn reveal(path: &Path) -> Result<(), String> {
    if !has_desktop() {
        return Err(format!("No desktop here to show it on. It is at {}", path.display()));
    }
    if cfg!(target_os = "macos") {
        return start("open", &["-R".as_ref(), path.as_os_str()]);
    }
    // No way to select a file that every file manager knows: open the folder it is in.
    let folder = if path.is_dir() { path } else { path.parent().unwrap_or(path) };
    start("xdg-open", &[folder.as_os_str()])
}

/// Open a web page in the browser.
pub fn open_page(url: &str) -> Result<(), String> {
    if !has_desktop() {
        return Err(format!("No desktop here to open a browser on. The page is {url}"));
    }
    start(if cfg!(target_os = "macos") { "open" } else { "xdg-open" }, &[url.as_ref()])
}

/// Hand `text` to a program that reads what to copy from its input.
fn pipe_to(program: &str, arguments: &[&str], text: &str) -> bool {
    let Ok(mut child) = Command::new(program).args(arguments).stdin(Stdio::piped()).stdout(Stdio::null()).stderr(Stdio::null()).spawn() else { return false };
    let written = child.stdin.take().is_some_and(|mut stdin| stdin.write_all(text.as_bytes()).is_ok());
    child.wait().is_ok_and(|status| status.success()) && written
}

/// Put `text` on the clipboard; the answer says where it went. With no
/// desktop the terminal is asked to take it (OSC 52), which most terminals
/// do, also through SSH, and which nothing reports back on.
pub fn copy(text: &str) -> Result<&'static str, String> {
    let tools: &[(&str, &[&str], &str)] =
        if cfg!(target_os = "macos") { &[("pbcopy", &[], "")] } else { &[("wl-copy", &[], "WAYLAND_DISPLAY"), ("xclip", &["-selection", "clipboard"], "DISPLAY"), ("xsel", &["--clipboard", "--input"], "DISPLAY")] };
    for (program, arguments, session) in tools {
        let in_session = session.is_empty() || std::env::var_os(session).is_some_and(|value| !value.is_empty());
        if in_session && pipe_to(program, arguments, text) {
            return Ok("Copied");
        }
    }
    if cfg!(target_os = "macos") {
        return Err("pbcopy didn't take it".into());
    }
    let mut out = std::io::stdout();
    out.write_all(osc52(text).as_bytes()).and_then(|()| out.flush()).map_err(|error| error.to_string())?;
    Ok("Sent to your terminal's clipboard")
}

/// The escape sequence that asks a terminal to put `text` on its clipboard.
/// Inside tmux it is wrapped so that tmux passes it on instead of dropping it.
fn osc52(text: &str) -> String {
    let sequence = format!("\x1b]52;c;{}\x07", base64(text.as_bytes()));
    if std::env::var_os("TMUX").is_some() { format!("\x1bPtmux;{}\x1b\\", sequence.replace('\x1b', "\x1b\x1b")) } else { sequence }
}

fn base64(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut text = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let group = chunk.iter().enumerate().fold(0u32, |group, (index, byte)| group | u32::from(*byte) << (16 - 8 * index));
        for position in 0..4 {
            if position <= chunk.len() {
                text.push(ALPHABET[(group >> (18 - 6 * position) & 63) as usize] as char);
            } else {
                text.push('=');
            }
        }
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_as_everyone_writes_it() {
        for (plain, encoded) in [("", ""), ("f", "Zg=="), ("fo", "Zm8="), ("foo", "Zm9v"), ("ollama pull gemma4:12b", "b2xsYW1hIHB1bGwgZ2VtbWE0OjEyYg==")] {
            assert_eq!(base64(plain.as_bytes()), encoded);
        }
    }
}
