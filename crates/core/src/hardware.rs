//! What this machine can run: its processor and memory, how much of that a
//! model may take and still run on the GPU, and how hard memory is being
//! pressed right now. Nothing here needs sudo.
//!
//! A Mac is asked through `sysctl` and Metal (`macos`), Linux through `/proc`
//! and the NVIDIA driver (`linux`). Anywhere else everything reads as unknown.

use std::ffi::CString;
use std::path::Path;

use serde::{Deserialize, Serialize};

// Built for the tests everywhere: what it parses is text, whatever the machine.
#[cfg(any(target_os = "linux", test))]
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
mod linux;
#[cfg(target_os = "macos")]
mod macos;

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Hardware {
    /// 'Apple M1 Max', '12th Gen Intel(R) Core(TM) i9-12900KF'
    pub chip: String,
    /// Main memory, in bytes: unified on a Mac, apart from the graphics card's elsewhere.
    pub ram: u64,
    /// The most memory Metal recommends one process use for the GPU, which is
    /// what MLX and llama.cpp's Metal backend keep within. Asked of the system,
    /// not derived from `ram`; 0 when it couldn't be asked, and off a Mac.
    pub metal_budget: u64,
    /// `iogpu.wired_limit_mb` when someone has raised it; 0 for the system default.
    pub wired_limit: u64,
    pub performance_cores: u32,
    pub efficiency_cores: u32,
    /// The graphics cards that have memory of their own ('NVIDIA GeForce RTX
    /// 3080 Ti'); empty on a Mac, and when there are none or they couldn't be asked.
    pub gpu: String,
    /// The memory of those cards together, in bytes; 0 when `gpu` is empty.
    pub vram: u64,
}

impl Hardware {
    pub fn detect() -> Hardware {
        #[cfg(target_os = "macos")]
        {
            macos::hardware()
        }
        #[cfg(target_os = "linux")]
        {
            linux::hardware()
        }
        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        {
            Hardware::default()
        }
    }

    /// Bytes a model can occupy and still run entirely on the GPU.
    pub fn gpu_budget(&self) -> u64 {
        if self.wired_limit > 0 {
            self.wired_limit
        } else if self.metal_budget > 0 {
            self.metal_budget
        } else if self.vram > 0 {
            self.vram
        } else {
            // Nobody could say: Metal couldn't be asked (the real figure is larger
            // on big machines), or there is no graphics card to ask about and
            // models run from main memory.
            self.ram / 4 * 3
        }
    }

    pub fn is_known(&self) -> bool {
        self.ram > 0
    }

    /// Whether this describes a Mac: llmpull is running on one, or the figures
    /// are ones only a Mac has (which is how a made-up Mac is told anywhere).
    pub fn is_mac(&self) -> bool {
        cfg!(target_os = "macos") || self.metal_budget > 0 || self.wired_limit > 0 || self.chip.starts_with("Apple")
    }

    /// MLX is Apple's framework and runs on a Mac only: elsewhere LM Studio
    /// and Ollama have no engine for it. Not ruled out for a machine nothing is known of.
    pub fn runs_mlx(&self) -> bool {
        self.is_mac() || !self.is_known()
    }

    /// 'this Mac', or 'this machine' anywhere else.
    pub fn this_machine(&self) -> &'static str {
        if self.is_mac() { "this Mac" } else { "this machine" }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Pressure {
    #[default]
    Normal,
    Warning,
    Critical,
}

/// Memory right now.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Memory {
    /// The system's own figure for how much memory is available, 0-100.
    pub free_percent: u8,
    pub pressure: Pressure,
    pub swap_used: u64,
    pub swap_total: u64,
}

impl Memory {
    pub fn now() -> Memory {
        #[cfg(target_os = "macos")]
        {
            macos::memory()
        }
        #[cfg(target_os = "linux")]
        {
            linux::memory()
        }
        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        {
            Memory::default()
        }
    }
}

/// Free space on the volume holding `path`, in bytes; 0 when it can't be read.
/// A folder that doesn't exist yet is answered for its nearest existing parent.
pub fn disk_free(path: &Path) -> u64 {
    let mut probe = path;
    loop {
        if let Some(free) = statvfs_free(probe) {
            return free;
        }
        match probe.parent() {
            Some(parent) => probe = parent,
            None => return 0,
        }
    }
}

fn statvfs_free(path: &Path) -> Option<u64> {
    let c_path = CString::new(path.to_str()?).ok()?;
    let mut stats = std::mem::MaybeUninit::<libc::statvfs>::uninit();
    // SAFETY: `c_path` is a valid C string and `stats` is a properly sized buffer.
    let result = unsafe { libc::statvfs(c_path.as_ptr(), stats.as_mut_ptr()) };
    if result != 0 {
        return None;
    }
    // SAFETY: statvfs succeeded, so it filled the buffer.
    let stats = unsafe { stats.assume_init() };
    // The two fields are not the same width on every system.
    #[allow(clippy::unnecessary_cast)]
    let free = stats.f_bavail as u64 * stats.f_frsize as u64;
    Some(free)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_budget_is_the_first_figure_anyone_gave() {
        let mac = Hardware { ram: 64 << 30, metal_budget: 52 << 30, ..Hardware::default() };
        assert_eq!(mac.gpu_budget(), 52 << 30);
        assert_eq!(Hardware { wired_limit: 60 << 30, ..mac.clone() }.gpu_budget(), 60 << 30);

        let with_a_card = Hardware { ram: 64 << 30, gpu: "NVIDIA GeForce RTX 3080 Ti".into(), vram: 12 << 30, ..Hardware::default() };
        assert_eq!(with_a_card.gpu_budget(), 12 << 30);

        let without = Hardware { ram: 64 << 30, ..Hardware::default() };
        assert_eq!(without.gpu_budget(), 48 << 30);
        assert!(without.is_known() && !Hardware::default().is_known());
    }

    #[test]
    fn hardware_saved_before_there_were_graphics_cards_still_reads() {
        let old = r#"{"chip":"Apple M1 Max","ram":68719476736,"metal_budget":55662788608,"wired_limit":0,"performance_cores":8,"efficiency_cores":2}"#;
        let hw: Hardware = serde_json::from_str(old).unwrap();
        assert_eq!((hw.chip.as_str(), hw.gpu.as_str(), hw.vram), ("Apple M1 Max", "", 0));
    }

    #[test]
    fn free_space_is_answered_for_the_nearest_folder_that_exists() {
        assert!(disk_free(Path::new("/does/not/exist/yet")) > 0);
    }
}
