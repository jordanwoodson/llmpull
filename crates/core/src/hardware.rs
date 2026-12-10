//! What this Mac can run: the chip, its unified memory, how much of it Metal
//! may use, and how hard memory is being pressed right now. Nothing here needs sudo.

use std::ffi::CString;
use std::path::Path;

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Hardware {
    /// 'Apple M1 Max'
    pub chip: String,
    /// Unified memory, in bytes.
    pub ram: u64,
    /// The most memory Metal recommends one process use for the GPU, which is
    /// what MLX and llama.cpp's Metal backend keep within. Asked of the system,
    /// not derived from `ram`; 0 when it couldn't be asked.
    pub metal_budget: u64,
    /// `iogpu.wired_limit_mb` when someone has raised it; 0 for the system default.
    pub wired_limit: u64,
    pub performance_cores: u32,
    pub efficiency_cores: u32,
}

impl Hardware {
    pub fn detect() -> Hardware {
        let ram = sysctl_u64("hw.memsize").unwrap_or(0);
        let wired_limit = sysctl_u64("iogpu.wired_limit_mb").unwrap_or(0) * 1024 * 1024;
        Hardware {
            chip: sysctl_string("machdep.cpu.brand_string").unwrap_or_else(|| "Apple Silicon".into()),
            ram,
            metal_budget: metal_working_set().unwrap_or(0),
            wired_limit,
            performance_cores: sysctl_u64("hw.perflevel0.physicalcpu").unwrap_or(0) as u32,
            efficiency_cores: sysctl_u64("hw.perflevel1.physicalcpu").unwrap_or(0) as u32,
        }
    }

    /// Bytes a model can occupy and still run entirely on the GPU.
    pub fn gpu_budget(&self) -> u64 {
        if self.wired_limit > 0 {
            self.wired_limit
        } else if self.metal_budget > 0 {
            self.metal_budget
        } else {
            // Only when Metal couldn't be asked. The real figure is larger on big machines.
            self.ram / 4 * 3
        }
    }

    pub fn is_known(&self) -> bool {
        self.ram > 0
    }
}

/// `MTLDevice.recommendedMaxWorkingSetSize` of the default GPU.
#[cfg(target_os = "macos")]
fn metal_working_set() -> Option<u64> {
    use objc2_metal::{MTLCreateSystemDefaultDevice, MTLDevice};
    let device = MTLCreateSystemDefaultDevice()?;
    let bytes = device.recommendedMaxWorkingSetSize();
    (bytes > 0).then_some(bytes)
}

#[cfg(not(target_os = "macos"))]
fn metal_working_set() -> Option<u64> {
    None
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
        let (swap_total, swap_used) = swap_usage().unwrap_or((0, 0));
        Memory {
            free_percent: sysctl_u64("kern.memorystatus_level").unwrap_or(0).min(100) as u8,
            pressure: match sysctl_u64("kern.memorystatus_vm_pressure_level") {
                Some(2) => Pressure::Warning,
                Some(4) => Pressure::Critical,
                _ => Pressure::Normal,
            },
            swap_used,
            swap_total,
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
    Some(stats.f_bavail as u64 * stats.f_frsize)
}

fn sysctl_raw(name: &str) -> Option<Vec<u8>> {
    let c_name = CString::new(name).ok()?;
    let mut size: libc::size_t = 0;
    // SAFETY: asking for the size only; null buffers are allowed for that.
    if unsafe { libc::sysctlbyname(c_name.as_ptr(), std::ptr::null_mut(), &mut size, std::ptr::null_mut(), 0) } != 0 {
        return None;
    }
    let mut buffer = vec![0u8; size];
    // SAFETY: the buffer is `size` bytes long, as the kernel asked for.
    if unsafe { libc::sysctlbyname(c_name.as_ptr(), buffer.as_mut_ptr().cast(), &mut size, std::ptr::null_mut(), 0) } != 0 {
        return None;
    }
    buffer.truncate(size);
    Some(buffer)
}

fn sysctl_u64(name: &str) -> Option<u64> {
    let raw = sysctl_raw(name)?;
    match raw.len() {
        4 => Some(u32::from_ne_bytes(raw.try_into().ok()?) as u64),
        8 => Some(u64::from_ne_bytes(raw.try_into().ok()?)),
        _ => None,
    }
}

fn sysctl_string(name: &str) -> Option<String> {
    let raw = sysctl_raw(name)?;
    let text = String::from_utf8_lossy(&raw).trim_end_matches('\0').trim().to_string();
    (!text.is_empty()).then_some(text)
}

/// (total, used) bytes of swap, from `vm.swapusage`.
fn swap_usage() -> Option<(u64, u64)> {
    // struct xsw_usage { u64 total; u64 avail; u64 used; u32 pagesize; bool encrypted; }
    let raw = sysctl_raw("vm.swapusage")?;
    if raw.len() < 24 {
        return None;
    }
    let total = u64::from_ne_bytes(raw[0..8].try_into().ok()?);
    let used = u64::from_ne_bytes(raw[16..24].try_into().ok()?);
    Some((total, used))
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;

    #[test]
    fn reads_this_mac() {
        let hw = Hardware::detect();
        assert!(hw.ram > 0, "memory size");
        assert!(!hw.chip.is_empty());
        assert!(hw.gpu_budget() > 0 && hw.gpu_budget() <= hw.ram);
        assert!(disk_free(Path::new("/does/not/exist/yet")) > 0);
        let memory = Memory::now();
        assert!(memory.free_percent <= 100);
    }
}
