//! A Mac: everything from `sysctl`, and the GPU's share of memory from Metal.

use std::ffi::CString;

use super::{Hardware, Memory, Pressure};

pub(super) fn hardware() -> Hardware {
    Hardware {
        chip: sysctl_string("machdep.cpu.brand_string").unwrap_or_else(|| "Apple Silicon".into()),
        ram: sysctl_u64("hw.memsize").unwrap_or(0),
        metal_budget: metal_working_set().unwrap_or(0),
        wired_limit: sysctl_u64("iogpu.wired_limit_mb").unwrap_or(0) * 1024 * 1024,
        performance_cores: sysctl_u64("hw.perflevel0.physicalcpu").unwrap_or(0) as u32,
        efficiency_cores: sysctl_u64("hw.perflevel1.physicalcpu").unwrap_or(0) as u32,
        ..Hardware::default()
    }
}

pub(super) fn memory() -> Memory {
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

/// `MTLDevice.recommendedMaxWorkingSetSize` of the default GPU.
fn metal_working_set() -> Option<u64> {
    use objc2_metal::{MTLCreateSystemDefaultDevice, MTLDevice};
    let device = MTLCreateSystemDefaultDevice()?;
    let bytes = device.recommendedMaxWorkingSetSize();
    (bytes > 0).then_some(bytes)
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

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::super::disk_free;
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
