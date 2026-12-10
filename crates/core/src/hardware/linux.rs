//! Linux: the processor and memory from `/proc`, and graphics cards from the
//! NVIDIA driver's own tool. Cards of other makes are not asked yet, so a
//! machine with one is judged by its main memory, as one with no card is.

use std::collections::HashSet;
use std::io::Read;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use super::{Hardware, Memory, Pressure};

/// How long `nvidia-smi` gets; a broken driver can leave it hanging.
const TOOL_TIMEOUT: Duration = Duration::from_secs(3);

/// Percent of the last ten seconds that work stood still waiting for memory,
/// from which llmpull calls the pressure high: some of the work for
/// `Warning`, all of it for `Critical`. The kernel gives the figures but
/// names no levels; these are llmpull's own.
const STALLED_PERCENT: f32 = 10.0;

pub(super) fn hardware() -> Hardware {
    let cpuinfo = read("/proc/cpuinfo");
    // Only a processor with two kinds of core has this file. Its efficiency
    // cores run one thread each, so the processors listed are the cores.
    let efficiency = cpu_list_len(&read("/sys/devices/cpu_atom/cpus"));
    let (gpu, vram) = cards(&run("nvidia-smi", &["--query-gpu=name,memory.total", "--format=csv,noheader,nounits"]).unwrap_or_default());
    Hardware {
        chip: chip(&cpuinfo).unwrap_or_else(|| format!("{} processor", std::env::consts::ARCH)),
        ram: meminfo(&read("/proc/meminfo"), "MemTotal").unwrap_or(0),
        performance_cores: cores(&cpuinfo).saturating_sub(efficiency),
        efficiency_cores: efficiency,
        gpu,
        vram,
        ..Hardware::default()
    }
}

pub(super) fn memory() -> Memory {
    let text = read("/proc/meminfo");
    let field = |name| meminfo(&text, name).unwrap_or(0);
    let (total, swap_total) = (field("MemTotal"), field("SwapTotal"));
    Memory {
        free_percent: (field("MemAvailable") * 100).checked_div(total).unwrap_or(0).min(100) as u8,
        pressure: pressure(&read("/proc/pressure/memory")),
        swap_used: swap_total.saturating_sub(field("SwapFree")),
        swap_total,
    }
}

/// A file that isn't there reads as empty, and every figure taken from it as unknown.
fn read(path: &str) -> String {
    std::fs::read_to_string(path).unwrap_or_default()
}

/// What a program prints, when it finishes well and in time.
fn run(program: &str, arguments: &[&str]) -> Option<String> {
    let mut child = Command::new(program).args(arguments).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::null()).spawn().ok()?;
    let deadline = Instant::now() + TOOL_TIMEOUT;
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                // A few lines at most, so they were never too many for the pipe to hold.
                let mut printed = String::new();
                child.stdout.take()?.read_to_string(&mut printed).ok()?;
                return status.success().then_some(printed);
            }
            Ok(None) if Instant::now() < deadline => std::thread::sleep(Duration::from_millis(10)),
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
        }
    }
}

/// The value of the first `name : value` line of `/proc/cpuinfo`.
fn cpuinfo_field<'a>(block: &'a str, name: &str) -> Option<&'a str> {
    block.lines().filter_map(|line| line.split_once(':')).find(|(key, _)| key.trim() == name).map(|(_, value)| value.trim())
}

/// 'model name', which x86 gives and most ARM kernels don't.
fn chip(cpuinfo: &str) -> Option<String> {
    cpuinfo_field(cpuinfo, "model name").filter(|name| !name.is_empty()).map(str::to_string)
}

/// Physical cores: the distinct (package, core) pairs, or every processor
/// listed where the kernel doesn't say which core each one is.
fn cores(cpuinfo: &str) -> u32 {
    let blocks: Vec<&str> = cpuinfo.split("\n\n").filter(|block| cpuinfo_field(block, "processor").is_some()).collect();
    let pairs: HashSet<(&str, &str)> = blocks.iter().filter_map(|block| Some((cpuinfo_field(block, "physical id")?, cpuinfo_field(block, "core id")?))).collect();
    if pairs.is_empty() { blocks.len() as u32 } else { pairs.len() as u32 }
}

/// How many processors a list like '16-23' or '0-3,8' names.
fn cpu_list_len(list: &str) -> u32 {
    list.trim()
        .split(',')
        .filter_map(|range| {
            let (first, last) = range.split_once('-').unwrap_or((range, range));
            let (first, last) = (first.trim().parse::<u32>().ok()?, last.trim().parse::<u32>().ok()?);
            Some(last.checked_sub(first)? + 1)
        })
        .sum()
}

/// A field of `/proc/meminfo`, in bytes. Its 'kB' are 1024 bytes each.
fn meminfo(text: &str, name: &str) -> Option<u64> {
    let (_, value) = text.lines().filter_map(|line| line.split_once(':')).find(|(key, _)| *key == name)?;
    Some(value.split_whitespace().next()?.parse::<u64>().ok()? * 1024)
}

/// `/proc/pressure/memory`; `Normal` on a kernel that doesn't keep it.
fn pressure(text: &str) -> Pressure {
    let stalled = |kind: &str| -> f32 {
        let line = text.lines().find(|line| line.split_whitespace().next() == Some(kind));
        line.and_then(|line| line.split_whitespace().find_map(|field| field.strip_prefix("avg10="))).and_then(|percent| percent.parse().ok()).unwrap_or(0.0)
    };
    if stalled("full") >= STALLED_PERCENT {
        Pressure::Critical
    } else if stalled("some") >= STALLED_PERCENT {
        Pressure::Warning
    } else {
        Pressure::Normal
    }
}

/// The cards `nvidia-smi` lists, one 'name, MiB' line each, as one name and
/// their memory together: llama.cpp spreads a model over all of them.
fn cards(listing: &str) -> (String, u64) {
    let cards: Vec<(&str, u64)> = listing
        .lines()
        .filter_map(|line| {
            let (name, mebibytes) = line.rsplit_once(',')?;
            Some((name.trim(), mebibytes.trim().parse::<u64>().ok()? << 20))
        })
        .filter(|(name, bytes)| !name.is_empty() && *bytes > 0)
        .collect();
    let Some((first, _)) = cards.first() else { return (String::new(), 0) };
    let name = if cards.len() == 1 {
        first.to_string()
    } else if cards.iter().all(|(name, _)| name == first) {
        format!("{} × {first}", cards.len())
    } else {
        cards.iter().map(|(name, _)| *name).collect::<Vec<_>>().join(" + ")
    };
    (name, cards.iter().map(|(_, bytes)| bytes).sum())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two threads of one performance core, then two efficiency cores.
    const CPUINFO: &str = "processor\t: 0\nvendor_id\t: GenuineIntel\nmodel name\t: 12th Gen Intel(R) Core(TM) i9-12900KF\nphysical id\t: 0\ncore id\t\t: 0\ncpu cores\t: 16\n\n\
        processor\t: 1\nmodel name\t: 12th Gen Intel(R) Core(TM) i9-12900KF\nphysical id\t: 0\ncore id\t\t: 0\n\n\
        processor\t: 2\nmodel name\t: 12th Gen Intel(R) Core(TM) i9-12900KF\nphysical id\t: 0\ncore id\t\t: 36\n\n\
        processor\t: 3\nmodel name\t: 12th Gen Intel(R) Core(TM) i9-12900KF\nphysical id\t: 0\ncore id\t\t: 37\n\n";

    /// What an ARM kernel gives: no name, and no word on which core is which.
    const CPUINFO_ARM: &str = "processor\t: 0\nBogoMIPS\t: 48.00\nCPU implementer\t: 0x61\n\nprocessor\t: 1\nBogoMIPS\t: 48.00\nCPU implementer\t: 0x61\n\n";

    const MEMINFO: &str = "MemTotal:       65500492 kB\nMemFree:         1203948 kB\nMemAvailable:   46758480 kB\nSwapCached:            0 kB\nSwapTotal:       8388604 kB\nSwapFree:        8126460 kB\nHugePages_Total:       0\n";

    #[test]
    fn the_processor_and_its_cores() {
        assert_eq!(chip(CPUINFO).as_deref(), Some("12th Gen Intel(R) Core(TM) i9-12900KF"));
        assert_eq!(cores(CPUINFO), 3);
        assert_eq!((chip(CPUINFO_ARM), cores(CPUINFO_ARM)), (None, 2));
        assert_eq!((chip(""), cores("")), (None, 0));
    }

    #[test]
    fn processor_lists() {
        assert_eq!(cpu_list_len("16-23\n"), 8);
        assert_eq!(cpu_list_len("0-3,8"), 5);
        assert_eq!(cpu_list_len(""), 0);
        assert_eq!(cpu_list_len("7-3"), 0);
    }

    #[test]
    fn memory_fields_are_kibibytes() {
        assert_eq!(meminfo(MEMINFO, "MemTotal"), Some(65_500_492 * 1024));
        assert_eq!(meminfo(MEMINFO, "SwapFree"), Some(8_126_460 * 1024));
        // 'Mem' is the start of three names and the whole of none.
        assert_eq!(meminfo(MEMINFO, "Mem"), None);
        assert_eq!(meminfo("", "MemTotal"), None);
    }

    #[test]
    fn pressure_is_how_much_of_ten_seconds_stood_still() {
        let psi = |some: &str, full: &str| format!("some avg10={some} avg60=0.00 avg300=0.00 total=637132\nfull avg10={full} avg60=0.00 avg300=0.00 total=535729\n");
        assert_eq!(pressure(&psi("0.00", "0.00")), Pressure::Normal);
        assert_eq!(pressure(&psi("9.99", "2.00")), Pressure::Normal);
        assert_eq!(pressure(&psi("23.50", "4.10")), Pressure::Warning);
        assert_eq!(pressure(&psi("61.00", "12.00")), Pressure::Critical);
        assert_eq!(pressure(""), Pressure::Normal);
    }

    #[test]
    fn graphics_cards_and_their_memory_together() {
        assert_eq!(cards("NVIDIA GeForce RTX 3080 Ti, 12288\n"), ("NVIDIA GeForce RTX 3080 Ti".into(), 12288 << 20));
        assert_eq!(cards("NVIDIA GeForce RTX 3090, 24576\nNVIDIA GeForce RTX 3090, 24576\n"), ("2 × NVIDIA GeForce RTX 3090".into(), 49152 << 20));
        assert_eq!(cards("NVIDIA RTX A4000, 16376\nNVIDIA GeForce GTX 1050, 2048\n"), ("NVIDIA RTX A4000 + NVIDIA GeForce GTX 1050".into(), 18424 << 20));
        // No driver, no cards, or a line that isn't one.
        assert_eq!(cards(""), (String::new(), 0));
        assert_eq!(cards("No devices were found\n"), (String::new(), 0));
        assert_eq!(cards("NVIDIA GeForce RTX 3080 Ti, [N/A]\n"), (String::new(), 0));
    }

    #[test]
    fn a_program_that_is_missing_or_fails_prints_nothing() {
        assert_eq!(run("/no/such/program", &[]), None);
        assert_eq!(run("false", &[]), None);
        assert_eq!(run("echo", &["one line"]).as_deref(), Some("one line\n"));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn reads_this_machine() {
        let hw = Hardware::detect();
        assert!(hw.ram > 0, "memory size");
        assert!(!hw.chip.is_empty());
        assert!(hw.performance_cores > 0);
        assert!(hw.gpu_budget() > 0);
        assert_eq!(hw.gpu.is_empty(), hw.vram == 0);
        let memory = Memory::now();
        assert!(memory.free_percent > 0 && memory.free_percent <= 100);
        assert!(memory.swap_used <= memory.swap_total);
    }
}
