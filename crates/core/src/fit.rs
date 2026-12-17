//! Will it fit: llmpull's own estimate, for when a runtime doesn't give one.

use crate::hardware::Hardware;
use crate::types::{Fit, FitInfo, Format};

pub const GB: u64 = 1_000_000_000;

/// Rough memory a model needs once loaded with a modest context. Weights load
/// at about their size on disk (MLX and GGUF alike); the context cache and
/// compute buffers add roughly 15% plus a fixed overhead. Long contexts need more.
pub fn needed_memory(size_bytes: u64) -> u64 {
    size_bytes + size_bytes * 15 / 100 + 3 * GB / 4
}

/// How something needing `need` bytes would run on this machine. A Mac's
/// memory is unified, so there is no split between GPU and CPU: past the Metal
/// budget a model still loads, but pages or crowds out everything else. Past a
/// graphics card's memory, the rest of a model runs from main memory, slower.
pub fn judge(need: u64, hw: &Hardware) -> Fit {
    if need == 0 || !hw.is_known() {
        Fit::Unknown
    } else if need <= hw.gpu_budget() {
        Fit::Full
    } else if need <= hw.ram / 10 * 9 {
        Fit::Tight
    } else {
        Fit::TooBig
    }
}

/// llmpull's estimate for a build of `size_bytes` on disk.
pub fn estimate(size_bytes: u64, hw: &Hardware) -> FitInfo {
    if size_bytes == 0 {
        return FitInfo::default();
    }
    let need = needed_memory(size_bytes);
    FitInfo { verdict: judge(need, hw), need_bytes: need, by_runtime: false }
}

/// Said of a build that is MLX where MLX doesn't run.
pub const NEEDS_A_MAC: &str = "MLX: runs on Apple Silicon only";

/// `fit`, unless nothing on this machine runs a build of `format` whatever
/// its size: MLX anywhere but on a Mac. Runtimes off a Mac call such a build
/// too big, or say nothing, and neither is the reason.
pub fn for_format(format: Format, fit: FitInfo, hw: &Hardware) -> FitInfo {
    if format == Format::Mlx && !hw.runs_mlx() { FitInfo { verdict: Fit::Unsupported, by_runtime: false, ..fit } } else { fit }
}

/// When the runtime says exactly how much memory a build needs.
pub fn from_need(need_bytes: u64, hw: &Hardware) -> FitInfo {
    FitInfo { verdict: judge(need_bytes, hw), need_bytes, by_runtime: true }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mac(ram_gb: u64, budget_gb: u64) -> Hardware {
        Hardware { chip: "Test".into(), ram: ram_gb << 30, metal_budget: budget_gb << 30, ..Hardware::default() }
    }

    #[test]
    fn verdicts() {
        let hw = mac(64, 52);
        assert_eq!(estimate(8 * GB, &hw).verdict, Fit::Full);
        assert_eq!(estimate(50 * GB, &hw).verdict, Fit::Tight);
        assert_eq!(estimate(80 * GB, &hw).verdict, Fit::TooBig);
        assert_eq!(estimate(0, &hw).verdict, Fit::Unknown);
        assert_eq!(estimate(8 * GB, &Hardware::default()).verdict, Fit::Unknown);
        assert!(from_need(10 * GB, &hw).by_runtime);
    }

    #[test]
    fn past_a_graphics_cards_memory_is_tight_until_main_memory_runs_out() {
        let hw = Hardware { chip: "Test".into(), ram: 64 << 30, gpu: "Card".into(), vram: 12 << 30, ..Hardware::default() };
        assert_eq!(estimate(8 * GB, &hw).verdict, Fit::Full);
        assert_eq!(estimate(20 * GB, &hw).verdict, Fit::Tight);
        assert_eq!(estimate(80 * GB, &hw).verdict, Fit::TooBig);
    }

    #[test]
    fn mlx_runs_on_a_mac_only() {
        let card = Hardware { chip: "Test".into(), ram: 64 << 30, gpu: "Card".into(), vram: 12 << 30, ..Hardware::default() };
        let small = estimate(4 * GB, &card);
        assert_eq!(for_format(Format::Gguf, small.clone(), &card).verdict, Fit::Full);
        let mlx = for_format(Format::Mlx, FitInfo { by_runtime: true, ..small.clone() }, &card);
        assert_eq!((mlx.verdict, mlx.need_bytes, mlx.by_runtime), (Fit::Unsupported, small.need_bytes, false));
        assert!(!mlx.verdict.runs());
        // A machine that reads as a Mac keeps the verdict it was given, and so does one nothing is known of.
        assert_eq!(for_format(Format::Mlx, small.clone(), &mac(64, 52)).verdict, Fit::Full);
        assert_eq!(for_format(Format::Mlx, FitInfo::default(), &Hardware::default()).verdict, Fit::Unknown);
    }

    #[test]
    fn a_raised_wired_limit_wins() {
        let mut hw = mac(64, 52);
        hw.wired_limit = 60 << 30;
        assert_eq!(judge(58 << 30, &hw), Fit::Full);
    }
}
