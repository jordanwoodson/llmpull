//! Print what llmpull sees of this Mac: `cargo run -p llmpull-core --example hw`
use llmpull_core::hardware::{Hardware, Memory, disk_free};

fn main() {
    let hw = Hardware::detect();
    println!("{hw:#?}");
    println!("gpu budget: {:.2} GiB of {:.0} GiB", hw.gpu_budget() as f64 / (1u64 << 30) as f64, hw.ram as f64 / (1u64 << 30) as f64);
    println!("{:#?}", Memory::now());
    println!("free disk at ~: {}", llmpull_core::fmt::human_bytes(disk_free(&llmpull_core::store::home())));
}
