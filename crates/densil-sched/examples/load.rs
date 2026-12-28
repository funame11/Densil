//! 読み込みの時間を測る。`cargo run --release -p densil-sched --example load -- <model.dnst> [rounds=1] [cold]`
use densil_core::Result;
use densil_sched::{Config, Options, Prepared};
use std::{path::Path, time::Instant};

#[cfg(windows)]
fn forget(p: &Path) {
    use std::os::windows::fs::OpenOptionsExt;
    // キャッシュを使わない設定で開くと、Windows は、そのファイルのキャッシュを捨てる
    drop(
        std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(0x2000_0000)
            .open(p),
    );
}
/// ほかの OS では、キャッシュを残したまま測る。
#[cfg(not(windows))]
fn forget(_: &Path) {}

fn main() -> Result<()> {
    let a: Vec<_> = std::env::args().skip(1).collect();
    let path = Path::new(&a[0]);
    let cold = a.iter().any(|x| x == "cold");
    let rounds = a
        .iter()
        .find_map(|x| x.strip_prefix("rounds="))
        .map_or(1, |n| n.parse().unwrap());
    for _ in 0..rounds {
        if cold {
            forget(path);
        }
        let t = Instant::now();
        let p = Prepared::new(
            path,
            &Options {
                context: 8192,
                ..Options::default()
            },
        )?;
        let (n, prepared) = (p.total_bytes(), t.elapsed().as_secs_f64());
        let r = p.start(Config::default(), &mut |_| {})?;
        let all = t.elapsed().as_secs_f64();
        let pcie = r.engine.info()?.pcie_peak / 1e9;
        println!(
            "{:.2} GB、準備 {prepared:.2} 秒、合計 {all:.2} 秒(PCIe {pcie:.1} GB/s)",
            n as f64 / 1e9
        );
        drop(r);
    }
    Ok(())
}
