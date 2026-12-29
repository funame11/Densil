//! 長い入力を読む速さと、その内訳を測る。
//!
//! `cargo run --release -p densil-sched --example prefill -- <model.dnst> [tokens=4096] [n=16] [rounds=2] [context=8192] [vram=MiB] [no-draft] [steps]`
//!
//! `tokens` は、カンマで区切っていくつも指定できる。`steps` なら、まとめて読まずに、ふだんのステップで計算する。
//! 答えのトークン列も表示する。どう計算しても同じになるはずである。

use densil_core::{Error, Result};
use densil_engine::Sampling;
use densil_sched::{Config, Event, Options, Params, Prepared, Request};
use std::path::Path;
use std::time::Instant;

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let model = args
        .next()
        .ok_or_else(|| Error::invalid("モデルのパスが必要です"))?;
    let mut o = Options {
        context: 8192,
        ..Options::default()
    };
    let (mut lengths, mut n, mut rounds, mut read) = (vec![4096], 16, 2, true);
    for a in args {
        let bad = || Error::invalid(format!("引数 {a}"));
        let number = |v: &str| v.parse::<u32>().map_err(|_| bad());
        match a.split_once('=') {
            Some(("tokens", v)) => lengths = v.split(',').map(number).collect::<Result<_>>()?,
            Some(("n", v)) => n = number(v)?,
            Some(("rounds", v)) => rounds = number(v)?,
            Some(("context", v)) => o.context = number(v)?,
            Some(("vram", v)) => o.vram_limit = Some(u64::from(number(v)?) << 20),
            None if a == "no-draft" => o.draft = false,
            None if a == "steps" => read = false,
            _ => return Err(bad()),
        }
    }
    let config = Config {
        read,
        ..Config::default()
    };
    let mut r = Prepared::new(Path::new(&model), &o)?.start(config, &mut |_| {})?;
    let most = lengths.iter().copied().max().unwrap_or(0) as usize;
    let mut text = Vec::new();
    let names = ["ja", "en", "code"];
    for name in names.iter().cycle() {
        let path = format!("tools/quality/texts/{name}.txt");
        let one = std::fs::read_to_string(&path).map_err(|e| Error::io(path, e))?;
        text.extend(r.tokenizer.encode(&one)?);
        if text.len() >= most {
            break;
        }
    }
    let all = lengths
        .iter()
        .flat_map(|&t| (0..rounds).map(move |k| (t, k)));
    for (tokens, round) in all {
        r.sched.forget();
        let before = r.engine_stats()?;
        r.sched.submit(Request {
            loose: Vec::new(),
            shared: 0,
            prompt: text[..tokens as usize].to_vec(),
            params: Params {
                max_tokens: n,
                sampling: Sampling::GREEDY,
                stops: Vec::new(),
            },
        })?;
        let (start, mut first, mut out) = (Instant::now(), None, Vec::new());
        while !r.sched.is_idle() {
            for e in r.step()? {
                if let Event::Token { output, .. } = e {
                    if first.is_none() {
                        first = Some((start.elapsed().as_secs_f64(), r.engine_stats()?));
                    }
                    out.push(output.token);
                }
            }
        }
        let Some((sec, at)) = first else {
            return Err(Error::Engine("1 つも出力しませんでした".into()));
        };
        let s = at.since(&before);
        let ms = |ns: u64| ns as f64 / 1e6 / s.steps as f64;
        println!(
            "{round}: 入力 {tokens} トークン {sec:.2} 秒(毎秒 {:.1})、{} ステップ、1 ステップ {:.0} ms",
            f64::from(tokens) / sec,
            s.steps,
            ms(s.step_ns),
        );
        println!(
            "   1 ステップあたり: GPU の計算 {:.0} ms、RAM 側 {:.0} ms、GPU が転送を待つ {:.0} ms、転送 {:.0} ms({:.2} GB)",
            ms(s.gpu_busy_ns),
            ms(s.ram_ns),
            ms(s.gpu_wait_ns),
            ms(s.copy_ns),
            s.copy_bytes as f64 / 1e9 / s.steps as f64,
        );
        let rest = start.elapsed().as_secs_f64() - sec;
        println!("   続き {} トークン {rest:.2} 秒 {out:?}", out.len());
    }
    let i = r.engine.info()?;
    println!(
        "VRAM {} / {} MiB、固定メモリ {} MiB、PCIe {:.1} GB/s",
        i.vram_used >> 20,
        i.vram_budget >> 20,
        i.pinned_used >> 20,
        i.pcie_peak / 1e9
    );
    for l in r.take_log() {
        println!("{l}");
    }
    Ok(())
}
