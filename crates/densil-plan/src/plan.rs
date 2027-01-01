//! 重みの置き場所を決める。
//!
//! | 段 | 内容 |
//! |---|---|
//! | Tier 0 | KV キャッシュ、作業領域、転送用リングバッファ |
//! | Tier 1 | ドラフター |
//! | Tier 2 | Attention と出力ヘッド |
//! | Tier 3 | VRAM に常駐させる FFN |

use crate::calibrate::Calibration;
use crate::cost::Prediction;
use crate::layout::{Ffn, KV_BLOCK, MAX_READ, RING_SLOTS, Sizes};
use crate::machine::{Budget, Reserve};
use crate::timeline::{self, Step};
use densil_core::{Error, Result, Shortage, pick, tr};
use serde::Serialize;

/// FFN 1 層の担当。値は C ABI と共有する。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[repr(u32)]
pub enum Place {
    /// VRAM に置き、GPU が計算する。
    Resident = 0,
    /// 固定メモリに置き、PCIe で送って GPU が計算する。
    Streamed = 1,
    /// 通常の RAM に置き、CPU と内蔵 GPU が計算する。
    Ram = 2,
}

/// 仕様 §5 の 3 つの領域。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum Region {
    /// ρ ≥ 1。毎ステップ読む重みがすべて VRAM に載る。
    AllInVram,
    /// ρ_tier2 ≤ ρ < 1。FFN の一部が RAM にある。
    Offload,
    /// ρ < ρ_tier2。Attention の一部も RAM に置き、使うたびに GPU へ送る。
    LowVram,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Request {
    /// 速度を最適にするトークン数。
    pub tokens: f64,
    /// 生成 1 ステップあたりの、入力処理のステップの数。
    pub prefill: f64,
    pub draft: bool,
    /// 転送する層数。`None` ならコストモデルで選び、実行中も調整する。
    pub streamed: Option<u32>,
    /// CUDA 用に固定してよい RAM の上限。
    pub pinned_limit: u64,
    /// 層の大きさが違うときに、試す配置の数。
    pub search: u32,
    /// KV に使っていない VRAM を、KV が伸びるまで FFN に使う。
    pub lend: bool,
}

impl Default for Request {
    fn default() -> Self {
        Self {
            tokens: 1.0,
            prefill: 1.0 / PREFILL,
            draft: false,
            streamed: None,
            // 2.6 GB まで固定しても速度が落ちないことを実測した(docs/DESIGN.md 3.1)。3.4 GB も動作を確認済み
            pinned_limit: 3_500_000_000,
            search: 40_000,
            lend: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Plan {
    pub region: Region,
    /// VRAM に置ける重み ÷ 毎ステップ読む重み。
    pub rho: f64,
    /// Attention と出力ヘッド ÷ 毎ステップ読む重み。
    pub rho_tier2: f64,
    pub layers: Vec<Place>,
    /// Attention の重みを RAM に置き、使うたびに送る層(LowVram のときだけ)。
    pub attn_streamed: Vec<bool>,
    /// 実行中に、転送と RAM 側のどちらにもできる層。重みを両方の並びで置く。
    pub movable: Vec<bool>,
    /// VRAM に常駐する層の重みを、RAM にも置くか。置いてあれば、実行中に VRAM を減らせる。
    pub backed: bool,
    /// 常駐する層のうち、KV が伸びたら RAM へ移して場所を譲るもの。譲る順に並ぶ。RAM にも重みを置く。
    pub lent: Vec<usize>,
    /// `lent` の先頭から 0 層、1 層、… を譲ったときに、VRAM に置けるグローバル層の KV のブロックの数。最後は
    /// 必要な数のすべて。空なら、始めにすべてを確保して変えない。
    pub open_blocks: Vec<u32>,
    /// VRAM の KV を減らしている間も、始めからすべてを確保したときと同じだけの KV を残せるか。
    pub keeps_all: bool,
    /// 実行中に、最も多いときに使う VRAM。
    pub vram_peak: u64,
    /// 固定メモリに置く FFN。いま転送していない写しも含む。
    pub pinned_pool: u64,
    /// 書き出しを使い回すために、RAM に残す線形 Attention の状態の数。
    pub saved_states: u32,
    /// VRAM からあふれた KV を移すために、RAM に置くブロックの数(グローバル、ローカル)。
    pub saved_blocks: [u32; 2],
    /// 実行中に RAM が空いたときに、そこまで増やしてよい数。
    pub saved_most: [u32; 2],
    pub draft: bool,
    pub vram: VramUse,
    pub ram: RamUse,
    pub budget: Budget,
    #[serde(skip)]
    pub predicted: Prediction,
    /// 利用者に伝えること(ドラフターを外したなど)。
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
pub struct VramUse {
    pub kv_and_work: u64,
    pub ring: u64,
    pub draft: u64,
    pub tier2: u64,
    pub tier3: u64,
}

impl VramUse {
    pub fn total(&self) -> u64 {
        self.kv_and_work + self.ring + self.draft + self.tier2 + self.tier3
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
pub struct RamUse {
    pub embedding: u64,
    pub pinned: u64,
    pub shared: u64,
    /// GPU へ送る Attention。
    pub attn: u64,
    /// 担当を変えるための写し。
    pub spare: u64,
    /// 線形 Attention の、残しておく状態。
    pub states: u64,
    /// VRAM からあふれた KV。使い始めるまで確保しない。
    pub kv: u64,
}

impl RamUse {
    pub fn total(&self) -> u64 {
        self.embedding + self.pinned + self.shared + self.attn + self.spare + self.states + self.kv
    }
}

impl Plan {
    pub fn count(&self, p: Place) -> u32 {
        self.layers.iter().filter(|&&x| x == p).count() as u32
    }

    pub fn attn_in_ram(&self) -> u32 {
        self.attn_streamed.iter().filter(|&&x| x).count() as u32
    }

    /// 担当と写しの置き方から、FFN が使うメモリを数え直す。
    fn account(&mut self, s: &Sizes) {
        let (mut vram, mut pinned, mut shared, mut spare, mut pool) = (0, 0, 0, 0, 0);
        for (l, f) in s.ffn.iter().enumerate() {
            let movable = self.movable[l];
            match self.layers[l] {
                // 初めから RAM の層と同じ写しを置き、VRAM にいる間も残す
                Place::Resident if self.lent.contains(&l) => {
                    vram += f.native;
                    shared += f.ram;
                    spare += f.backed() - f.ram;
                }
                Place::Resident => {
                    vram += f.native;
                    spare += if self.backed { f.backed() } else { 0 };
                }
                Place::Streamed => {
                    pinned += f.native;
                    pool += f.native;
                    spare += if movable { f.ram } else { 0 };
                }
                Place::Ram => {
                    shared += f.ram;
                    // 固定メモリの写し
                    spare += if movable { f.native } else { 0 };
                    pool += if movable { f.native } else { 0 };
                }
            }
        }
        self.vram.tier3 = vram;
        self.pinned_pool = pool;
        (self.ram.pinned, self.ram.shared, self.ram.spare) = (pinned, shared, spare);
    }

    fn predict(&self, s: &Sizes, cal: &Calibration, tokens: f64) -> Prediction {
        let sent = s.load(&self.layers).sent + self.ram.attn;
        Prediction {
            step_s: self.step(s, cal, &self.layers, tokens).step_s,
            streamed_gb: sent as f64 / 1e9,
        }
    }

    /// 担当を `places` にしたときの、1 ステップの時間。
    pub fn step(&self, s: &Sizes, cal: &Calibration, places: &[Place], tokens: f64) -> Step {
        timeline::step(&cal.at(tokens), s, places, &self.attn_streamed)
    }

    fn fits(&self, r: Request) -> bool {
        self.ram.total() <= self.budget.ram && self.pinned_pool + self.ram.attn <= r.pinned_limit
    }

    /// 始めから KV をすべて確保する計画に変える。譲る層は、初めから RAM に置く。
    pub fn settle(&mut self, s: &Sizes) {
        let Some(&open) = self.open_blocks.first() else {
            return;
        };
        for l in std::mem::take(&mut self.lent) {
            self.layers[l] = Place::Ram;
        }
        self.open_blocks.clear();
        let (all, now) = (s.growing.fixed(), s.growing.bytes(open));
        self.vram.kv_and_work = (self.vram.kv_and_work + all).saturating_sub(now);
        self.account(s);
        self.vram_peak = self.vram.total();
    }

    /// 実行中の RAM の空き `free` から、RAM に移してよい KV のブロックの数を決め直す。変えなくてよければ `None`。
    ///
    /// `now` はいまの数、`warm` はそのうちもうメモリを確保してある数。空いていれば、始めからそれだけ空いていたとして
    /// 起動するときと同じように決める。足りなければ、まだ確保していない分をやめ、会話 1 つの分だけを残す。
    /// `limit` は、全体で使ってよい RAM の上限。2 つ目に、VRAM の KV を減らしても、残せる量が変わらないかを返す。
    pub fn resaved(
        &self,
        s: &Sizes,
        limit: Option<u64>,
        (now, warm): ([u32; 2], [u32; 2]),
        free: u64,
    ) -> Option<([u32; 2], bool)> {
        const MIB: u64 = 1 << 20;
        if free < 1024 * MIB {
            let least = least_saved(s);
            let n = [0, 1].map(|k| now[k].min(warm[k].max(least[k])));
            return (n != now).then_some((n, false));
        }
        let rest = (free + s.saved(warm)).saturating_sub(Reserve::default().ram);
        let own = self.ram.total() - self.ram.kv;
        let rest = rest.min(limit.map_or(u64::MAX, |l| l.saturating_sub(own)));
        let (n, whole) = save_blocks(s, self.open_blocks.first().copied(), rest);
        let n = [0, 1].map(|k| n[k].max(now[k]));
        // 空きの小さな揺れでは変えない
        let more = n == self.saved_most || s.saved(n) >= s.saved(now) + 64 * MIB;
        (n != now && more).then_some((n, whole))
    }

    /// 転送用の枠に要る大きさ。
    fn slot(&self, s: &Sizes) -> u64 {
        let sent = s.ffn.iter().zip(&self.layers);
        let sent = sent.filter(|(_, p)| **p == Place::Streamed);
        sent.map(|(f, _)| f.native).max().unwrap_or(0)
    }

    /// 転送する層を `streamed` 層にしたときの担当。計画で選んだ層を優先し、間隔をそろえて増減する。
    pub fn rebalanced(&self, streamed: u32) -> Vec<Place> {
        let mut v = self.layers.clone();
        let of = |p| (0..v.len()).filter(move |&l| self.movable[l] && self.layers[l] == p);
        let (chosen, more): (Vec<_>, Vec<_>) =
            (of(Place::Streamed).collect(), of(Place::Ram).collect());
        let k = (streamed as usize).min(chosen.len() + more.len());
        chosen.iter().for_each(|&l| v[l] = Place::Ram);
        let mut put = |from: &[usize], k: usize| {
            for i in 0..k {
                v[from[(2 * i + 1) * from.len() / (2 * k)]] = Place::Streamed;
            }
        };
        put(&chosen, k.min(chosen.len()));
        put(&more, k.saturating_sub(chosen.len()));
        v
    }

    /// 層ごとに、重みを置いておく場所。1 << 担当 のビットで表す。
    pub fn copies(&self) -> Vec<u32> {
        let bit = |p: Place| 1 << p as u32;
        let both = bit(Place::Streamed) | bit(Place::Ram);
        let of = |(l, &p): (usize, &Place)| match p {
            _ if self.movable[l] => both,
            Place::Resident if self.backed || self.lent.contains(&l) => bit(p) | bit(Place::Ram),
            _ => bit(p),
        };
        self.layers.iter().enumerate().map(of).collect()
    }
}

/// 入力処理のステップのトークン数。
const PREFILL: f64 = 64.0;

/// 焼きなましで、はじめに受け入れる悪化の割合。
const HEAT: f64 = 0.01;

/// 実行中に増やせる、転送する層の数。
const SPARE_STREAMS: usize = 12;
/// RAM に残す、線形 Attention の状態の数の上限。会話ごとに 2 つほど使う。
const SAVED_STATES: u64 = 8;
/// 空きが少なくても、先に取り置く状態の数。会話 1 つの終わりとその手前と、ファイルに書くための 1 つ。
const LEAST_STATES: u64 = 3;
/// VRAM からあふれた KV を移すために使う RAM の上限。
const SAVED_KV: u64 = 2 << 30;

/// VRAM を FFN に貸すときに、始めから確保する KV のトークン数。
const LEAST_KV: u32 = 16_384;

/// 計画を立てる。ドラフターが入らなければ外して計算し直す。
///
/// ドラフターのために Attention の一部を毎回送ることになっても、外さない。どちらが速いかは、
/// 1 ステップに進む数が分かる側で比べる。
pub fn plan(s: &Sizes, b: Budget, r: Request, cal: &Calibration) -> Result<Plan> {
    let first = solve(s, b, r, cal);
    if !r.draft || first.is_ok() {
        return first;
    }
    let mut p = solve(s, b, Request { draft: false, ..r }, cal)?;
    p.notes.push(tr!(
        "There is not enough VRAM, so the plan leaves out the drafter ({} MiB)",
        "VRAM が足りないため、ドラフター({} MiB)を使わずに計画しました",
        s.draft >> 20
    ));
    Ok(p)
}

fn solve(s: &Sizes, b: Budget, r: Request, cal: &Calibration) -> Result<Plan> {
    let n = s.n_layer();
    let kv_and_work = s.kv + s.work;
    let draft = if r.draft { s.draft } else { 0 };
    let base = kv_and_work + draft + s.head;
    // 出力ヘッドと KV は必ず VRAM に置く
    if base > b.vram {
        return Err(Error::Shortage(vec![Shortage {
            what: pick(
                "VRAM (the minimum for the KV cache, working memory and output head)",
                "VRAM(KV キャッシュ、作業領域、出力ヘッドの最小の枠)",
            ),
            required: base,
            available: b.vram,
        }]));
    }
    // 載りきらないときは、どの層を外しても足りるよう、最大の層で数える
    let fit = |free: u64| {
        if free >= s.attn_total {
            return n;
        }
        u32::try_from(free / s.attn_layer.max(1)).map_or(n, |f| f.min(n))
    };
    let resident_attn = |k: u32| {
        if k == n {
            s.attn_total
        } else {
            u64::from(k) * s.attn_layer
        }
    };
    let mut attn_fit = fit(b.vram - base);
    if attn_fit < n {
        // 送り先の分だけ、常駐できる Attention が減る
        let need = base + RING_SLOTS * s.attn_layer;
        if need > b.vram {
            return Err(Error::Shortage(vec![Shortage {
                what: pick(
                    "VRAM (the minimum for the KV cache, working memory, output head and transfers)",
                    "VRAM(KV キャッシュ、作業領域、出力ヘッド、転送用の最小の枠)",
                ),
                required: need,
                available: b.vram,
            }]));
        }
        attn_fit = fit(b.vram - need);
    }
    let attn_in_ram = n - attn_fit;
    let tier2 = s.head + resident_attn(attn_fit);
    let free = b.vram - base - resident_attn(attn_fit);

    // 転送用の枠の大きさの候補。枠を小さくすると、送れる層は減るが、常駐できる層が増える
    let mut slots: Vec<u64> = s.ffn.iter().map(|f| f.native).collect();
    slots.sort_unstable();
    let mut slots = [100, 90, 75, 50]
        .map(|q| slots[(slots.len() - 1) * q / 100])
        .to_vec();
    slots.dedup();
    let weights = s.weights() as f64;
    let with_slot = |streamed: u32, slot: u64, even: f64| -> Option<Plan> {
        let ring = RING_SLOTS * slot;
        let left = free.checked_sub(ring)?;
        let mut layers = vec![Place::Ram; n as usize];
        if attn_in_ram == 0 {
            layers = assign(&s.ffn, left, streamed, slot, even)?;
        }
        let mut p = Plan {
            region: Region::Offload,
            rho: 0.0,
            rho_tier2: s.tier2() as f64 / weights,
            layers,
            attn_streamed: spaced(n, attn_in_ram),
            movable: vec![false; n as usize],
            backed: false,
            lent: Vec::new(),
            open_blocks: Vec::new(),
            keeps_all: false,
            vram_peak: 0,
            pinned_pool: 0,
            saved_states: 0,
            saved_blocks: [0; 2],
            saved_most: [0; 2],
            draft: r.draft,
            vram: VramUse {
                kv_and_work,
                ring,
                draft,
                tier2,
                tier3: 0,
            },
            ram: RamUse {
                embedding: s.embedding,
                attn: u64::from(attn_in_ram) * s.attn_layer,
                ..RamUse::default()
            },
            budget: b,
            predicted: Prediction {
                step_s: 0.0,
                streamed_gb: 0.0,
            },
            notes: Vec::new(),
        };
        p.account(s);
        p.region = match (attn_in_ram, p.count(Place::Resident)) {
            (0, k) if k == n => Region::AllInVram,
            (0, _) => Region::Offload,
            _ => Region::LowVram,
        };
        p.rho = (b.vram - kv_and_work - draft - ring) as f64 / weights;
        if p.pinned_pool + p.ram.attn > r.pinned_limit {
            return None;
        }
        p.predicted = p.predict(s, cal, r.tokens);
        Some(p)
    };
    // 入力処理では、転送する層を増やせる。転送用の枠があれば、多くのトークンをまとめて読むこともできる。
    // 最も速い方法で見込む
    let score = |p: &Plan| {
        let resident = p.count(Place::Resident);
        let others: Vec<&Ffn> = (s.ffn.iter().zip(&p.layers))
            .filter_map(|(f, &x)| (x != Place::Resident).then_some(f))
            .collect();
        let all = others.len() as u64;
        let sum = |f: fn(&Ffn) -> u64| others.iter().map(|x| f(x)).sum::<u64>() / all.max(1);
        let (ram, native) = (sum(|f| f.ram), sum(|f| f.native));
        let time = |k: u64| {
            let t = cal.predict(
                (all - k) * ram,
                k * native + p.ram.attn,
                resident + k as u32,
                PREFILL,
            );
            t.map_or(f64::MAX, |t| t.step_s)
        };
        let most = if p.vram.ring > 0 { all } else { 0 };
        let fill = (0..=most).map(time).fold(f64::MAX, f64::min);
        let read = cal.read(all * native + p.ram.attn, n);
        let read = read.at(MAX_READ.into()) * PREFILL / f64::from(MAX_READ);
        let fill = if most > 0 || all == 0 {
            fill.min(read)
        } else {
            fill
        };
        p.predicted.step_s + r.prefill * fill
    };
    let faster = |a: Plan, b: Plan| if score(&b) < score(&a) { b } else { a };
    // 大きさがそろっていれば、並びは 1 通りしかない
    let same = s.ffn.iter().all(|f| *f == s.ffn[0]);
    let spreads: &[f64] = if same { &[0.0] } else { &[0.0, 0.25, 0.5, 1.0] };
    let candidate = |streamed: u32| -> Option<Plan> {
        match (streamed, attn_in_ram) {
            (0, 0) => with_slot(0, 0, 0.0),
            (0, _) => with_slot(0, s.attn_layer, 0.0),
            // Attention も載りきらないときは、リングバッファより Attention を優先する
            (_, 1..) => None,
            _ => slots
                .iter()
                .flat_map(|&slot| spreads.iter().map(move |&e| (slot, e)))
                .filter_map(|(slot, e)| with_slot(streamed, slot, e))
                .reduce(faster),
        }
    };
    // 送る Attention が固定メモリの上限に収まるだけ、常駐させなければならない
    let none = candidate(0).ok_or_else(|| {
        let sent = (r.pinned_limit / s.attn_layer.max(1)).min(u64::from(n));
        Error::Shortage(vec![Shortage {
            what: pick(
                "VRAM (the KV cache, working memory, output head and most of the attention weights)",
                "VRAM(KV キャッシュ、作業領域、出力ヘッド、Attention の大部分)",
            ),
            required: base + (RING_SLOTS + u64::from(n) - sent) * s.attn_layer,
            available: b.vram,
        }])
    })?;
    let mut best = match r.streamed {
        Some(k) => candidate(k.min(n)).ok_or_else(|| {
            Error::invalid(tr!(
                "streaming {k} layers (exceeds the VRAM or pinned memory limit)",
                "{k} 層の転送(VRAM か固定メモリの上限を超えます)"
            ))
        })?,
        // RAM に置く層がなければ、送る必要もない
        None if none.region == Region::AllInVram => none,
        None => (1..=n).map_while(candidate).fold(none, faster),
    };
    if !same && attn_in_ram == 0 && best.region != Region::AllInVram {
        improve(&mut best, s, r, cal);
        best.rho = (b.vram - kv_and_work - draft - best.vram.ring) as f64 / weights;
    }
    if best.ram.total() > b.ram {
        return Err(Error::Shortage(vec![Shortage {
            what: pick(
                "RAM (weights that do not fit in VRAM, and input embeddings)",
                "RAM(VRAM に載らない重みと入力埋め込み)",
            ),
            required: best.ram.total(),
            available: b.ram,
        }]));
    }
    // 転送のための写しにも、半分は残す
    let left = (b.ram - best.ram.total()).saturating_sub(s.saved([1; 2]));
    if let Some(n) = left.checked_div(s.state) {
        let n = (n / 2).max(n.min(LEAST_STATES)).min(SAVED_STATES);
        best.saved_states = n as u32;
        best.ram.states = n * s.state;
    }
    // 会話を 1 つ残す分は、写しより先に取り置く。なければ、短いリクエストが入るたびに読み直して、何分もかかる
    let hold = s.saved(least_saved(s)).min(b.ram - best.ram.total());
    best.budget.ram -= hold;
    if r.streamed.is_none() {
        spare(&mut best, s, r);
    }
    best.vram_peak = best.vram.total();
    if r.lend && r.streamed.is_none() {
        lend(&mut best, s, r, cal);
    }
    best.budget.ram += hold;
    save(&mut best, s);
    Ok(best)
}

/// KV の VRAM は、会話が伸びるまで使わない。それまでは FFN を常駐させておき、伸びたら 1 層ずつ譲らせる。
///
/// 渡される計画は、KV をすべて確保しても収まるもの。層をすべて譲ればその計画に戻るので、足りなくなることはない。
fn lend(p: &mut Plan, s: &Sizes, r: Request, cal: &Calibration) {
    let g = &s.growing;
    let start = (LEAST_KV / KV_BLOCK).min(g.blocks);
    if g.arrays.is_empty() || start == g.blocks {
        return;
    }
    // KV と常駐する FFN に使える量
    let room = p.budget.vram - (p.vram.total() - p.vram.tier3 - g.fixed());
    let spread = |v: Vec<usize>| -> Vec<usize> {
        // 黄金比の倍数の順に選ぶと、途中で打ち切ってもほぼ等間隔になる
        let at = |i: usize| (i as f64 * 0.618_033_988_749_895).fract();
        let mut order: Vec<usize> = (0..v.len()).collect();
        order.sort_by(|&a, &b| at(a).total_cmp(&at(b)));
        order.into_iter().map(|i| v[i]).collect()
    };
    let of = |x| {
        let all = (0..p.layers.len()).filter(|&l| p.layers[l] == x && !p.movable[l]);
        spread(all.collect())
    };
    let (idle, own) = (of(Place::Ram), of(Place::Resident));
    let mut added = Vec::new();
    let mut used = p.vram.tier3;
    for l in idle {
        let more = used + s.ffn[l].native;
        if more + g.bytes(start) <= room {
            used = more;
            added.push(l);
        }
    }
    while !added.is_empty() {
        let mut q = p.clone();
        added.iter().for_each(|&l| q.layers[l] = Place::Resident);
        let mut left: u64 = (0..q.layers.len())
            .filter(|&l| q.layers[l] == Place::Resident)
            .map(|l| s.ffn[l].native)
            .sum();
        q.open_blocks = vec![g.fit(room.saturating_sub(left))];
        q.vram_peak = 0;
        // 後から加えた順に譲れば、残りは等間隔に近いままになる。割り当ての端数で足りなければ、もとの層も譲る
        for &l in added.iter().rev().chain(&own) {
            let open = q.open_blocks[q.lent.len()];
            q.vram_peak = q.vram_peak.max(left + g.bytes(open));
            if open == g.blocks {
                break;
            }
            left -= s.ffn[l].native;
            q.lent.push(l);
            q.open_blocks.push(g.fit(room.saturating_sub(left)));
        }
        let last = q.open_blocks[q.lent.len()];
        q.vram_peak = q.vram_peak.max(left + g.bytes(last)) + p.budget.vram - room;
        q.account(s);
        if last == g.blocks && !q.lent.is_empty() && q.fits(r) {
            // 割り当ての端数があるので、ほとんど貸さないときは、固定で確保するより多いこともある
            let now = g.bytes(q.open_blocks[0]);
            let less = g.fixed().saturating_sub(now);
            q.vram.kv_and_work = (q.vram.kv_and_work + now).saturating_sub(g.fixed());
            q.rho += less as f64 / s.weights() as f64;
            q.predicted = q.predict(s, cal, r.tokens);
            *p = q;
            return;
        }
        added.pop();
    }
}

/// 長い会話を 1 つ、RAM に残すのに要るブロックの数。ローカル層は、続きを計算するのに要る数の 3 回分ほど。
fn least_saved(s: &Sizes) -> [u32; 2] {
    let n = [s.blocks[0].div_ceil(8), s.blocks[1].div_ceil(4)];
    let (size, most) = (s.saved(n), SAVED_KV / 4);
    n.map(|n| match size > most {
        true => (u128::from(n) * u128::from(most) / u128::from(size)) as u32,
        false => n,
    })
}

/// RAM の余り `rest` のうち、VRAM からあふれた KV に使うブロックの数。半分までを使い、少なくとも会話 1 つの分は、
/// できるだけ取る。
///
/// `open` は、KV の VRAM を減らして始めるときの、始めのブロックの数。その分も置けるかどうかを、2 つ目に返す。
fn save_blocks(s: &Sizes, open: Option<u32>, rest: u64) -> ([u32; 2], bool) {
    let (few, want) = (least_saved(s), s.saved(s.blocks));
    let least = s.saved(few);
    let left = (rest / 2).max(least.min(rest)).min(SAVED_KV);
    let mut n = s.blocks;
    if want > left && left >= least {
        for k in 0..2 {
            let more = u128::from(n[k] - few[k]) * u128::from(left - least);
            n[k] = few[k] + (more / u128::from(want - least)) as u32;
        }
    } else if want > left {
        // ローカル層は、続きを計算するのに要る数がそろわなければ役に立たない。ファイルに書くための 1 つだけを置く
        let share = (u128::from(few[0]) * u128::from(left) / u128::from(least)) as u32;
        let one = if s.block[1] > 0 { 1 } else { share.max(1) };
        n = [one, 1];
        if s.saved(n) > rest {
            n = [0; 2];
        }
    }
    // VRAM の KV を減らしている間は、その分も RAM に置く
    let mut whole = false;
    if let Some(open) = open
        && n[0] > 0
    {
        let rest = rest.saturating_sub(s.saved(n)) / 2;
        let want = s.growing.blocks - open;
        let more = rest.checked_div(s.block[0]).unwrap_or(0);
        n[0] += want.min(u32::try_from(more).unwrap_or(u32::MAX));
        whole = u64::from(want) <= more;
    }
    (n, whole)
}

/// 会話を残す場所を決める。足りなければ知らせる。
fn save(p: &mut Plan, s: &Sizes) {
    let rest = p.budget.ram - p.ram.total();
    let open = p.open_blocks.first().copied();
    (p.saved_blocks, p.keeps_all) = save_blocks(s, open, rest);
    p.saved_most = save_blocks(s, open, u64::MAX).0;
    p.ram.kv = s.saved(p.saved_blocks);
    let least = s.saved(least_saved(s));
    if rest < least || (s.state > 0 && p.saved_states < 2) {
        let more = least.saturating_sub(rest).max(1 << 20);
        p.notes.push(tr!(
            "There is not enough free RAM to hold a conversation while another request runs. Long conversations may be read again, which can take minutes. Close other programs to free about {} MiB more",
            "空き RAM が足りず、別のリクエストの間、会話の計算を RAM に残せません。長い会話を読み直して、数分かかることがあります。ほかのプログラムを閉じて、あと {} MiB ほど空けてください",
            (more + least_states(p, s)).div_ceil(1 << 20)
        ));
    }
}

/// 取り置けなかった状態の分。
fn least_states(p: &Plan, s: &Sizes) -> u64 {
    LEAST_STATES.saturating_sub(p.saved_states.into()) * s.state
}

/// 担当を少しずつ変えて、速い配置を探す(焼きなまし)。
///
/// 待ちが出るかどうかは、層の大きさと並びの組み合わせで決まり、選び方の式だけでは分からない。
/// 乱数列は決まっているので、同じ条件なら同じ計画になる。
fn improve(p: &mut Plan, s: &Sizes, r: Request, cal: &Calibration) {
    let n = p.layers.len() as u64;
    let other = p.vram.total() - p.vram.ring - p.vram.tier3;
    let mut x = 0x9e37_79b9_7f4a_7c15u64;
    let mut random = |n: u64| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x >> 16) % n
    };
    let mut q = p.clone();
    let mut now = q.predicted.step_s;
    for i in 0..r.search {
        let left = 1.0 - f64::from(i) / f64::from(r.search);
        let heat = HEAT * p.predicted.step_s * left * left;
        let old = q.layers.clone();
        q.layers.swap(random(n) as usize, random(n) as usize);
        // 転送する層の数が決まっていなければ、担当の数も変える
        if r.streamed.is_none() && random(2) == 0 {
            let to = [Place::Resident, Place::Streamed, Place::Ram][random(3) as usize];
            q.layers[random(n) as usize] = to;
        }
        q.vram.ring = RING_SLOTS * q.slot(s);
        q.account(s);
        let fits = other + q.vram.ring + q.vram.tier3 <= q.budget.vram && q.fits(r);
        let time = match fits {
            true => q.step(s, cal, &q.layers, r.tokens).step_s,
            false => f64::MAX,
        };
        let chance = random(1 << 20) as f64 / f64::from(1 << 20);
        if time < now || (fits && chance < ((now - time) / heat).exp()) {
            now = time;
            if time < p.predicted.step_s {
                *p = q.clone();
                p.predicted = p.predict(s, cal, r.tokens);
            }
        } else {
            q.layers = old;
        }
    }
}

/// RAM の余りに、担当を変えるための写しを置く。
fn spare(p: &mut Plan, s: &Sizes, r: Request) {
    // 転送用の枠に収まる層だけを、転送に変えられる
    let slot = p.vram.ring / RING_SLOTS;
    let all = 0..p.layers.len();
    let pool: Vec<usize> = all
        .filter(|&l| p.layers[l] == Place::Ram && s.ffn[l].native <= slot)
        .collect();
    // 転送を 1 層増やすごとに、固定メモリの写しが 1 つ増える。転送の層には、RAM 側の写しも要る
    // 増やせなくても、転送の層に RAM 側の写しがあれば、減らすことはできる
    let more = match p.count(Place::Streamed) {
        0 => 0..0,
        _ => 0..pool.len().min(SPARE_STREAMS) + 1,
    };
    for k in more.rev() {
        let mut q = p.clone();
        q.movable = p.layers.iter().map(|&x| x == Place::Streamed).collect();
        for i in 0..k {
            q.movable[pool[(2 * i + 1) * pool.len() / (2 * k)]] = true;
        }
        q.account(s);
        if q.fits(r) {
            *p = q;
            break;
        }
    }
    if p.count(Place::Resident) > 0 {
        let mut q = p.clone();
        q.backed = true;
        q.account(s);
        if q.fits(r) {
            *p = q;
        }
    }
}

/// VRAM の `left` バイトに収まるだけ常駐させ、残りから `streamed` 層を転送にする。
fn assign(ffn: &[Ffn], left: u64, streamed: u32, slot: u64, spread_out: f64) -> Option<Vec<Place>> {
    let n = ffn.len() as u32;
    let first = ffn[0];
    if ffn.iter().all(|f| *f == first) {
        let fit = left / first.native.max(1);
        let resident = u32::try_from(fit).map_or(n, |f| f.min(n - streamed));
        return Some(spread(n, resident, streamed));
    }
    if streamed == 0 && ffn.iter().map(|f| f.native).sum::<u64>() <= left {
        return Some(vec![Place::Resident; ffn.len()]);
    }
    // VRAM の 1 バイトあたりで、RAM 側の仕事を最も減らせる層から常駐させる。
    // ただし得な層が固まっていると、RAM 側と転送の層も固まり、待ちが増える。`spread_out` が 1 に近いほど、
    // 損得より間隔を優先する。黄金比の倍数の順に選ぶと、途中で打ち切ってもほぼ等間隔になる
    let gain = |l: usize| ffn[l].ram as f64 / ffn[l].native.max(1) as f64;
    let even = |l: usize| (l as f64 * 0.618_033_988_749_895).fract();
    let mut order: Vec<usize> = (0..ffn.len()).collect();
    order.sort_by(|&a, &b| {
        let by_gain = gain(b).total_cmp(&gain(a));
        by_gain.then(even(a).total_cmp(&even(b)))
    });
    if spread_out > 0.0 {
        let mut key = vec![0.0; ffn.len()];
        for (rank, &l) in order.iter().enumerate() {
            let rank = rank as f64 / ffn.len() as f64;
            key[l] = (1.0 - spread_out) * rank + spread_out * even(l);
        }
        order.sort_by(|&a, &b| key[a].total_cmp(&key[b]));
    }
    let mut v = vec![Place::Ram; ffn.len()];
    // 枠に収まる層を、転送のために残す
    let mut spare = ffn.iter().filter(|f| f.native <= slot).count() as u32;
    let mut left = left;
    for l in order {
        let small = ffn[l].native <= slot;
        if ffn[l].native > left || (small && spare <= streamed) {
            continue;
        }
        v[l] = Place::Resident;
        left -= ffn[l].native;
        spare -= u32::from(small);
    }
    choose_streamed(&mut v, ffn, streamed, slot).then_some(v)
}

/// 常駐しない層から `count` 層を、間隔をそろえて転送にする。枠 `slot` に収まる層が足りなければ偽。
fn choose_streamed(v: &mut [Place], ffn: &[Ffn], count: u32, slot: u64) -> bool {
    let pool: Vec<usize> = (0..v.len())
        .filter(|&l| v[l] != Place::Resident && ffn[l].native <= slot)
        .collect();
    let count = count as usize;
    if count > pool.len() {
        return false;
    }
    for x in v.iter_mut().filter(|x| **x == Place::Streamed) {
        *x = Place::Ram;
    }
    for i in 0..count {
        let part = &pool[i * pool.len() / count..(i + 1) * pool.len() / count];
        // 区間の中では、送る量のわりに RAM 側の仕事が減る層。同じなら中央の層
        let gain = |l: usize| ffn[l].ram as f64 / ffn[l].native.max(1) as f64;
        let mut best = part[part.len() / 2];
        for &l in part {
            if gain(l) > gain(best) {
                best = l;
            }
        }
        v[best] = Place::Streamed;
    }
    true
}

/// n 層のうち、等間隔に選んだ k 層。
fn spaced(n: u32, k: u32) -> Vec<bool> {
    let mut v = vec![false; n as usize];
    (0..k).for_each(|i| v[((2 * i + 1) * n / (2 * k)) as usize] = true);
    v
}

/// 3 種類の担当を等間隔に混ぜる。RAM 側の計算中に、次の転送を進められる。
fn spread(n: u32, resident: u32, streamed: u32) -> Vec<Place> {
    let mut v = vec![Place::Ram; n as usize];
    let mut put = |count: u32, p: Place, phase: f64| {
        for i in 0..count {
            let at = (f64::from(i) + phase) * f64::from(n) / f64::from(count);
            let mut l = at as usize % v.len();
            while v[l] != Place::Ram {
                l = (l + 1) % v.len();
            }
            v[l] = p;
        }
    };
    put(streamed, Place::Streamed, 0.5);
    put(resident, Place::Resident, 0.25);
    v
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    const GB: u64 = 1_000_000_000;

    fn even(n: u64) -> Ffn {
        Ffn {
            native: n,
            ram: n,
            same: true,
        }
    }

    /// Muse Glimmer 1.5 30B とほぼ同じ大きさ。
    fn muse() -> Sizes {
        Sizes {
            ffn: vec![even(207_200_000); 52],
            attn_layer: 44_400_000,
            attn_total: 52 * 44_400_000,
            head: 698_700_000,
            embedding: 698_700_000,
            draft: 1_761_100_000,
            kv: 200_000_000,
            work: 60_000_000,
            state: 0,
            block: [0; 2],
            blocks: [0; 2],
            growing: crate::layout::Growing::default(),
        }
    }

    /// 16K から 128K まで KV を増やせる場合。
    fn growing(mut s: Sizes, tokens: u32) -> Sizes {
        s.growing.blocks = tokens / KV_BLOCK;
        let block = 2 * 256 * 128;
        for block in [block, block, 2048, 2048] {
            s.growing.arrays.push(crate::layout::Array {
                layers: 13,
                stride: u64::from(s.growing.blocks.next_multiple_of(32)) * block,
                block,
            });
        }
        s.kv += s.growing.fixed();
        s.block[0] = s.growing.fixed() / u64::from(s.growing.blocks);
        s.blocks[0] = s.growing.blocks;
        s
    }

    fn check_lent(p: &Plan, s: &Sizes) {
        let g = &s.growing;
        assert_eq!(p.open_blocks.len(), p.lent.len() + 1);
        assert_eq!(p.open_blocks.last(), Some(&g.blocks));
        assert!(p.open_blocks.is_sorted());
        let mut used = p.vram.total();
        let mut peak = used;
        for (k, l) in p.lent.iter().enumerate() {
            assert_eq!(p.layers[*l], Place::Resident);
            assert_eq!(p.copies()[*l], 0b101, "RAM にも置く");
            used += g.bytes(p.open_blocks[k + 1]) - g.bytes(p.open_blocks[k]);
            used -= s.ffn[*l].native;
            assert!(used <= p.budget.vram, "{k}: {used}");
            peak = peak.max(used);
        }
        assert_eq!(p.vram_peak, peak);
        assert!(p.ram.total() <= p.budget.ram);
    }

    /// 長い会話に備えても、短い間は、短い会話だけに備えたときと同じくらい FFN を常駐させる。
    #[test]
    fn the_cache_lends_its_vram_until_it_grows() {
        let cal = Calibration::example();
        let b = budget(7_300_000_000, 20_000_000_000);
        let r = Request {
            tokens: 8.0,
            draft: true,
            ..Default::default()
        };
        let base = muse();
        let short = plan(&growing(base.clone(), 16_384), b, r, &cal).unwrap();
        for tokens in [65_536, 131_072, 262_144] {
            let s = growing(base.clone(), tokens);
            let r = Request { lend: true, ..r };
            let (fixed, p) = (
                plan(&s, b, Request { lend: false, ..r }, &cal).unwrap(),
                plan(&s, b, r, &cal).unwrap(),
            );
            check_lent(&p, &s);
            assert!(fixed.open_blocks.is_empty() && fixed.lent.is_empty());
            assert!(p.open_blocks[0] >= 64);
            assert!(p.count(Place::Resident) + 1 >= short.count(Place::Resident));
            assert!(p.count(Place::Resident) > fixed.count(Place::Resident));
            assert!(p.predicted.step_s < fixed.predicted.step_s);
            // RAM が足りれば、残せる会話の量も減らない
            let kept = |p: &Plan| p.saved_blocks[0] + p.open_blocks.first().unwrap_or(&0);
            if p.keeps_all {
                assert_eq!(kept(&p), kept(&fixed) + s.growing.blocks);
            }
            // 増減できない PC では、始めからすべてを確保する計画に戻せる
            let mut q = p.clone();
            q.settle(&s);
            assert!(q.lent.is_empty() && q.open_blocks.is_empty());
            assert!(q.vram.total() <= b.vram && q.ram.total() <= b.ram);
            assert_eq!(q.vram_peak, q.vram.total());
        }
        // 短い会話だけなら、貸すものがない
        let r = Request { lend: true, ..r };
        let p = plan(&growing(base, 16_384), b, r, &cal).unwrap();
        assert!(p.lent.is_empty() && p.open_blocks.is_empty());
        assert_eq!(p.vram_peak, p.vram.total());
    }

    /// 空き RAM が少なくても、写しを減らして、会話 1 つを残す場所を取る。取れなければ知らせる。
    #[test]
    fn a_conversation_keeps_its_place_when_ram_is_short() {
        const M: u64 = 1 << 20;
        let s = Sizes {
            block: [1_750_000, 15_500_000],
            blocks: [512, 108],
            ..growing(muse(), 131_072)
        };
        let r = Request {
            lend: true,
            tokens: 8.0,
            ..Request::default()
        };
        let least = least_saved(&s);
        assert!(
            s.saved(least) <= SAVED_KV / 4 && least[1] >= 27,
            "{least:?}"
        );
        let mut seen = [0; 3];
        for ram in (6_000..24_000).step_by(100) {
            let Ok(p) = plan(&s, budget(7_200 * M, ram * M), r, &Calibration::example()) else {
                continue;
            };
            assert!(p.ram.total() <= p.budget.ram && p.ram.kv == s.saved(p.saved_blocks));
            let enough = (0..2).all(|k| p.saved_blocks[k] >= least[k]);
            assert_eq!(enough, p.notes.is_empty(), "{ram}: {:?}", p.saved_blocks);
            // 足りないのは、重みだけでいっぱいのときに限る
            let weights = p.ram.total() - p.ram.kv - p.ram.spare;
            assert!(enough || p.budget.ram - weights < s.saved(least), "{ram}");
            let left = p.budget.ram - p.ram.total();
            assert!(p.saved_blocks[1] > 0 || left < s.saved([1, 1]));
            seen[if enough {
                2
            } else {
                p.saved_blocks[1].min(1) as usize
            }] += 1;
        }
        assert!(seen[1] > 0 && seen[2] > 50, "{seen:?}");
    }

    /// 起動した後に RAM が空けば、始めから空いていたときと同じだけ残せるようになる。
    #[test]
    fn room_for_conversations_follows_the_free_ram() {
        const M: u64 = 1 << 20;
        let s = Sizes {
            block: [1_750_000, 15_500_000],
            blocks: [512, 108],
            ..growing(muse(), 131_072)
        };
        let r = Request {
            lend: true,
            tokens: 8.0,
            ..Request::default()
        };
        let at = |ram| plan(&s, budget(7_200 * M, ram), r, &Calibration::example()).unwrap();
        let rich = at(40_000 * M);
        assert_eq!(rich.saved_blocks, rich.saved_most);
        // 会話を残す場所を、ほとんど取れない
        let base = rich.ram.total() - rich.ram.kv - rich.ram.spare;
        let poor = at(base + 20 * M);
        assert!(poor.saved_blocks[0] < 10 && poor.saved_blocks[1] == 1);
        let reserve = Reserve::default().ram;
        let again = |now, warm, free| poor.resaved(&s, None, (now, warm), free);
        let start = (poor.saved_blocks, poor.saved_blocks);
        assert_eq!(again(start.0, start.1, reserve + 10 * M), None);
        // 空いた分の半分までを使う。まだ確保していない分を、空きと数え違えない
        let (n, whole) = again(start.0, start.1, reserve + 1600 * M).unwrap();
        let used = s.saved(n);
        assert!(!whole && (780 * M..1300 * M).contains(&used), "{n:?}");
        assert_eq!(again(n, start.1, reserve + 1600 * M), None);
        // すべて使った後の空きから決めても、変わらない
        let left = reserve + 1600 * M - (used - s.saved(start.1));
        assert_eq!(again(n, n, left), None);
        // 十分に空いた
        assert_eq!(
            again(n, n, reserve + 20_000 * M),
            Some((poor.saved_most, true))
        );
        assert_eq!(again(poor.saved_most, n, reserve + 20_000 * M), None);
        // 足りなくなれば、まだ使っていない分をやめる。会話 1 つの分と、使った分は残す
        let (least, most) = (least_saved(&s), poor.saved_most);
        assert_eq!(again(most, start.1, 900 * M), Some((least, false)));
        assert_eq!(again(most, most, 900 * M), None);
        // 利用者が決めた上限は超えない
        let limit = poor.ram.total() + 700 * M;
        let capped = poor.resaved(&s, Some(limit), start, reserve + 20_000 * M);
        assert!(s.saved(capped.unwrap().0) <= 700 * M + poor.ram.kv);
    }

    proptest! {
        /// 層の大きさがばらばらで、RAM へ移すと形が変わるものがあっても、どの段でも予算に収まる。
        #[test]
        fn lending_never_exceeds_the_budget(
            vram in 2_500u64..12_000, ram in 4_000u64..32_000, tokens in 1u32..300_000, use_draft: bool,
            ffn in prop::collection::vec((20u64..400, 100u64..300, any::<bool>()), 8..60), same_size: bool, attn in 1u64..100,
        ) {
            const M: u64 = 1 << 20;
            let ffn = ffn.iter().map(|x| if same_size { ffn[0] } else { *x });
            let ffn = ffn.map(|(native, ram, same)| Ffn { native: native * M, ram: native * M * if same { 100 } else { ram } / 100, same });
            let ffn: Vec<_> = ffn.collect();
            let s = Sizes { attn_layer: attn * M, attn_total: ffn.len() as u64 * attn * M, draft: 700 * M, ffn, ..muse() };
            let s = growing(s, tokens.next_multiple_of(KV_BLOCK));
            let r = Request { tokens: 8.0, draft: use_draft, lend: true, search: 200, ..Request::default() };
            if let Ok(p) = plan(&s, budget(vram * M, ram * M), r, &Calibration::example())
                && !p.lent.is_empty()
            {
                check_lent(&p, &s);
            }
        }
    }

    fn budget(vram: u64, ram: u64) -> Budget {
        Budget { vram, ram }
    }

    fn run(b: Budget, r: Request) -> Result<Plan> {
        plan(&muse(), b, r, &Calibration::example())
    }

    #[test]
    fn three_regions() {
        let r = Request {
            tokens: 16.0,
            ..Request::default()
        };
        let p = run(budget(7 * GB, 20 * GB), r).unwrap();
        assert_eq!(p.region, Region::Offload);
        assert!(p.rho > p.rho_tier2 && p.rho < 1.0, "{p:?}");
        assert!(p.count(Place::Streamed) > 0);
        // 転送する層は実行中に増減でき、常駐する層にも写しがある
        assert!(p.backed);
        let most = p.movable.iter().filter(|&&m| m).count() as u32;
        for k in 0..=most + 2 {
            let v = p.rebalanced(k);
            let count = |p| v.iter().filter(|&&x| x == p).count() as u32;
            assert_eq!(count(Place::Streamed), k.min(most));
            assert_eq!(count(Place::Resident), p.count(Place::Resident));
            for (l, c) in p.copies().into_iter().enumerate() {
                assert!(c >> v[l] as u32 & 1 == 1, "層 {l} の写しがない");
            }
        }
        assert_eq!(p.rebalanced(p.count(Place::Streamed)), p.layers);

        let p = run(budget(20 * GB, 20 * GB), r).unwrap();
        assert_eq!(
            (p.region, p.count(Place::Resident)),
            (Region::AllInVram, 52)
        );
        assert!(p.rho >= 1.0 && p.vram.ring == 0);

        let p = run(budget(2 * GB, 20 * GB), r).unwrap();
        assert_eq!(p.region, Region::LowVram);
        assert!(p.rho < p.rho_tier2 && p.attn_in_ram() > 0);
        assert_eq!(p.vram.ring, 2 * muse().attn_layer);
    }

    #[test]
    fn drops_the_drafter_when_it_does_not_fit() {
        let r = Request {
            draft: true,
            ..Request::default()
        };
        let p = run(budget(7 * GB, 20 * GB), r).unwrap();
        assert!(p.draft && p.notes.is_empty());
        // Attention の一部を送れば載るときは、外さない
        let p = run(budget(4 * GB, 20 * GB), r).unwrap();
        assert!(p.draft && p.notes.is_empty() && p.attn_in_ram() > 0);
        assert_eq!(p.region, Region::LowVram);
        let p = run(budget(2 * GB, 20 * GB), r).unwrap();
        assert!(!p.draft && p.notes[0].contains("drafter"));
    }

    #[test]
    fn reports_what_is_missing() {
        for (b, what) in [
            (budget(GB / 2, 20 * GB), "VRAM"),
            (budget(7 * GB, 3 * GB), "RAM"),
        ] {
            match run(b, Request::default()) {
                Err(Error::Shortage(s)) => {
                    assert!(s[0].what.starts_with(what), "{s:?}");
                    assert!(s[0].missing() > 0);
                }
                r => panic!("{r:?}"),
            }
        }
    }

    /// 配布されている Qwen3.8 27B GSQ-RCO IQ3_XXS の、実際の大きさ。
    fn gsq() -> Sizes {
        #[rustfmt::skip]
        let native = [
            15300, 15470, 19550, 19720, 22270, 21590, 23290, 20910, 19550, 18870, 19720, 18190, 18190, 23460, 16830, 20400, 18190, 18190, 21590, 20230, 19550, 20910, 20910, 23290, 22950, 26010, 24650, 23290, 22270, 21760, 21080, 26350, 22440, 21080, 27030, 23630, 23290, 28220, 26010, 22950, 25840, 27540, 24820, 24820, 25670, 23630, 23630, 23800, 20400, 28220, 26010, 27030, 27880, 28560, 28050, 30260, 29240, 28050, 28050, 30940, 30940, 26010, 28050, 35360,
        ];
        #[rustfmt::skip]
        let ram = [
            37740, 37740, 37740, 39440, 37740, 37740, 37740, 37740, 37740, 37740, 39440, 37740, 37740, 37740, 37740, 39440, 37740, 37740, 37740, 37740, 37740, 37740, 37740, 37740, 37740, 37740, 37740, 37740, 37740, 39440, 39440, 39100, 39440, 39440, 37740, 37740, 37740, 37740, 37740, 37740, 39440, 37400, 39440, 39440, 37740, 37740, 37740, 39440, 39440, 37740, 37740, 37740, 37740, 37400, 37740, 37740, 37740, 37740, 37740, 37400, 37400, 37740, 39440, 37400,
        ];
        let page = |(n, r): (u64, u64)| Ffn {
            native: n << 12,
            ram: r << 12,
            same: false,
        };
        Sizes {
            ffn: native.into_iter().zip(ram).map(page).collect(),
            attn_layer: 59_281_408,
            attn_total: 2_808_242_176,
            head: 675_450_880,
            embedding: 661_524_480,
            draft: 1_186_881_536,
            kv: 274_825_216,
            work: 354_991_104,
            state: 153_944_064,
            block: [0; 2],
            blocks: [0; 2],
            growing: crate::layout::Growing::default(),
        }
    }

    /// すべての配置を試した、最も速い時間。
    fn exhaustive(p: &Plan, s: &Sizes, cal: &Calibration, tokens: f64) -> f64 {
        let room = p.budget.vram - (p.vram.total() - p.vram.ring - p.vram.tier3);
        let kinds = [Place::Resident, Place::Streamed, Place::Ram];
        let n = s.ffn.len() as u32;
        let mut best = f64::MAX;
        for code in 0..3usize.pow(n) {
            let v: Vec<_> = (0..n).map(|l| kinds[code / 3usize.pow(l) % 3]).collect();
            let sum = |of: Place| v.iter().zip(&s.ffn).filter(move |(p, _)| **p == of);
            let resident: u64 = sum(Place::Resident).map(|(_, f)| f.native).sum();
            let slot = sum(Place::Streamed).map(|(_, f)| f.native).max();
            if resident + RING_SLOTS * slot.unwrap_or(0) <= room {
                best = best.min(p.step(s, cal, &v, tokens).step_s);
            }
        }
        best
    }

    #[test]
    fn mixed_sizes_match_an_exhaustive_search() {
        let all = gsq();
        let ffn: Vec<Ffn> = all.ffn.iter().copied().skip(3).step_by(6).collect();
        let n = ffn.len() as u64;
        let total: u64 = ffn.iter().map(|f| f.native).sum();
        let s = Sizes {
            ffn,
            attn_total: n * all.attn_layer,
            ..all
        };
        // 直列時間は層の数に比例する
        let mut cal = Calibration::example();
        for q in &mut cal.points {
            q.serial_s *= n as f64 / 64.0;
        }
        for (part, tokens) in [(4, 1.0), (4, 16.0), (6, 8.0), (7, 16.0)] {
            let r = Request {
                tokens,
                prefill: 0.0,
                ..Request::default()
            };
            let vram = s.tier2() + s.kv + s.work + total * part / 10;
            let p = plan(&s, budget(vram, 32 * GB), r, &cal).unwrap();
            assert!(p.vram.total() <= vram);
            let over = p.predicted.step_s / exhaustive(&p, &s, &cal, tokens) - 1.0;
            println!("{part}0 %、T = {tokens}: 最良との差 {:.2} %", over * 100.0);
            assert!((-1e-9..0.03).contains(&over), "{over}");
        }
    }

    /// 64 層では総当たりができないので、手間を 10 倍にした探索と比べる。
    #[test]
    fn mixed_sizes_are_close_to_a_long_search() {
        let (s, cal) = (gsq(), Calibration::example());
        let gap = |vram: u64, draft: bool, tokens: f64| {
            let of = |search| {
                let r = Request {
                    tokens,
                    prefill: 0.0,
                    draft,
                    search,
                    ..Request::default()
                };
                let p = plan(&s, budget(vram << 20, 32 * GB), r, &cal).unwrap();
                assert_eq!(p.draft, draft);
                assert!(p.vram.total() <= vram << 20);
                // 転送を減らすこともできる
                let most = p.movable.iter().filter(|&&m| m).count() as u32;
                assert!(most >= p.count(Place::Streamed));
                p.predicted.step_s
            };
            let over = of(Request::default().search) / of(400_000) - 1.0;
            println!(
                "VRAM {vram} MiB、ドラフター {draft}、T = {tokens}: 差 {:.2} %",
                over * 100.0
            );
            assert!(over < 0.03, "{over}");
        };
        std::thread::scope(|scope| {
            for (vram, draft) in [(7_060, true), (7_060, false), (9_000, true)] {
                scope.spawn(move || [1.0, 16.0].map(|t| gap(vram, draft, t)));
            }
        });
    }

    /// 層の大きさがそろっていなくても、すべて載るかは合計で決める。
    #[test]
    fn uneven_layers_fit_by_their_total() {
        let s = Sizes {
            ffn: (0..52).map(|l| even(100_000_000 + l * 3_000_000)).collect(),
            draft: 0,
            ..muse()
        };
        let need = s.weights() + s.kv + s.work;
        let go = |vram| {
            plan(
                &s,
                budget(vram, 20 * GB),
                Request::default(),
                &Calibration::example(),
            )
        };
        let p = go(need).unwrap();
        assert_eq!((p.region, p.vram.total()), (Region::AllInVram, need));
        assert_eq!(go(need - 1).unwrap().region, Region::Offload);
    }

    #[test]
    fn roles_are_interleaved() {
        let v = spread(52, 10, 12);
        let gaps = |p| {
            let at: Vec<_> = (0..52).filter(|&l| v[l] == p).collect();
            at.windows(2).map(|w| w[1] - w[0]).max().unwrap()
        };
        assert!(
            gaps(Place::Streamed) <= 5 && gaps(Place::Resident) <= 7,
            "{v:?}"
        );
    }

    proptest! {
        #[test]
        fn never_exceeds_the_budget(
            vram in 0u64..24_000, ram in 0u64..32_000, ffn in prop::collection::vec((1u64..400, 100u64..300, any::<bool>()), 1..80), same_size: bool, attn in 1u64..100,
            head in 0u64..900, draft in 0u64..2000, kv in 0u64..2000, state in 0u64..400, block in prop::array::uniform2(0u64..30), blocks in prop::array::uniform2(0u32..300), uneven in 0u64..20, use_draft: bool, streamed in prop::option::of(0u32..80), tokens in 1f64..64.0,
        ) {
            const M: u64 = 1 << 20;
            // 最大の層より小さい層があるモデル
            let n = ffn.len() as u32;
            let ffn = ffn.iter().map(|x| if same_size { ffn[0] } else { *x });
            let ffn = ffn.map(|(native, ram, same)| Ffn { native: native * M, ram: native * M * if same { 100 } else { ram } / 100, same }).collect();
            let less = (u64::from(n) - 1) * (attn * M / 100 * uneven);
            let s = Sizes { ffn, attn_layer: attn * M, attn_total: u64::from(n) * attn * M - less, head: head * M, embedding: head * M, draft: draft * M, kv: kv * M, work: 60 * M, state: state * M, block: block.map(|n| n * M), blocks, growing: crate::layout::Growing::default() };
            let b = budget(vram * M, ram * M);
            let r = Request { tokens, draft: use_draft, streamed, search: 200, ..Request::default() };
            let cal = Calibration::example();
            match plan(&s, b, r, &cal) {
                Ok(p) => {
                    prop_assert!(p.vram.total() <= b.vram);
                    prop_assert!(p.ram.total() <= b.ram);
                    prop_assert!(p.pinned_pool + p.ram.attn <= r.pinned_limit);
                    let has = |c: &u32, p: Place| c >> p as u32 & 1 == 1;
                    let copies = p.copies();
                    let sum = |of: &dyn Fn(&Ffn, &u32) -> u64| s.ffn.iter().zip(&copies).map(|(f, c)| of(f, c)).sum::<u64>();
                    let ram = sum(&|f, c| if !has(c, Place::Ram) { 0 } else if has(c, Place::Resident) { f.backed() } else { f.ram });
                    prop_assert_eq!(p.pinned_pool + ram, p.ram.pinned + p.ram.shared + p.ram.spare);
                    prop_assert_eq!(p.pinned_pool, sum(&|f, c| if has(c, Place::Streamed) { f.native } else { 0 }));
                    // 転送しうる層は、どれも転送用の枠に収まる
                    let slot = p.vram.ring / RING_SLOTS;
                    prop_assert!(s.ffn.iter().zip(&copies).all(|(f, c)| !has(c, Place::Streamed) || f.native <= slot));
                    if let Some(k) = streamed && p.attn_in_ram() == 0 && p.region != Region::AllInVram {
                        prop_assert_eq!(p.count(Place::Streamed), k.min(n));
                    }
                    prop_assert_eq!(p.layers.len(), n as usize);
                    let of = |place| s.ffn.iter().zip(&p.layers).filter(move |(_, p)| **p == place);
                    prop_assert_eq!(p.vram.tier3, of(Place::Resident).map(|(f, _)| f.native).sum::<u64>());
                    prop_assert_eq!(p.ram.shared, of(Place::Ram).map(|(f, _)| f.ram).sum::<u64>());
                    prop_assert_eq!(p.ram.states, u64::from(p.saved_states) * s.state);
                    prop_assert_eq!(p.ram.kv, (0..2).map(|k| u64::from(p.saved_blocks[k]) * s.block[k]).sum::<u64>());
                    prop_assert!(p.ram.kv <= SAVED_KV);
                    if p.attn_in_ram() == 0 || uneven == 0 {
                        prop_assert_eq!(p.vram.tier2 + p.ram.attn, s.tier2());
                    } else {
                        prop_assert!(p.vram.tier2 + p.ram.attn >= s.tier2());
                    }
                }
                Err(Error::Shortage(list)) => {
                    prop_assert!(list.iter().all(|x| x.missing() > 0));
                    // 不足していると答えた量を足せば、同じ理由では断らない
                    let x = &list[0];
                    let b = if x.what.starts_with("VRAM") { budget(b.vram + x.missing(), b.ram) } else { budget(b.vram, b.ram + x.missing()) };
                    let again = plan(&s, b, r, &cal);
                    prop_assert!(!matches!(&again, Err(Error::Shortage(l)) if l[0].what == x.what), "{:?}", again);
                }
                Err(Error::Invalid(_)) => prop_assert!(streamed.is_some()),
                Err(e) => prop_assert!(false, "{}", e),
            }
        }
    }
}
