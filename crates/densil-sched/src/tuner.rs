//! FFN の担当の調整。
//!
//! 最もよい分担は、1 ステップのトークン数 T と、発熱で変わる帯域で決まる。ステップごとの実測で
//! 係数を直し続け、次のステップの T に合う層の数を選ぶ。

use densil_core::Result;
use densil_engine::Stats;
use densil_plan::{Calibration, Place, Plan, ReadTime, Sizes, Step};

/// 担当を変えると、先読みした重みを捨てて送り直す。そのために失う秒数。
const SWITCH_S: f64 = 0.04;
/// KV に譲った層を VRAM へ戻し、後でまた譲るのにかかる秒数。古い会話の KV を RAM との間で往復させる時間も含む。
const RETURN_S: f64 = 0.3;
/// 1 回の実測を係数に反映する割合。
const RATE: f64 = 0.15;
/// ステップのうち、転送していた時間がこの割合を超えたら、転送が律速と見なす。
const BUSY: f64 = 0.85;

pub struct Tuner {
    /// 実測で更新する係数。
    live: Calibration,
    /// `live` の、これまでの平均。次の起動のために残す。
    mean: Calibration,
    observed: u32,
    /// 担当を変えた直後か、まだ 1 度も計算していないか。
    moved: bool,
    plan: Plan,
    sizes: Sizes,
    /// 転送する層の数ごとの担当。
    options: Vec<Vec<Place>>,
    /// 固定する場合の、転送する層の数。
    fixed: Option<u32>,
    streamed: u32,
    /// メモリの空きが足りないために、VRAM から外している層の数。
    evicted: u32,
    /// KV に譲っている層の数。
    yielded: u32,
    /// 譲った層を戻さなかったために失った秒数と、それがいくつになったら戻すか。
    waste: f64,
    patience: f64,
    /// いまの担当を続けたために失った秒数。
    regret: f64,
    /// 担当を変えた回数。
    pub changes: u64,
}

impl Tuner {
    pub fn new(c: &Calibration, plan: &Plan, s: &Sizes, fixed: Option<u32>) -> Self {
        let mut t = Self {
            live: c.clone(),
            mean: c.clone(),
            observed: 0,
            moved: true,
            plan: plan.clone(),
            sizes: s.clone(),
            options: Vec::new(),
            fixed,
            streamed: plan.count(Place::Streamed),
            evicted: 0,
            yielded: 0,
            waste: 0.0,
            patience: RETURN_S,
            regret: 0.0,
            changes: 0,
        };
        t.evict(0);
        t
    }

    /// 実測で直した係数の、平均。
    ///
    /// 最後の値は、発熱や、たまたま遅かったステップの影響を受けている。
    pub fn learned(&self) -> &Calibration {
        &self.mean
    }

    /// 次の 1 ステップは、重みを送り直すので、いつもより長くかかるか。
    pub fn moved(&self) -> bool {
        self.moved
    }

    pub fn streamed(&self) -> u32 {
        self.streamed
    }
    pub fn evicted(&self) -> u32 {
        self.evicted
    }

    /// いまの担当。
    pub fn places(&self) -> Vec<Place> {
        self.option(self.streamed).to_vec()
    }

    /// VRAM から外せる層を、外す順に。KV に譲る層が先に来る。
    fn removable(&self) -> Vec<usize> {
        let p = &self.plan;
        let own = |l: &usize| p.layers[*l] == Place::Resident && !p.lent.contains(l);
        let own = (0..p.layers.len()).filter(own).filter(|_| p.backed);
        p.lent.iter().copied().chain(own).collect()
    }

    /// `out` 層を外したときの担当。
    fn without(&self, streamed: u32, out: u32) -> Vec<Place> {
        let mut v = self.plan.rebalanced(streamed);
        let all = self.removable().into_iter().take(out as usize);
        all.for_each(|l| v[l] = Place::Ram);
        v
    }

    fn refresh(&mut self) {
        let out = self.yielded + self.evicted;
        let all = 0..=self.most();
        self.options = all.map(|k| self.without(k, out)).collect();
    }

    /// メモリの空きを増やすために、VRAM から外す層の数を決める。KV に譲った層は数えない。
    pub fn evict(&mut self, layers: u32) {
        self.evicted = layers;
        self.refresh();
    }

    /// あと何層を [`Tuner::evict`] で外せるか。いま外しているものも含む。
    pub fn spare_layers(&self) -> u32 {
        (self.removable().len() as u32).saturating_sub(self.yielded)
    }

    /// [`Tuner::evict`] で外している層を、VRAM に戻すのに要る量。
    pub fn evicted_bytes(&self) -> u64 {
        let all = self.removable().into_iter().skip(self.yielded as usize);
        let gone = all.take(self.evicted as usize);
        gone.map(|l| self.sizes.ffn[l].native).sum()
    }

    /// KV に譲っている層の数。
    pub fn yielded(&self) -> u32 {
        self.yielded
    }

    /// `layers` 層を KV に譲る。
    pub fn give(&mut self, layers: u32) {
        self.yielded = layers;
        self.waste = 0.0;
        self.moved = true;
        self.refresh();
    }

    /// 0 層、1 層、… を譲ったときに使える KV のブロックの数。譲る層がなければ空。
    pub fn open_blocks(&self) -> &[u32] {
        &self.plan.open_blocks
    }

    /// VRAM の KV を減らしても、残せる会話の量が変わらないか。
    pub fn keeps_all(&self) -> bool {
        self.plan.keeps_all
    }

    /// RAM に残せる量が変わった。
    pub fn set_keeps_all(&mut self, yes: bool) {
        self.plan.keeps_all = yes;
    }

    /// KV が `blocks` 個を使うために、譲る層の数。
    pub fn needed(&self, blocks: u32) -> u32 {
        let all = self.open_blocks();
        let n = all.partition_point(|&n| n < blocks);
        n.min(all.len().saturating_sub(1)) as u32
    }

    /// `to` 層まで戻せるのに譲ったままで、T トークンのステップを 1 回計算する。もう戻すべきなら真。
    ///
    /// 失った時間の合計が、戻してまた譲る手間を超えたときにだけ戻す。短い会話が続くときの損も、長い会話へすぐに
    /// 戻るときの損も、最善の倍までに収まる。
    pub fn should_return(&mut self, to: u32, tokens: usize) -> bool {
        let t = tokens as f64;
        let less = self.without(self.streamed.min(self.most()), to + self.evicted);
        let best = self.plan.step(&self.sizes, &self.live, &less, t).step_s;
        self.waste += (self.time(self.streamed, t) - best).max(0.0);
        self.waste >= self.patience
    }

    /// 戻せなかった。しばらく試さない。
    pub fn put_off(&mut self) {
        self.waste = 0.0;
        self.patience *= 2.0;
    }

    #[cfg(test)]
    pub fn set_patience(&mut self, seconds: f64) {
        self.patience = seconds;
    }

    /// 戻すかどうかを、初めから考え直す。
    pub fn no_waste(&mut self) {
        self.waste = 0.0;
    }

    fn most(&self) -> u32 {
        self.plan.movable.iter().filter(|&&m| m).count() as u32
    }

    fn option(&self, streamed: u32) -> &[Place] {
        &self.options[streamed.min(self.most()) as usize]
    }

    fn step(&self, c: &Calibration, streamed: u32, t: f64) -> Step {
        self.plan.step(&self.sizes, c, self.option(streamed), t)
    }

    fn time(&self, streamed: u32, t: f64) -> f64 {
        self.step(&self.live, streamed, t).step_s
    }

    /// T トークンのステップで最も速い、転送する層の数。
    fn best(&self, t: f64) -> u32 {
        if let Some(n) = self.fixed {
            return n.min(self.most());
        }
        (0..=self.most())
            .min_by(|&a, &b| self.time(a, t).total_cmp(&self.time(b, t)))
            .unwrap_or(0)
    }

    /// T = 1 から順の、最もよい担当で動かしたときの予測。
    pub fn predict(&self, most: u32) -> Vec<f64> {
        (1..=most)
            .map(|t| self.time(self.best(t.into()), t.into()))
            .collect()
    }

    /// 長い入力をまとめて読む時間の予測。常駐しない重みを、すべて GPU へ送る。
    pub fn predict_read(&self) -> ReadTime {
        let places = self.places();
        let ffn = self.sizes.ffn.iter().zip(&places);
        let sent = ffn.filter(|(_, p)| **p != Place::Resident);
        let sent = sent.map(|(f, _)| f.native).sum::<u64>() + self.plan.ram.attn;
        self.live.read(sent, places.len() as u32)
    }

    /// 次のステップの担当を変えるべきなら、新しい担当を返す。
    ///
    /// 変えなかったために失った時間の合計が、変える手間を超えたときにだけ変える。
    pub fn choose(&mut self, tokens: usize) -> Option<Vec<Place>> {
        let t = tokens as f64;
        let best = self.best(t);
        if best == self.streamed {
            self.regret = 0.0;
            return None;
        }
        self.regret += self.time(self.streamed, t) - self.time(best, t);
        if self.regret < SWITCH_S {
            return None;
        }
        self.streamed = best;
        self.moved = true;
        self.regret = 0.0;
        self.changes += 1;
        Some(self.places())
    }

    /// 1 ステップの実測から、係数を直す。
    pub fn observe(&mut self, tokens: usize, s: &Stats) -> Result<()> {
        let t = tokens as f64;
        let sec = |ns: u64| ns as f64 / 1e9;
        let step = sec(s.step_ns);
        if step <= 0.0 || std::mem::take(&mut self.moved) {
            return Ok(());
        }
        let p = self.live.at(t);
        let gb = |b: u64, ns: u64| b as f64 / ns.max(1) as f64;
        let load = self.sizes.load(self.option(self.streamed));
        let sent = (load.sent + self.plan.ram.attn) as f64;
        let copy_s = match s.copy_ns {
            0 => sent / (p.pcie * 1e9),
            ns => sec(ns),
        };
        let bound = copy_s > BUSY * step;
        // 他のアプリなどによる一時的な遅れに引きずられないよう、1 回の影響を抑える
        let ratio = |new: f64, old: f64| (new / old).clamp(0.5, 2.0);
        let ram = match s.ram_bytes {
            0 => 1.0,
            b => ratio(gb(b + (p.drag * sent) as u64, s.ram_ns), p.ram_side),
        };
        // 転送していた時間だけで割るので、転送が律速でなくても分かる
        let pcie = match s.copy_ns {
            0 => 1.0,
            ns => ratio(gb(s.copy_bytes, ns), p.pcie),
        };
        let lag = match self.sizes.ffn.len() as f64 - f64::from(load.gpu) {
            ram if sent > 0.0 => ram * p.lag_s,
            _ => 0.0,
        };
        let known = sec(s.ram_ns) + f64::from(load.gpu) * p.gpu_ffn_s + lag;
        let rest = if bound {
            // 転送待ちが長すぎて、直列時間は隠れている。GPU が計算していた時間には、待ちを含まない
            match s.gpu_busy_ns {
                0 => step - known,
                busy => (sec(busy) + sec(s.ram_ns)).min(step) - known,
            }
        } else {
            step - known - self.step(&self.live, self.streamed, t).wait_s
        };
        let serial = match ratio(rest.max(1e-3), p.serial_s) {
            r if bound => r.min(1.0),
            r => r,
        };
        for q in &mut self.live.points {
            let near = RATE * (-(q.tokens / t).log2().abs()).exp();
            q.ram_side *= ram.powf(near);
            q.pcie *= pcie.powf(near);
            q.serial_s *= serial.powf(near);
        }
        // 長く動かしたら、古いステップの重みを下げる
        self.observed = (self.observed + 1).min(500);
        let share = 1.0 / f64::from(self.observed);
        for (m, q) in self.mean.points.iter_mut().zip(&self.live.points) {
            m.ram_side += (q.ram_side - m.ram_side) * share;
            m.pcie += (q.pcie - m.pcie) * share;
            m.serial_s += (q.serial_s - m.serial_s) * share;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use densil_plan::{Budget, Ffn, Request, Sizes, plan};

    const FFN: u64 = 207_000_000;

    fn setup(c: &Calibration) -> (Plan, Sizes) {
        let s = Sizes {
            ffn: vec![
                Ffn {
                    native: FFN,
                    ram: FFN,
                    same: true
                };
                52
            ],
            attn_layer: 44_000_000,
            attn_total: 52 * 44_000_000,
            head: 699_000_000,
            embedding: 699_000_000,
            draft: 1_600_000_000,
            kv: 200_000_000,
            work: 60_000_000,
            state: 0,
            block: [0; 2],
            blocks: [0; 2],
            growing: densil_plan::layout::Growing::default(),
        };
        let b = Budget {
            vram: 7_300_000_000,
            ram: 20_000_000_000,
        };
        let r = Request {
            tokens: 8.0,
            draft: true,
            ..Request::default()
        };
        (plan(&s, b, r, c).unwrap(), s)
    }

    /// 真の係数で動く機械の、1 ステップ分の実測。
    fn run(truth: &Tuner, t: usize) -> Stats {
        let time = truth.step(&truth.live, truth.streamed, t as f64);
        let p = truth.live.at(t as f64);
        let load = truth.sizes.load(&truth.places());
        let gpu = p.serial_s + f64::from(load.gpu) * p.gpu_ffn_s;
        let ns = |s: f64| (s * 1e9) as u64;
        Stats {
            steps: 1,
            step_ns: ns(time.step_s),
            ram_ns: ns(time.step_s - time.wait_s - gpu),
            ram_bytes: load.ram,
            copy_ns: ns(time.copy_s),
            copy_bytes: load.sent,
            gpu_busy_ns: ns(gpu),
            ..Stats::default()
        }
    }

    /// 読む時間は、短ければ転送、長ければ計算で決まる。VRAM から外した層は、転送に加わる。
    #[test]
    fn reads_send_everything_outside_the_vram() {
        let c = Calibration::example();
        let (p, s) = setup(&c);
        let mut t = Tuner::new(&c, &p, &s, None);
        let (r, resident) = (t.predict_read(), p.count(Place::Resident));
        let want = |out: u32| f64::from(52 - resident + out) * FFN as f64 / 9.9e9;
        assert!((r.sent - want(0)).abs() < 1e-9);
        let full = 0.180 + 52.0 * (0.0009 + 0.00004 * 64.0);
        assert!((r.fixed + 64.0 * r.each - full).abs() < 1e-9);
        t.evict(3);
        assert!((t.predict_read().sent - want(3)).abs() < 1e-9);
    }

    #[test]
    fn follows_the_machine_as_it_heats_up() {
        let guess = Calibration::example();
        let (p, s) = setup(&guess);
        let mut tuner = Tuner::new(&guess, &p, &s, None);
        // 実際の機械は RAM 側が速く、直列時間も違う。400 ステップ後に、発熱で RAM 側が 3 割遅くなる
        let mut truth = Tuner::new(&guess, &p, &s, None);
        for q in &mut truth.live.points {
            (q.ram_side, q.pcie, q.serial_s) = (q.ram_side * 1.2, q.pcie * 1.1, q.serial_s * 0.7);
        }
        for hot in [false, true] {
            if hot {
                truth.live.points.iter_mut().for_each(|q| q.ram_side *= 0.7);
            }
            let mut last = Vec::new();
            for i in 0..400 {
                // 64 の入力処理のあと、9 前後の生成が続く
                let t = if i % 40 < 3 { 64 } else { 8 + i % 4 };
                tuner.choose(t);
                truth.streamed = tuner.streamed;
                let r = run(&truth, t);
                if i >= 300 && t < 64 {
                    let best = truth.time(truth.best(t as f64), t as f64);
                    last.push(best / (r.step_ns as f64 / 1e9));
                }
                tuner.observe(t, &r).unwrap();
            }
            let mean = last.iter().sum::<f64>() / last.len() as f64;
            assert!(mean > 0.95, "発熱後 {hot}: 最良の {mean:.3}");
        }
        assert!(tuner.changes < 80, "切り替えが多すぎる: {}", tuner.changes);
    }

    /// 転送待ちの混ざった補正値から始めても、転送しすぎる配置から抜け出す。
    #[test]
    fn recovers_from_a_wrong_calibration() {
        let truth = Calibration::example();
        let mut wrong = truth.clone();
        for q in &mut wrong.points {
            (q.serial_s, q.drag) = (0.4, 0.0);
        }
        let (p, s) = setup(&wrong);
        let mut truth = Tuner::new(&truth, &p, &s, None);
        for t in [1, 8] {
            let mut tuner = Tuner::new(&wrong, &p, &s, None);
            tuner.streamed = tuner.best(t as f64);
            let best = truth.time(truth.best(t as f64), t as f64);
            assert!(truth.time(tuner.streamed, t as f64) > 1.2 * best);
            for _ in 0..60 {
                tuner.choose(t);
                truth.streamed = tuner.streamed;
                tuner.observe(t, &run(&truth, t)).unwrap();
            }
            let now = truth.time(tuner.streamed, t as f64);
            assert!(now < 1.05 * best, "T = {t}: {now:.3} / {best:.3}");
        }
    }

    #[test]
    fn small_differences_do_not_cause_switching() {
        let c = Calibration::example();
        let (p, s) = setup(&c);
        let mut tuner = Tuner::new(&c, &p, &s, None);
        tuner.choose(64);
        let before = tuner.changes;
        tuner.choose(8);
        assert!(tuner.changes - before <= 1);
        let fixed = Tuner::new(&c, &p, &s, Some(3));
        assert_eq!((fixed.best(1.0), fixed.best(64.0)), (3, 3));
    }

    #[test]
    fn evicted_layers_move_to_ram() {
        let c = Calibration::example();
        let (p, s) = setup(&c);
        let mut tuner = Tuner::new(&c, &p, &s, None);
        let before = tuner.predict(8)[7];
        tuner.evict(4);
        let gone = |x| tuner.places().iter().filter(|&&p| p == x).count() as u32;
        assert_eq!(gone(Place::Resident), p.count(Place::Resident) - 4);
        assert!(tuner.predict(8)[7] > before);
    }

    /// KV に譲る層と、空きを作るために外す層は重ならず、譲っただけなら空きの不足とは数えない。
    #[test]
    fn yielded_layers_leave_first() {
        let c = Calibration::example();
        let (mut p, s) = setup(&c);
        let own = |p: &Plan| {
            let all = (0..52).filter(|&l| p.layers[l] == Place::Resident);
            all.collect::<Vec<_>>()
        };
        let resident = own(&p);
        p.lent = resident[3..6].to_vec();
        p.open_blocks = vec![64, 180, 290, 400];
        p.backed = true;
        let mut t = Tuner::new(&c, &p, &s, None);
        let needed = |t: &Tuner, n: &[u32]| n.iter().map(|&n| t.needed(n)).collect::<Vec<_>>();
        assert_eq!(needed(&t, &[1, 64, 65, 290, 291, 999]), [0, 0, 1, 2, 3, 3]);
        t.give(2);
        t.evict(2);
        let gone = |t: &Tuner| {
            let now = t.places();
            let all = resident.iter().filter(|&&l| now[l] != Place::Resident);
            all.copied().collect::<Vec<_>>()
        };
        assert_eq!(
            gone(&t),
            [resident[0], resident[3], resident[4], resident[5]]
        );
        assert_eq!((t.yielded(), t.evicted()), (2, 2));
        assert_eq!(t.evicted_bytes(), 2 * FFN);
        assert_eq!(t.spare_layers() as usize, resident.len() - 2);
        t.evict(0);
        assert_eq!((gone(&t).len(), t.evicted_bytes()), (2, 0));
        // 失った時間が手間を超えるまでは戻さない
        let lost = t.time(t.streamed, 8.0) - {
            let less = t.without(t.streamed, 0);
            t.plan.step(&t.sizes, &t.live, &less, 8.0).step_s
        };
        assert!(lost > 0.0);
        let steps = (1..10_000).find(|_| t.should_return(0, 8)).unwrap();
        assert!((f64::from(steps) - RETURN_S / lost).abs() < 1.5, "{steps}");
        t.put_off();
        let more = (1..10_000).find(|_| t.should_return(0, 8)).unwrap();
        assert!(more > 2 * steps - 3, "{more}");
    }
}
