//! 相乗り。複数のリクエストを 1 回のステップにまとめ、重みの読み込みを共有する。
//!
//! 1 ステップの流れ: 取り消しの反映 → 開始できるリクエストの受け入れ → 投機の候補 → 計算 →
//! 検証 → 採用したトークンの KV への記録。
//!
//! 入力の計算だけが残っているときは、ステップの代わりに、より多くのトークンをまとめて読む。

use crate::constraint::{Constraint, Rule};
use crate::kv::{Kv, Track, common};
use crate::pressure::Level;
use crate::small::{Ask, Small};
use crate::spec::{Branches, Confidence, Grower, Guess, Ngram, Node, Repeat, Scored, path};
use crate::store::Store;
use crate::timing::StepTimes;
use crate::tuner::Tuner;
use densil_core::{Error, Result, pick, tr};
use densil_engine::{
    Backend, Commit, Draft, Interrupt, KV_BLOCK, Lattice, Limits, NONE, Output, Pick, Read,
    Sampling, SeqView, Step, Token,
};
use std::collections::{HashSet, VecDeque};
use std::ops::Range;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Instant;

#[derive(Debug, Clone, PartialEq)]
pub struct Params {
    pub max_tokens: u32,
    pub sampling: Sampling,
    /// 出たら生成を終えるトークン。
    pub stops: Vec<u32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Request {
    pub prompt: Vec<u32>,
    pub params: Params,
    /// `prompt` のうち、前と変わっていても、後ろの計算を使い続けてよい範囲(推論の深さなどの、短い指定)。
    /// 詳しくは [`Kv::plan_join`]。
    pub loose: Vec<Range<usize>>,
    /// システムプロンプトとツールの長さ。別の会話でも同じになりやすい。分からなければ 0。
    pub shared: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Id(u64);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stop {
    /// 終わりを示すトークンが出た。
    Token,
    MaxTokens,
    /// コンテキスト長に達した。
    Context,
    Cancelled,
    /// 文法が複雑すぎるなどの理由で、制約を続けられなくなった。
    Constraint,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Summary {
    /// 入力の長さ。
    pub prompt: u32,
    /// そのうち、以前の計算を使い回した長さ。
    pub reused: u32,
    /// 終わりを示すトークンを含む。
    pub generated: u32,
    pub stop: Stop,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Event {
    Token { id: Id, output: Output },
    Done { id: Id, summary: Summary },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Speculation {
    Off,
    /// 過去の文の繰り返しだけを候補にする。VRAM を使わない。
    Ngram,
    /// ドラフターがあれば、n-gram と合わせて使う。
    #[default]
    Auto,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Config {
    /// 同時に進めるリクエストの上限。
    pub max_active: usize,
    /// 待たせておくリクエストの上限。
    pub max_waiting: usize,
    /// 入力を計算する間も、生成中のリクエストを待たせてよい秒数。
    pub itl_limit_s: f64,
    pub speculation: Speculation,
    /// 同じ書き出しの計算を使い回す。
    pub reuse: bool,
    /// 長い入力を、まとめて読む。使わなくても、結果は変わらない。
    pub read: bool,
    /// 投機ありのステップのトークン数を固定する。測定用。
    pub fixed_tokens: Option<usize>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            max_active: 1,
            max_waiting: 256,
            itl_limit_s: 0.6,
            speculation: Speculation::Auto,
            reuse: true,
            read: true,
            fixed_tokens: None,
        }
    }
}

/// これまでの累計。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Counters {
    /// 生成を進めたステップの数を、リクエストごとに数えた合計。
    pub turns: u64,
    /// 計算したトークン。候補と入力を含む。
    pub computed: u64,
    pub proposed: u64,
    pub accepted: u64,
    pub generated: u64,
    /// 出力の制約のために用意したマスクの数と、かかった時間(ナノ秒)。
    pub masks: u64,
    pub mask_ns: u64,
    /// 縮退のために中断し、後で計算し直すリクエストの数。
    pub preempted: u64,
}

struct Job {
    id: Id,
    /// 入力と、生成したトークン。
    tokens: Vec<u32>,
    prompt: usize,
    loose: Vec<Range<usize>>,
    shared: usize,
    reused: Option<usize>,
    generated: u32,
    params: Params,
    confidence: Confidence,
    ngram: Ngram,
    /// 生成したトークンまで進めた制約。
    rule: Rule,
}

struct Active {
    job: Job,
    track: Track,
}

impl Active {
    /// まだ計算していないトークンの数。1 なら次のトークンを生成できる。
    fn left(&self) -> usize {
        self.job.tokens.len() - self.track.len()
    }
}

#[derive(Default)]
struct Live {
    jobs: HashSet<Id>,
    cancelled: HashSet<Id>,
}

struct Shared {
    live: Mutex<Live>,
    engine: Arc<dyn Interrupt>,
}

impl Shared {
    fn live(&self) -> MutexGuard<'_, Live> {
        self.live.lock().unwrap_or_else(PoisonError::into_inner)
    }
    /// 残りがすべて取り消されていれば、計算中のステップもやめる。
    fn interrupt_if_idle(&self, l: &Live) {
        if !l.jobs.is_empty() && l.jobs.iter().all(|j| l.cancelled.contains(j)) {
            self.engine.interrupt();
        }
    }
}

/// 別のスレッドから、リクエストを取り消すための窓口。
#[derive(Clone)]
pub struct Canceller(Arc<Shared>);

impl Canceller {
    /// 次のステップの境界までに KV を解放する。終わったリクエストには何もしない。
    pub fn cancel(&self, id: Id) {
        let mut l = self.0.live();
        if l.jobs.contains(&id) {
            l.cancelled.insert(id);
            self.0.interrupt_if_idle(&l);
        }
    }
}

pub struct Scheduler {
    config: Config,
    limits: Limits,
    pub times: StepTimes,
    /// FFN の担当を、ステップごとに選ぶ。
    pub tuner: Option<Tuner>,
    /// 候補を作る小型モデル。あれば、本体のドラフターの代わりに使う。
    pub small: Option<Small>,
    kv: Kv,
    waiting: VecDeque<Job>,
    active: Vec<Active>,
    shared: Arc<Shared>,
    next: u64,
    level: Level,
    counters: Counters,
    /// ドラフトが割に合わなかった回数と、休む残りの回数。
    poor: u32,
    rest: u32,
    /// 直前のステップで見込んだ、1 秒あたりのトークン数。
    rate: f64,
}

/// ドラフターが出した、系列ごとの候補。
enum Drafts {
    Tables(Vec<Lattice>),
    Trees(Vec<Branches>),
}

impl Drafts {
    fn guess(&self, k: usize, temperature: f64) -> Box<dyn Guess + '_> {
        match self {
            Self::Tables(l) => Box::new(Scored {
                lattice: &l[k],
                temperature,
            }),
            // 補正は、求めるときに済ませてある
            Self::Trees(t) => Box::new(&t[k]),
        }
    }
}

/// 1 つのリクエストが、このステップで計算するもの。
struct Part {
    /// `active` の添字。
    at: usize,
    /// 続けて計算するトークンの数。生成中なら 1。
    chain: usize,
    nodes: Vec<Node>,
    repeat: Option<Repeat>,
}

impl Scheduler {
    pub fn new(b: &dyn Backend, config: Config, times: StepTimes) -> Self {
        let limits = b.limits();
        let most = limits.max_seqs.min(limits.max_picks).min(limits.max_batch) as usize;
        Self {
            config: Config {
                max_active: config.max_active.clamp(1, most),
                ..config
            },
            limits,
            times,
            tuner: None,
            small: None,
            kv: Kv::new(limits),
            waiting: VecDeque::new(),
            active: Vec::new(),
            shared: Arc::new(Shared {
                live: Mutex::default(),
                engine: b.interrupter(),
            }),
            next: 1,
            level: Level::Normal,
            counters: Counters::default(),
            poor: 0,
            rest: 0,
            rate: 0.0,
        }
    }

    pub fn canceller(&self) -> Canceller {
        Canceller(self.shared.clone())
    }
    pub fn counters(&self) -> Counters {
        self.counters
    }
    pub fn is_idle(&self) -> bool {
        self.waiting.is_empty() && self.active.is_empty()
    }
    pub fn active(&self) -> usize {
        self.active.len()
    }
    pub fn waiting(&self) -> usize {
        self.waiting.len()
    }
    /// これ以上受け付けられないか。次のステップで始まる分は、待ちに数えない。
    pub fn is_full(&self) -> bool {
        let c = &self.config;
        self.active.len() + self.waiting.len() >= c.max_active.saturating_add(c.max_waiting)
    }
    pub fn level(&self) -> Level {
        self.level
    }
    /// 使用中の KV のブロックの数(グローバル、ローカル)。残してある過去の系列も含む。
    pub fn kv_used(&self) -> (usize, usize) {
        self.kv.used()
    }
    /// いま VRAM を割り当ててある、グローバル層の KV のブロックの数。
    pub fn kv_open(&self) -> u32 {
        self.kv.open_blocks()
    }
    /// 残した KV をファイルにも書く。[`Kv::attach`] と同じ。
    pub fn attach(
        &mut self,
        b: &mut dyn Backend,
        open: impl FnOnce([u64; 3], Limits) -> Result<Option<Store>>,
    ) -> Result<bool> {
        self.kv.attach(b, open)
    }
    /// 残した KV のうち、まだ書いていないものを 1 つファイルに書く。まだあれば `true`。
    pub fn keep(&mut self, b: &mut dyn Backend) -> Result<bool> {
        self.kv.keep(b)
    }
    /// KV をファイルに残しているか。
    pub fn saving(&self) -> bool {
        self.kv.saving()
    }
    /// ファイルを使うのをやめる。
    pub fn detach(&mut self) {
        self.kv.detach();
    }
    /// ファイルに残してあるバイト数。
    pub fn stored(&self) -> u64 {
        self.kv.stored()
    }
    /// 残してある過去の系列を捨て、次のリクエストを初めから計算させる。
    pub fn forget(&mut self) {
        self.kv.clear();
        if let Some(s) = &mut self.small {
            s.clear();
        }
    }
    pub fn set_config(&mut self, f: impl FnOnce(&mut Config)) {
        f(&mut self.config);
    }
    pub fn set_level(&mut self, level: Level) {
        self.level = level;
    }

    /// リクエストを受け付ける。計算は [`Scheduler::step`] で進む。
    pub fn submit(&mut self, r: Request) -> Result<Id> {
        self.submit_with(r, None)
    }

    /// 出力に制約をかけて受け付ける。
    pub fn submit_with(
        &mut self,
        r: Request,
        constraint: Option<Box<dyn Constraint>>,
    ) -> Result<Id> {
        let context = self.limits.context as usize;
        if r.prompt.is_empty() {
            return Err(Error::invalid(pick("the input is empty", "空の入力")));
        }
        if r.params.max_tokens == 0 {
            return Err(Error::invalid(pick(
                "the number of tokens to generate is 0",
                "生成するトークン数が 0 です",
            )));
        }
        if r.prompt.len() >= context {
            return Err(Error::invalid(tr!(
                "the input of {} tokens does not fit in the context of {context}",
                "入力 {} トークンが、コンテキスト長 {context} に収まりません",
                r.prompt.len(),
            )));
        }
        if let Some(t) = r.prompt.iter().find(|&&t| t >= self.limits.vocab) {
            return Err(Error::invalid(tr!(
                "token {t} is outside the vocabulary",
                "トークン {t} は語彙の範囲外です"
            )));
        }
        if self.is_full() {
            return Err(Error::invalid(tr!(
                "the limit of {} waiting requests has been reached",
                "待っているリクエストが上限 {} に達しています",
                self.config.max_waiting
            )));
        }
        let id = Id(self.next);
        let job = Job {
            id,
            prompt: r.prompt.len(),
            tokens: r.prompt,
            loose: r.loose,
            shared: r.shared,
            reused: None,
            generated: 0,
            params: r.params,
            confidence: Confidence::default(),
            ngram: Ngram::default(),
            rule: Rule::new(constraint),
        };
        let (g, l) = self.reserve(&job);
        let (all_g, all_l) = self.kv.capacity();
        if g > all_g || l > all_l {
            return Err(Error::invalid(tr!(
                "a request that does not fit in {all_g} KV blocks (needs {g})",
                "KV の {all_g} ブロックに収まらないリクエスト({g} ブロック必要)"
            )));
        }
        self.next += 1;
        self.shared.live().jobs.insert(id);
        self.waiting.push_back(job);
        Ok(id)
    }

    /// 最後まで進んだときに使うブロックの数。
    fn reserve(&self, j: &Job) -> (u32, u32) {
        let left = (j.params.max_tokens - j.generated) as usize;
        let most = (j.tokens.len() + left).min(self.limits.context as usize);
        self.kv.need(most)
    }

    /// 1 ステップ進める。することがなければ、空の列を返す。
    pub fn step(&mut self, b: &mut dyn Backend) -> Result<Vec<Event>> {
        let mut events = Vec::new();
        self.reap(b, &mut events)?;
        self.preempt(b)?;
        self.admit(b)?;
        self.make_room(None, b)?;
        for a in &mut self.active {
            let j = &mut a.job;
            let n = self.kv.join(&mut a.track, &j.tokens, &j.loose, b)?;
            j.reused = j.reused.map(|r| (r + n).min(j.prompt));
        }
        if self.active.is_empty() {
            return Ok(events);
        }
        let done = match self.reading() {
            Some(parts) => {
                let r = self.read(b, &parts, &mut events);
                if let Err(e) = &r {
                    self.restart(&parts, matches!(e, Error::Cancelled), b)?;
                }
                r
            }
            None => {
                let parts = self.compose(b)?;
                self.compute(b, &parts, &mut events)
            }
        };
        match done {
            // 何も記録していないか、やり直しの用意が済んでいるので、取り消しを反映するだけでよい
            Err(Error::Cancelled) => self.reap(b, &mut events)?,
            r => r?,
        }
        Ok(events)
    }

    /// 入力の計算だけが残っていて、まとめて読むほうが速ければ、その分け方。
    fn reading(&self) -> Option<Vec<Part>> {
        if !self.config.read
            || self.limits.max_read == 0
            || self.active.iter().any(|a| a.left() == 1)
        {
            return None;
        }
        let all: Vec<_> = (0..self.active.len()).collect();
        let parts = self.fill(&all, self.limits.max_read as usize);
        let n = parts.iter().map(|p| p.chain).sum();
        self.times.prefers_read(n).then_some(parts)
    }

    /// 読んでいる途中で終わったリクエストは続けられないので、待ち行列の先頭へ戻してやり直す。やめただけなら
    /// (`cancelled`)、それまでに読み終えた KV は残っているので、続きから読める。線形 Attention の状態は残らない。
    fn restart(&mut self, parts: &[Part], cancelled: bool, b: &mut dyn Backend) -> Result<()> {
        let keep = cancelled && !self.kv.linear();
        let mut at: Vec<_> = parts.iter().map(|p| p.at).collect();
        at.sort_unstable();
        for i in at.into_iter().rev() {
            let a = self.active.remove(i);
            let job = self.close(a, keep, b)?;
            self.waiting.push_front(job);
        }
        Ok(())
    }

    /// 取り消されたリクエストを終える。計算した分は、次の入力のために残す。
    fn reap(&mut self, b: &mut dyn Backend, events: &mut Vec<Event>) -> Result<()> {
        let cancelled = {
            let mut l = self.shared.live();
            let c = std::mem::take(&mut l.cancelled);
            l.jobs.retain(|j| !c.contains(j));
            c
        };
        if cancelled.is_empty() {
            return Ok(());
        }
        let mut end = |j: &Job| {
            let summary = j.summary(Stop::Cancelled);
            events.push(Event::Done { id: j.id, summary });
        };
        self.waiting.retain(|j| {
            let gone = cancelled.contains(&j.id);
            if gone {
                end(j);
            }
            !gone
        });
        for i in (0..self.active.len()).rev() {
            if cancelled.contains(&self.active[i].job.id) {
                let a = self.active.remove(i);
                end(&a.job);
                self.close(a, true, b)?;
            }
        }
        Ok(())
    }

    fn max_active(&self) -> usize {
        match self.level {
            l if l >= Level::FewerActive => self.config.max_active.div_ceil(2),
            _ => self.config.max_active,
        }
    }

    /// 同時数の上限が下がったら、新しく始めたものから順に待ち行列の先頭へ戻す。
    fn preempt(&mut self, b: &mut dyn Backend) -> Result<()> {
        while self.active.len() > self.max_active() {
            let a = self.active.pop().expect("there is at least one");
            self.counters.preempted += 1;
            let job = self.close(a, true, b)?;
            self.waiting.push_front(job);
        }
        Ok(())
    }

    /// 進行中のものを終え、KV を返す。`keep` なら、次の入力のために残す。
    fn close(&mut self, a: Active, keep: bool, b: &mut dyn Backend) -> Result<Job> {
        if let Some(s) = &mut self.small {
            s.close(a.job.id, keep)?;
        }
        self.kv.close(a.track, keep, b)?;
        Ok(a.job)
    }

    /// RAM に移してよい KV のブロックの数と、そのうちもうメモリを確保してある数。
    pub fn saved_room(&self) -> ([u32; 2], [u32; 2]) {
        self.kv.saved_room()
    }

    /// RAM に移してよい KV のブロックの数を変える。`whole` は、VRAM の KV を減らしても、残せる会話の量が
    /// 変わらないか。
    pub fn save_up_to(&mut self, n: [u32; 2], whole: bool) {
        self.kv.save_up_to(n);
        if let Some(t) = &mut self.tuner {
            t.set_keeps_all(whole);
        }
    }

    /// 決まっている担当を、計算エンジンと時間の見込みに反映する。
    pub fn apply_places(&mut self, b: &mut dyn Backend) -> Result<()> {
        let Some(t) = &self.tuner else { return Ok(()) };
        let ids: Vec<u32> = t.places().iter().map(|&p| p as u32).collect();
        let (times, read) = (t.predict(self.limits.max_batch), t.predict_read());
        b.set_places(&ids)?;
        self.times.replace(times);
        self.times.expect_read(read);
        Ok(())
    }

    /// 進行中のものと、これから始める長さ `next` の入力が、次のステップまでに使う KV のブロックの数。
    fn wanted(&self, next: Option<usize>) -> u32 {
        // 1 ステップで増える分と、つなぐときに一時的に要る 1 つを足す
        let more = self.limits.max_batch as usize;
        let blocks = |n: usize| (n + more).div_ceil(KV_BLOCK as usize) as u32 + 1;
        let all = self.active.iter().map(|a| a.job.tokens.len());
        let sum: u32 = all.chain(next).map(blocks).sum();
        let stuck = match &self.tuner {
            Some(t) if !t.keeps_all() => self.kv.stuck(),
            _ => 0,
        };
        (sum + stuck).min(self.limits.global_blocks)
    }

    /// KV が足りなくなる前に、FFN の層を RAM へ移して、VRAM を譲らせる。
    fn make_room(&mut self, next: Option<usize>, b: &mut dyn Backend) -> Result<()> {
        if self.kv.open_blocks() == self.limits.global_blocks {
            return Ok(());
        }
        let want = self.wanted(next);
        let Some(t) = &mut self.tuner else {
            return Ok(());
        };
        if want <= self.kv.open_blocks() || t.open_blocks().is_empty() {
            return Ok(());
        }
        let (from, to) = (t.yielded(), t.needed(want));
        let steps = t.open_blocks()[from.min(to) as usize..=to as usize].to_vec();
        if to > from {
            t.give(to);
            self.apply_places(b)?;
        }
        // 1 段ずつ増やすと、後で同じ区切りで返せる
        for n in steps {
            if n <= self.kv.open_blocks() {
                continue;
            }
            // ほかのアプリが先に使ったのかもしれない。いまある分で足りる間は続ける
            if b.set_kv_blocks(n).is_err() {
                break;
            }
            self.kv.unfold(n);
        }
        Ok(())
    }

    /// 会話が短くなって KV が余っていれば、VRAM を FFN に戻す。T トークンのステップを計算する直前に呼ぶ。
    fn give_back(&mut self, tokens: usize, b: &mut dyn Backend) -> Result<()> {
        // すぐにまた譲ることにならないだけの余裕
        const SPARE: u32 = 8;
        if self.tuner.as_ref().is_none_or(|t| t.yielded() == 0) {
            return Ok(());
        }
        let want = (self.wanted(None) + SPARE).min(self.limits.global_blocks);
        let Some(t) = &mut self.tuner else {
            return Ok(());
        };
        let (from, to) = (t.yielded(), t.needed(want));
        if to >= from {
            t.no_waste();
            return Ok(());
        }
        if !t.should_return(to, tokens) {
            return Ok(());
        }
        let (n, whole) = (t.open_blocks()[to as usize], t.keeps_all());
        let active = self.active.iter_mut().map(|a| &mut a.track);
        if !self.kv.fold(n, active, whole, b)? {
            t.put_off();
            return Ok(());
        }
        b.set_kv_blocks(n)?;
        t.give(to);
        if self.apply_places(b).is_err() {
            // 空いた VRAM を、ほかのアプリが使った。外したまま続ける
            if let Some(t) = &mut self.tuner {
                t.give(from);
                t.put_off();
            }
            self.apply_places(b)?;
        }
        Ok(())
    }

    /// 受け付けた順に始める。先頭が始められなければ、後ろを先に通さずに待つ。
    fn admit(&mut self, b: &mut dyn Backend) -> Result<()> {
        while self.active.len() < self.max_active() {
            // 逼迫していても、進行中のものがなければ 1 つは進める
            if self.level >= Level::HoldNew && !self.active.is_empty() {
                break;
            }
            let Some(j) = self.waiting.front() else { break };
            let (need, next) = (self.reserve(j), j.tokens.len());
            let capacity = self.kv.capacity();
            let used = self.active.iter().map(|a| self.reserve(&a.job));
            let sum = used.fold(need, |a, b| (a.0 + b.0, a.1 + b.1));
            if sum.0 > capacity.0 || sum.1 > capacity.1 || self.worth_waiting() {
                break;
            }
            self.make_room(Some(next), b)?;
            let mut job = self.waiting.pop_front().expect("just checked");
            let tracks = self.active.iter().map(|a| &a.track);
            // 使い回さない設定では、一致する部分のない入力として扱う
            let known = if self.config.reuse {
                &job.tokens[..]
            } else {
                &[]
            };
            let mut track = match self.kv.open(known, tracks, b) {
                Ok(t) => t,
                Err(e) => {
                    self.waiting.push_front(job);
                    return Err(e);
                }
            };
            if self.config.reuse {
                self.kv.anchor(&mut track, &job.tokens, job.shared);
                self.kv.plan_join(&mut track, &job.tokens, &job.loose);
            }
            job.reused.get_or_insert(track.len().min(job.prompt));
            self.active.push(Active { job, track });
        }
        Ok(())
    }

    /// 次に始めるリクエストと同じ書き出しを、進行中のリクエストが計算している途中なら、それを待って使い回す。
    fn worth_waiting(&mut self) -> bool {
        const WORTH: usize = 32;
        let Some(j) = self.waiting.front() else {
            return false;
        };
        if !self.config.reuse || !self.kv.resumable() {
            return false;
        }
        let now = self
            .kv
            .lookup(&j.tokens, self.active.iter().map(|a| &a.track));
        let mut wait = false;
        for a in &mut self.active {
            let n = common(&a.job.tokens, &j.tokens[..j.tokens.len() - 1]);
            if a.track.len() < n && n >= now + WORTH {
                self.kv.mark(&mut a.track, n);
                wait = true;
            }
        }
        wait
    }

    /// このステップで計算するものを決める。
    fn compose(&mut self, b: &mut dyn Backend) -> Result<Vec<Part>> {
        let (ready, filling): (Vec<_>, Vec<_>) =
            (0..self.active.len()).partition(|&i| self.active[i].left() == 1);
        let most = self.limits.max_batch as usize;
        self.follow()?;
        if ready.is_empty() {
            return Ok(self.fill(&filling, most));
        }
        let (draft, draft_s) = self.draft(b, &ready)?.unzip();
        let draft_s = draft_s.unwrap_or(0.0);
        // 生成中のリクエストは必ず 1 つ以上進め、入力の計算も止めない
        let least = ready.len() + filling.len().min(1);
        let cap = self.times.largest(self.config.itl_limit_s - draft_s);
        let cap = cap.clamp(least.min(most), most);
        let mut room = if filling.is_empty() { cap } else { cap / 2 };
        if self.level >= Level::NarrowSpeculation {
            room = room.min(2 * ready.len());
        }
        let picks = self.limits.max_picks as usize - filling.len();
        let mut parts = self.speculate(&ready, draft.as_ref(), draft_s, room.min(picks));
        let used: usize = parts.iter().map(|p| 1 + p.nodes.len()).sum();
        parts.extend(self.fill(&filling, cap - used.min(cap)));
        Ok(parts)
    }

    /// 入力の計算に使う `room` トークンを分ける。短い残りは終わらせ、余りを長いものに回す。
    fn fill(&self, filling: &[usize], mut room: usize) -> Vec<Part> {
        let mut order = filling.to_vec();
        order.sort_by_key(|&i| self.active[i].left());
        let n = order.len();
        let mut parts = Vec::new();
        for (k, at) in order.into_iter().enumerate() {
            let a = &self.active[at];
            let chain = a.left().min(room.div_ceil(n - k)).min(room);
            let chain = self.kv.span(&a.track, chain);
            room -= chain;
            if chain > 0 {
                parts.push(Part {
                    at,
                    chain,
                    nodes: Vec::new(),
                    repeat: None,
                });
            }
        }
        parts
    }

    /// 小型モデルを、本体に追いつかせる。
    fn follow(&mut self) -> Result<()> {
        if self.drafting()
            && let Some(s) = &mut self.small
        {
            let jobs = self.active.iter().map(|a| (a.job.id, &a.job.tokens[..]));
            s.follow(&jobs.collect::<Vec<_>>())?;
        }
        Ok(())
    }

    /// ドラフターを使う状況か。
    fn drafting(&self) -> bool {
        self.config.speculation == Speculation::Auto && self.level < Level::NarrowSpeculation
    }

    /// 候補の深さの上限。最後のトークンと、コンテキスト長を超えない。
    fn depth(&self, i: usize) -> usize {
        let j = &self.active[i].job;
        let left = (j.params.max_tokens - j.generated) as usize - 1;
        left.min(self.limits.context as usize - j.tokens.len())
    }

    /// ドラフターの候補と、それにかかる時間。
    fn draft(&mut self, b: &mut dyn Backend, ready: &[usize]) -> Result<Option<(Drafts, f64)>> {
        if !self.drafting() || (self.small.is_none() && self.limits.draft.is_none()) {
            return Ok(None);
        }
        // 確定したトークンがまだない列では、本体の特徴がなく、候補を出せないものがある
        if self.small.is_none() && ready.iter().any(|&i| self.active[i].track.is_empty()) {
            return Ok(None);
        }
        if self.rest > 0 {
            self.rest -= 1;
            return Ok(None);
        }
        // 1 つ先を求めて増える見込みのトークン数が、その時間に普段進む数を下回ったら、先をやめる
        let least = self.rate * self.times.deeper(ready.len());
        let depths: Vec<_> = ready.iter().map(|&i| self.depth(i)).collect();
        if let Some(small) = &mut self.small {
            let ask = |(&i, depth): (&usize, usize)| {
                let j = &self.active[i].job;
                Ask {
                    id: j.id,
                    tokens: &j.tokens,
                    depth,
                    temperature: j.confidence.temperature(),
                }
            };
            let asks: Vec<_> = ready.iter().zip(depths).map(ask).collect();
            let d = small.draft(&asks, least)?;
            if d.rounds == 0 {
                return Ok(None);
            }
            self.times.observe_round(d.rounds, d.seconds);
            return Ok(Some((Drafts::Trees(d.trees), d.seconds)));
        }
        let d: Vec<_> = ready
            .iter()
            .map(|&i| &self.active[i])
            .map(|a| Draft {
                seq: a.track.view(),
                token: a.job.tokens[a.track.len()],
                least: least as f32,
            })
            .collect();
        let before = b.stats()?.draft_ns;
        let l = b.draft(&d)?;
        let seconds = (b.stats()?.draft_ns - before) as f64 / 1e9;
        if !l[0].chain {
            self.times.observe_draft(d.len(), seconds);
            let each = self.times.draft(d.len());
            return Ok(Some((Drafts::Tables(l), each)));
        }
        self.times
            .observe_round(l[0].ids.len() / l[0].top_k, seconds);
        // 求めた数で変わるので、平均ではなく、今回の時間を使う
        Ok(Some((Drafts::Tables(l), seconds)))
    }

    /// 「見込みのトークン数 ÷ 見込みの時間」が最も大きくなるまで、当たりやすい順に候補を加える。
    fn speculate(
        &mut self,
        ready: &[usize],
        draft: Option<&Drafts>,
        draft_s: f64,
        room: usize,
    ) -> Vec<Part> {
        let off = self.config.speculation == Speculation::Off;
        let depths: Vec<usize> = ready
            .iter()
            .map(|&i| if off { 0 } else { self.depth(i) })
            .collect();
        let repeats: Vec<Option<Repeat>> = ready
            .iter()
            .zip(&depths)
            .map(|(&i, &d)| {
                let j = &mut self.active[i].job;
                j.ngram.find(&j.tokens, d.min(16))
            })
            .collect();
        let scored: Vec<Option<Box<dyn Guess>>> = (0..ready.len())
            .map(|k| {
                let c = self.active[ready[k]].job.confidence;
                Some(draft?.guess(k, c.temperature()))
            })
            .collect();
        let mut trees: Vec<_> = (0..ready.len())
            .map(|k| {
                let rule = std::mem::take(&mut self.active[ready[k]].job.rule);
                let sources = [
                    scored[k].as_deref(),
                    repeats[k].as_ref().map(|r| r as &dyn Guess),
                ];
                Grower::new(sources, depths[k], rule)
            })
            .collect();
        let base = ready.len();
        let plain = base as f64 / self.times.step(base);
        let (mut order, mut gain) = (Vec::new(), base as f64);
        let mut best = (gain / (self.times.step(base) + draft_s), 0);
        let want = self.config.fixed_tokens.map(|n| n.min(room));
        while base + order.len() < want.unwrap_or(room) {
            let next = (0..base).filter_map(|k| Some((k, trees[k].peek()?)));
            let Some((k, p)) = next.max_by(|a, b| a.1.total_cmp(&b.1).then(b.0.cmp(&a.0))) else {
                break;
            };
            trees[k].pop();
            order.push(k);
            gain += p;
            let v = gain / (self.times.step(base + order.len()) + draft_s);
            if v > best.0 || want.is_some() {
                best = (v, order.len());
            }
        }
        order.truncate(best.1);
        self.rate = best.0;
        // ドラフトの時間を取り返せないことが続いたら、しばらく休む
        if draft.is_some() && want.is_none() {
            self.poor = if best.0 < plain { self.poor + 1 } else { 0 };
            if self.poor >= 8 {
                (self.poor, self.rest) = (0, 32);
            }
        }
        let trees: Vec<Vec<Node>> = trees
            .into_iter()
            .zip(ready)
            .map(|(t, &at)| {
                let (nodes, rule) = t.finish();
                self.active[at].job.rule = rule;
                nodes
            })
            .collect();
        trees
            .into_iter()
            .zip(repeats)
            .enumerate()
            .map(|(k, (mut nodes, repeat))| {
                nodes.truncate(order.iter().filter(|&&o| o == k).count());
                Part {
                    at: ready[k],
                    chain: 1,
                    nodes,
                    repeat,
                }
            })
            .collect()
    }

    fn compute(
        &mut self,
        b: &mut dyn Backend,
        parts: &[Part],
        events: &mut Vec<Event>,
    ) -> Result<()> {
        let (mut tokens, mut picks) = (Vec::new(), Vec::new());
        // マスクごとの、部分の番号と、木の節
        let mut masks: Vec<(usize, Option<usize>)> = Vec::new();
        // 部分ごとの、最初のトークンと最初の出力の番号
        let mut starts = Vec::new();
        for (part, p) in parts.iter().enumerate() {
            let (seq, a) = (part as u32, &self.active[p.at]);
            starts.push((tokens.len(), picks.len()));
            let from = a.track.len();
            for (i, &id) in a.job.tokens[from..from + p.chain].iter().enumerate() {
                let parent = if i == 0 {
                    NONE
                } else {
                    tokens.len() as u32 - 1
                };
                tokens.push(Token { id, seq, parent });
            }
            let root = tokens.len() as u32 - 1;
            for n in &p.nodes {
                tokens.push(Token {
                    id: n.token,
                    seq,
                    parent: n.parent.map_or(root, |k| root + 1 + k as u32),
                });
            }
            if p.chain == a.left() {
                for token in root..tokens.len() as u32 {
                    let mut mask = NONE;
                    if a.job.rule.is_some() {
                        mask = masks.len() as u32;
                        masks.push((part, (token - root).checked_sub(1).map(|n| n as usize)));
                    }
                    picks.push(Pick {
                        token,
                        mask,
                        sampling: a.job.params.sampling,
                    });
                }
            }
        }
        self.give_back(tokens.len(), b)?;
        let seqs: Vec<SeqView> = parts
            .iter()
            .map(|p| self.active[p.at].track.view())
            .collect();
        if let Some(t) = &mut self.tuner
            && let Some(places) = t.choose(tokens.len())
        {
            let ids: Vec<u32> = places.iter().map(|&p| p as u32).collect();
            b.set_places(&ids)?;
        }
        let before = b.stats()?;
        let ticket = b.submit(&Step {
            seqs: &seqs,
            tokens: &tokens,
            picks: &picks,
            masks: masks.len() as u32,
            logits: false,
        })?;
        // 投入の直前に取り消された場合も、計算を続けない
        self.shared.interrupt_if_idle(&self.shared.live());
        if !masks.is_empty() {
            // 抽選までに本体の計算があるので、その間に用意する
            let bits = self.masks(parts, &masks);
            b.set_mask(ticket, &bits)?;
        }
        let out = b.wait(ticket)?.outputs;
        let took = b.stats()?.since(&before);
        let usual = !self.tuner.as_ref().is_some_and(Tuner::moved);
        self.times
            .observe_step(tokens.len(), took.step_ns as f64 / 1e9, usual);
        if let Some(t) = &mut self.tuner {
            t.observe(tokens.len(), &took)?;
        }
        self.counters.computed += tokens.len() as u64;

        // 検証。先に抽選した結果と同じ候補があれば、その先へ進む
        let mut taken: Vec<Vec<u32>> = Vec::new();
        let mut ended = Vec::new();
        for (p, &(first, pick)) in parts.iter().zip(&starts) {
            let a = &mut self.active[p.at];
            let mut path: Vec<u32> = (first..first + p.chain).map(|t| t as u32).collect();
            if p.chain == a.left() {
                let root = first + p.chain - 1;
                let stop = a
                    .job
                    .walk(p, root as u32, &out[pick..], &mut path, |id, output| {
                        events.push(Event::Token { id, output });
                    });
                self.counters.turns += 1;
                self.counters.proposed += p.nodes.len() as u64;
                self.counters.accepted += (path.len() - p.chain) as u64;
                self.counters.generated += (path.len() - p.chain + 1) as u64;
                if let Some(s) = stop.or_else(|| a.job.full(self.limits.context)) {
                    ended.push((p.at, s));
                }
            }
            taken.push(path);
        }
        let mut saves = Vec::new();
        for (p, path) in parts.iter().zip(&taken) {
            let t = &mut self.active[p.at].track;
            self.kv.grow(t, t.len() + path.len(), b)?;
            saves.push(self.kv.save(t, path.len(), b));
        }
        let commits: Vec<_> = parts
            .iter()
            .zip(&taken)
            .zip(saves)
            .map(|((p, tokens), save)| Commit {
                seq: self.active[p.at].track.view(),
                tokens,
                save,
            })
            .collect();
        b.commit(ticket, &commits)?;
        for (p, path) in parts.iter().zip(&taken) {
            let written = path.iter().map(|&t| tokens[t as usize].id);
            self.kv.advance(&mut self.active[p.at].track, written);
        }
        self.end(ended, b, events)
    }

    /// 入力の続きを、まとめて読む。エラーが返ったら、読んでいたリクエストは続けられない。
    fn read(&mut self, b: &mut dyn Backend, parts: &[Part], events: &mut Vec<Event>) -> Result<()> {
        self.follow()?;
        // 入力を読み終える部分だけが、次のトークンを選ぶ
        let whole = |s: &Self, p: &Part| p.chain == s.active[p.at].left();
        let (mut picks, mut masks, mut saves) = (Vec::new(), Vec::new(), Vec::new());
        for (part, p) in parts.iter().enumerate() {
            let last = whole(self, p);
            let a = &mut self.active[p.at];
            if last {
                let mut mask = NONE;
                if a.job.rule.is_some() {
                    mask = masks.len() as u32;
                    masks.push((part, None));
                }
                picks.push(Pick {
                    token: part as u32,
                    mask,
                    sampling: a.job.params.sampling,
                });
            }
            let t = &mut a.track;
            self.kv.grow(t, t.len() + p.chain, b)?;
            saves.push(self.kv.save(t, p.chain, b));
        }
        let commits: Vec<_> = parts
            .iter()
            .zip(saves)
            .map(|(p, save)| {
                let a = &self.active[p.at];
                Commit {
                    seq: a.track.view(),
                    tokens: &a.job.tokens[a.track.len()..][..p.chain],
                    save,
                }
            })
            .collect();
        let n: usize = parts.iter().map(|p| p.chain).sum();
        let before = b.stats()?;
        let ticket = b.submit_read(&Read {
            seqs: &commits,
            picks: &picks,
            masks: masks.len() as u32,
        })?;
        self.shared.interrupt_if_idle(&self.shared.live());
        if !masks.is_empty() {
            let bits = self.masks(parts, &masks);
            b.set_mask(ticket, &bits)?;
        }
        let out = b.wait(ticket)?.outputs;
        let took = b.stats()?.since(&before);
        self.times.observe_read(n, took.step_ns as f64 / 1e9);
        self.counters.computed += n as u64;

        let (mut out, mut ended) = (out.iter(), Vec::new());
        for p in parts {
            let last = whole(self, p);
            let a = &mut self.active[p.at];
            let from = a.track.len();
            let new = a.job.tokens[from..from + p.chain].iter().copied();
            self.kv.advance(&mut a.track, new);
            if !last {
                continue;
            }
            let o = out.next().expect("one for each pick");
            let stop = a.job.walk(
                p,
                0,
                std::slice::from_ref(o),
                &mut Vec::new(),
                |id, output| {
                    events.push(Event::Token { id, output });
                },
            );
            self.counters.turns += 1;
            self.counters.generated += 1;
            if let Some(s) = stop.or_else(|| a.job.full(self.limits.context)) {
                ended.push((p.at, s));
            }
        }
        self.end(ended, b, events)
    }

    /// 終わったリクエストを片付ける。
    fn end(
        &mut self,
        mut ended: Vec<(usize, Stop)>,
        b: &mut dyn Backend,
        events: &mut Vec<Event>,
    ) -> Result<()> {
        ended.sort_by_key(|e| std::cmp::Reverse(e.0));
        for (at, stop) in ended {
            let a = self.active.remove(at);
            let (id, summary) = (a.job.id, a.job.summary(stop));
            events.push(Event::Done { id, summary });
            self.close(a, self.config.reuse, b)?;
            let mut l = self.shared.live();
            l.jobs.remove(&id);
            l.cancelled.remove(&id);
        }
        Ok(())
    }

    /// 選ぶ位置ごとに、出してよいトークンを求める。
    fn masks(&mut self, parts: &[Part], masks: &[(usize, Option<usize>)]) -> Vec<u32> {
        let start = Instant::now();
        let words = self.limits.vocab.div_ceil(32) as usize;
        let mut bits = vec![0; words * masks.len()];
        for (&(part, node), out) in masks.iter().zip(bits.chunks_mut(words)) {
            let p = &parts[part];
            let rule = &mut self.active[p.at].job.rule;
            rule.mask(&path(&p.nodes, node), out);
        }
        self.counters.masks += masks.len() as u64;
        self.counters.mask_ns += start.elapsed().as_nanos() as u64;
        bits
    }

    /// 1 つのリクエストを最後まで進める。ほかのリクエストの結果は捨てる。
    pub fn run(
        &mut self,
        b: &mut dyn Backend,
        r: Request,
        on_token: &mut dyn FnMut(Output) -> std::ops::ControlFlow<()>,
    ) -> Result<Summary> {
        let me = self.submit(r)?;
        let mut open = true;
        loop {
            for e in self.step(b)? {
                match e {
                    Event::Token { id, output } if id == me && open => {
                        if on_token(output).is_break() {
                            open = false;
                            self.canceller().cancel(me);
                        }
                    }
                    Event::Done { id, summary } if id == me => return Ok(summary),
                    _ => {}
                }
            }
        }
    }
}

impl Job {
    fn summary(&self, stop: Stop) -> Summary {
        Summary {
            prompt: self.prompt as u32,
            reused: self.reused.unwrap_or(0) as u32,
            generated: self.generated,
            stop,
        }
    }

    /// 次のトークンを置く場所が残っていないか。
    fn full(&self, context: u32) -> Option<Stop> {
        (self.tokens.len() > context as usize).then_some(Stop::Context)
    }

    /// 木をたどり、確定したトークンを加える。`out` は根から順の出力。採用した節は `path` に入れる。
    fn walk(
        &mut self,
        p: &Part,
        root: u32,
        out: &[Output],
        path: &mut Vec<u32>,
        mut emit: impl FnMut(Id, Output),
    ) -> Option<Stop> {
        let (mut at, mut hits) = (None, 0);
        let stop = loop {
            let o = out[at.map_or(0, |n: usize| n + 1)];
            if self.rule.failed() || !self.rule.advance(o.token) {
                break Some(Stop::Constraint);
            }
            self.tokens.push(o.token);
            self.generated += 1;
            emit(self.id, o);
            let children = || {
                let all = p.nodes.iter().enumerate();
                all.filter(|(_, n)| n.parent == at)
            };
            let next = children().find(|(_, n)| n.token == o.token).map(|x| x.0);
            let expected: f64 = children().map(|(_, n)| n.given).sum();
            if expected > 0.0 {
                self.confidence.learn(expected, next.is_some());
            }
            if self.params.stops.contains(&o.token) {
                break Some(Stop::Token);
            }
            if self.generated >= self.params.max_tokens {
                break Some(Stop::MaxTokens);
            }
            let Some(n) = next else { break None };
            path.push(root + 1 + n as u32);
            hits += 1;
            at = next;
        };
        if let Some(r) = &p.repeat {
            self.learn_repeat(p, r, hits);
        }
        stop
    }

    /// n-gram の候補のうち、木に入って確かめられた分の結果を覚える。
    fn learn_repeat(&mut self, p: &Part, r: &Repeat, hits: usize) {
        let mut at = None;
        let mut tried = 0;
        for &t in &r.tokens {
            let same = |n: &&Node| n.parent == at && n.token == t;
            let Some(n) = p.nodes.iter().position(|n| same(&n)) else {
                break;
            };
            at = Some(n);
            tried += 1;
        }
        let new = &self.tokens[self.tokens.len() - hits - 1..];
        self.ngram.learn(r, tried, common(&r.tokens, new));
    }
}

#[cfg(test)]
mod tests;
