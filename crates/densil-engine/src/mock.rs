//! GPU も共有ライブラリも使わない模擬実装。時間は実際には待たず、仮想の時計を進める。
//!
//! ブロックには、KV の代わりに (位置, トークン) を書く。ステップのたびに表をたどって列を読み戻すので、
//! ブロックの使い回しや解放を誤ると、出力が変わるか、エラーになる。線形 Attention の状態の代わりには、
//! そこまでのトークン列そのものを持ち、KV の列と一致するかを確かめる。

use crate::{
    Backend, Commit, Draft, DraftLimits, Interrupt, KV_BLOCK, Lattice, Limits, NONE, Output, Part,
    Read, SeqView, Stats, Step, StepResult, Ticket, check, check_commit, check_read, check_states,
};
use densil_core::{Error, Result, pick, tr};
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

/// ここまでのトークン列から、次のトークンを決める関数。
pub type Model = Box<dyn Fn(&[u32]) -> u32 + Send>;
/// トークン数から、1 ステップの所要時間を決める関数。
pub type Clock = Box<dyn Fn(u32) -> Duration + Send>;

type Block = Vec<Option<(u32, u32)>>;

pub struct MockBackend {
    limits: Limits,
    model: Model,
    clock: Clock,
    global: Vec<Block>,
    local: Vec<Block>,
    /// 状態の番号ごとの、それまでに進めたトークン列。`None` は、まだ使っていない領域。
    states: Vec<Option<Vec<u32>>>,
    /// RAM に置いたものの、バイト列での中身。
    saved: HashMap<(Part, u32), Vec<u8>>,
    pending: Option<Pending>,
    /// 直前に終わったステップの (番号, 位置とトークンと親)。
    done: Option<(Ticket, Vec<[u32; 3]>)>,
    next: u64,
    now: Duration,
    stats: Stats,
    /// ドラフターの正解が先頭の候補になる割合(百分率)。残りは 2 番目以降か、候補にない。
    pub accuracy: u32,
    interrupted: Arc<Flag>,
    /// これまでに計算したトークン数の列。
    pub batches: Vec<u32>,
    /// そのうち、まとめて読んだもの。
    pub reads: Vec<u32>,
    pub places: Vec<u32>,
    /// いま使える、グローバル層のブロックの数。
    pub open: u32,
    /// 差し替えると、VRAM が足りないときを試せる。これより多くは増やせない。
    pub most: u32,
}

#[derive(Default)]
struct Flag(AtomicBool);

impl Interrupt for Flag {
    fn interrupt(&self) {
        self.0.store(true, Ordering::Release);
    }
}

struct Pending {
    ticket: Ticket,
    tokens: Vec<[u32; 3]>,
    /// 望みのトークンと、使うマスク。
    choices: Vec<(u32, u32)>,
    logits: bool,
    masks: u32,
    bits: Option<Vec<u32>>,
    /// まとめて読む計算が終わったときに書くもの。
    read: Option<Vec<Written>>,
}

/// まとめて読んだ、1 つの系列。
struct Written {
    /// 位置、トークン、グローバル層とローカル層のブロック。
    kv: Vec<(u32, u32, [u32; 2])>,
    /// 状態の番号と、そこまでのトークン列。
    states: Vec<(u32, Vec<u32>)>,
}

/// 偏りのない 64 ビットの混ぜ合わせ。
pub fn mix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// バイト列から戻した、1 つの位置の中身。
fn cell(b: &[u8]) -> Option<(u32, u32)> {
    let word = |i: usize| u32::from_le_bytes(b[i..i + 4].try_into().expect("4 bytes"));
    (word(0) != NONE).then(|| (word(0), word(4)))
}

impl MockBackend {
    pub fn new(limits: Limits, model: Model, clock: Clock) -> Self {
        let blocks = |n: u32| vec![vec![None; KV_BLOCK as usize]; n as usize];
        Self {
            limits,
            model,
            clock,
            global: blocks(limits.global_blocks + limits.saved_blocks[0]),
            local: blocks(limits.local_blocks + limits.saved_blocks[1]),
            states: match limits.states {
                0 => Vec::new(),
                n => vec![None; (n + limits.saved_states) as usize],
            },
            saved: HashMap::new(),
            pending: None,
            done: None,
            next: 1,
            now: Duration::ZERO,
            stats: Stats::default(),
            accuracy: 70,
            interrupted: Arc::default(),
            batches: Vec::new(),
            reads: Vec::new(),
            places: Vec::new(),
            open: limits.open_blocks,
            most: limits.global_blocks,
        }
    }

    /// 仮想の現在時刻。
    pub fn now(&self) -> Duration {
        self.now
    }

    fn pending(&mut self, t: Ticket) -> Result<&mut Pending> {
        self.pending
            .as_mut()
            .filter(|p| p.ticket == t)
            .ok_or_else(|| {
                Error::invalid(pick(
                    "number of a step that was not submitted",
                    "投入していないステップの番号",
                ))
            })
    }

    /// 表をたどって、確定した列を読み戻す。
    fn read(&self, s: &SeqView) -> Result<Vec<u32>> {
        let first = self.limits.first_local(s.length);
        let tokens: Vec<u32> = (0..s.length)
            .map(|p| {
                let (b, at) = ((p / KV_BLOCK) as usize, (p % KV_BLOCK) as usize);
                let g = self.global[s.global[b] as usize][at];
                let same = b < first
                    || self.limits.window == 0
                    || self.local[s.local[b] as usize][at] == g;
                match g {
                    Some((q, t)) if q == p && same => Ok(t),
                    _ => Err(Error::Engine(tr!(
                        "the KV cache at position {p} is damaged",
                        "位置 {p} の KV が壊れています"
                    ))),
                }
            })
            .collect::<Result<_>>()?;
        if !self.states.is_empty() && self.states[s.state as usize].as_ref() != Some(&tokens) {
            return Err(Error::Engine(tr!(
                "state {} does not match the sequence of length {}",
                "状態 {} が、長さ {} の列と一致しません",
                s.state,
                s.length
            )));
        }
        Ok(tokens)
    }

    fn check_idle(&self) -> Result<()> {
        match self.pending {
            Some(_) => Err(Error::invalid(pick(
                "the previous step has not finished",
                "前のステップが終わっていません",
            ))),
            None => Ok(()),
        }
    }

    /// `n` トークンの計算を始める。
    fn start(&mut self, n: u32) -> Ticket {
        let d = (self.clock)(n);
        self.now += d;
        self.stats.steps += 1;
        self.stats.tokens += u64::from(n);
        self.stats.step_ns += d.as_nanos() as u64;
        self.batches.push(n);
        self.interrupted.0.store(false, Ordering::Release);
        self.next += 1;
        self.done = None;
        Ticket(self.next - 1)
    }

    /// KV の 1 つの位置に書く。
    fn put(&mut self, p: u32, [g, l]: [u32; 2], value: Option<(u32, u32)>) {
        let at = (p % KV_BLOCK) as usize;
        assert!(g < self.open, "block {g} has no memory");
        self.global[g as usize][at] = value;
        self.local[l as usize][at] = value;
    }

    /// 温度が 0 でなければ、シードと位置で決まるずれを加える。
    fn choose(&self, history: &[u32], s: &crate::Sampling) -> u32 {
        let t = (self.model)(history);
        let noise = match s.temperature {
            0.0 => 0,
            _ => mix(s.seed ^ mix(history.len() as u64)) as u32 % 3,
        };
        (t % self.limits.vocab + noise) % self.limits.vocab
    }
}

impl Backend for MockBackend {
    fn limits(&self) -> Limits {
        self.limits
    }

    fn submit(&mut self, step: &Step) -> Result<Ticket> {
        self.check_idle()?;
        check(step, self.limits)?;
        let base = step
            .seqs
            .iter()
            .map(|s| self.read(s))
            .collect::<Result<Vec<_>>>()?;
        let mut history: Vec<Vec<u32>> = Vec::new();
        for t in step.tokens {
            let mut h = match t.parent {
                NONE => base[t.seq as usize].clone(),
                p => history[p as usize].clone(),
            };
            h.push(t.id);
            history.push(h);
        }
        let choices = step
            .picks
            .iter()
            .map(|p| (self.choose(&history[p.token as usize], &p.sampling), p.mask))
            .collect();
        let ticket = self.start(step.tokens.len() as u32);
        self.pending = Some(Pending {
            ticket,
            tokens: step
                .tokens
                .iter()
                .zip(&history)
                .map(|(t, h)| [h.len() as u32 - 1, t.id, t.parent])
                .collect(),
            choices,
            logits: step.logits,
            masks: step.masks,
            bits: None,
            read: None,
        });
        Ok(ticket)
    }

    /// 終わるまでは、書き込む先と状態を壊しておく。途中でやめれば、そのまま残る。
    fn submit_read(&mut self, read: &Read) -> Result<Ticket> {
        self.check_idle()?;
        check_read(read, self.limits)?;
        let (mut written, mut all) = (Vec::new(), Vec::new());
        for c in read.seqs {
            let base = self.read(&c.seq)?;
            let end = c.seq.length + c.tokens.len() as u32;
            // 途中で範囲から外れるブロックも、最後まで使う
            let kv: Vec<_> = (c.seq.length..end)
                .zip(c.tokens)
                .map(|(p, &t)| {
                    let b = (p / KV_BLOCK) as usize;
                    (p, t, [c.seq.global[b], c.seq.local[b]])
                })
                .collect();
            let history = [&base[..], c.tokens].concat();
            let mut states = Vec::new();
            if !self.states.is_empty() {
                states.push((c.seq.state, history.clone()));
                let saved = |s: crate::Save| (s.to, history[..base.len() + s.at as usize].to_vec());
                states.extend(c.save.map(saved));
            }
            all.push(history);
            written.push(Written { kv, states });
        }
        for w in &written {
            w.kv.iter().for_each(|&(p, _, b)| self.put(p, b, None));
            for &(s, _) in &w.states {
                self.states[s as usize] = None;
                self.saved.remove(&(Part::State, s));
            }
        }
        let choices = read.picks.iter();
        let choices = choices.map(|p| (self.choose(&all[p.token as usize], &p.sampling), p.mask));
        let choices = choices.collect();
        let n = read.seqs.iter().map(|c| c.tokens.len() as u32).sum();
        let ticket = self.start(n);
        self.reads.push(n);
        self.pending = Some(Pending {
            ticket,
            tokens: Vec::new(),
            choices,
            logits: false,
            masks: read.masks,
            bits: None,
            read: Some(written),
        });
        Ok(ticket)
    }

    fn set_mask(&mut self, ticket: Ticket, bits: &[u32]) -> Result<()> {
        let words = self.limits.vocab.div_ceil(32) as usize;
        let p = self.pending(ticket)?;
        if p.masks == 0 || p.bits.is_some() || bits.len() != words * p.masks as usize {
            return Err(Error::invalid(pick(
                "the mask length, or the order of passing masks",
                "マスクの長さか、渡す順序",
            )));
        }
        p.bits = Some(bits.to_vec());
        Ok(())
    }

    fn wait(&mut self, ticket: Ticket) -> Result<StepResult> {
        let (vocab, words) = (self.limits.vocab, self.limits.vocab.div_ceil(32) as usize);
        let p = self.pending(ticket)?;
        if p.masks > 0 && p.bits.is_none() {
            return Err(Error::invalid(pick(
                "waiting for the step before passing its masks",
                "マスクを渡す前に完了を待っています",
            )));
        }
        let p = self.pending.take().expect("just checked");
        if self.interrupted.0.swap(false, Ordering::AcqRel) {
            return Err(Error::Cancelled);
        }
        let mut r = StepResult::default();
        for (c, mask) in p.choices {
            let bits = p.bits.as_ref().filter(|_| mask != NONE);
            let allowed = |t: u32| {
                bits.is_none_or(|m| m[mask as usize * words + t as usize / 32] >> (t % 32) & 1 == 1)
            };
            // 望みのトークンが禁止されていれば、次に番号の大きい許可されたトークンを選ぶ
            let token = (0..vocab)
                .map(|i| (c + i) % vocab)
                .find(|&t| allowed(t))
                .ok_or_else(|| {
                    Error::invalid(pick(
                        "a mask that allows no token",
                        "選べるトークンがないマスク",
                    ))
                })?;
            r.outputs.push(Output {
                token,
                logprob: 0.0,
            });
            if p.logits {
                r.logits
                    .extend((0..vocab).map(|t| if t == c { 0.0 } else { -100.0 }));
            }
        }
        match p.read {
            None => self.done = Some((ticket, p.tokens)),
            Some(all) => {
                for w in all {
                    for (p, t, b) in w.kv {
                        self.put(p, b, Some((p, t)));
                    }
                    for (s, tokens) in w.states {
                        self.states[s as usize] = Some(tokens);
                    }
                }
            }
        }
        Ok(r)
    }

    fn commit(&mut self, ticket: Ticket, commits: &[Commit]) -> Result<()> {
        let Some((_, tokens)) = self.done.take().filter(|d| d.0 == ticket) else {
            return Err(Error::invalid(pick(
                "this step cannot be committed",
                "記録できるステップではありません",
            )));
        };
        for c in commits {
            check_commit(c, self.limits)?;
            let mut parent = NONE;
            for (i, &t) in c.tokens.iter().enumerate() {
                let p = c.seq.length + i as u32;
                match tokens.get(t as usize) {
                    Some(&[q, id, up]) if q == p && up == parent => {
                        let b = (p / KV_BLOCK) as usize;
                        self.put(p, [c.seq.global[b], c.seq.local[b]], Some((p, id)));
                    }
                    _ => {
                        return Err(Error::invalid(pick(
                            "the accepted tokens are not a single branch",
                            "採用するトークンが 1 本の枝ではありません",
                        )));
                    }
                }
                parent = t;
                if !self.states.is_empty() {
                    let id = tokens[t as usize][1];
                    let state = self.states[c.seq.state as usize].as_mut();
                    let state = state.ok_or_else(|| {
                        Error::invalid(pick(
                            "a state that was not initialized",
                            "初期化していない状態",
                        ))
                    })?;
                    state.push(id);
                    if let Some(s) = c.save.filter(|s| s.at as usize == i + 1) {
                        self.states[s.to as usize] = Some(state.clone());
                        self.saved.remove(&(Part::State, s.to));
                    }
                }
            }
        }
        Ok(())
    }

    /// 正しい続きを `accuracy` の割合で先頭の候補にし、外れた位置では 2 番目に置くか、候補から外す。
    fn draft(&mut self, drafts: &[Draft]) -> Result<Vec<Lattice>> {
        let Some(DraftLimits {
            depth,
            top_k,
            chain,
        }) = self.limits.draft
        else {
            return Err(Error::invalid(pick(
                "no drafter is loaded",
                "ドラフターを読み込んでいません",
            )));
        };
        let mut out = Vec::new();
        for d in drafts {
            let mut h = self.read(&d.seq)?;
            h.push(d.token);
            let mut l = Lattice {
                top_k: top_k as usize,
                chain,
                ..Lattice::default()
            };
            for _ in 0..depth {
                let right = (self.model)(&h) % self.limits.vocab;
                let dice = mix(h.len() as u64 * 7919 + u64::from(right)) % 100;
                let at = match dice as u32 {
                    x if x < self.accuracy => 0,
                    x if x % 2 == 0 => 1,
                    _ => top_k,
                };
                l.ids.extend((0..top_k).map(|k| {
                    // 正解の位置を基準に、番号を 1 つずつずらした候補を並べる
                    (right + k + self.limits.vocab - at.min(top_k)) % self.limits.vocab
                }));
                for _ in 0..if chain { 1 } else { top_k } {
                    l.scores.extend((0..top_k).map(|k| -2.0 * k as f32));
                }
                h.push(right);
            }
            out.push(l);
        }
        let t = Duration::from_millis(20);
        self.now += t;
        self.stats.drafts += drafts.len() as u64;
        self.stats.draft_ns += t.as_nanos() as u64;
        Ok(out)
    }

    fn copy_blocks(&mut self, global: &[[u32; 2]], local: &[[u32; 2]]) -> Result<()> {
        let l = self.limits;
        for (part, pool, pairs, open, vram) in [
            (
                Part::Global,
                &mut self.global,
                global,
                self.open,
                l.global_blocks,
            ),
            (
                Part::Local,
                &mut self.local,
                local,
                l.local_blocks,
                l.local_blocks,
            ),
        ] {
            for &[from, to] in pairs {
                let (a, b) = (from.min(to), from.max(to));
                if b as usize >= pool.len() || a >= open || (open..vram).contains(&b) {
                    return Err(Error::invalid(pick(
                        "number of the block to copy",
                        "写すブロックの番号",
                    )));
                }
                // RAM の中身は、ファイルから戻したものかもしれない
                if let Some(b) = self.saved.get(&(part, from)) {
                    pool[from as usize] = b.chunks(8).map(cell).collect();
                }
                pool[to as usize] = pool[from as usize].clone();
                self.saved.remove(&(part, to));
            }
        }
        Ok(())
    }

    fn copy_states(&mut self, pairs: &[[u32; 2]]) -> Result<()> {
        check_states(pairs, self.limits)?;
        for &[from, to] in pairs {
            if let Some(b) = self.saved.get(&(Part::State, from)) {
                let word = |b: &[u8]| u32::from_le_bytes(b.try_into().expect("4 bytes"));
                let n = word(&b[..4]) as usize;
                self.states[from as usize] = Some(b[4..].chunks(4).take(n).map(word).collect());
            }
            self.saved.remove(&(Part::State, to));
            self.states[to as usize] = match from {
                NONE => Some(Vec::new()),
                f => self.states[f as usize].clone(),
            };
        }
        Ok(())
    }

    fn saved(&mut self, part: Part, id: u32) -> Result<&mut [u8]> {
        let l = self.limits;
        let (vram, n) = match part {
            Part::Global => (l.global_blocks, self.global.len()),
            Part::Local => (l.local_blocks, self.local.len()),
            Part::State => (l.states, self.states.len()),
        };
        if id < vram || id as usize >= n {
            return Err(Error::invalid(pick(
                "number of the data kept in RAM",
                "RAM に残したデータの番号",
            )));
        }
        // 確かめられるように、中身をバイト列に直す。長さは、番号によらず同じにする
        let bytes = || match part {
            Part::State => {
                let t = self.states[id as usize].as_deref().unwrap_or(&[]);
                let mut b: Vec<u8> = [t.len() as u32]
                    .iter()
                    .chain(t)
                    .flat_map(|x| x.to_le_bytes())
                    .collect();
                b.resize(4 + 4 * l.context as usize, 0);
                b
            }
            _ => {
                let pool = if part == Part::Global {
                    &self.global
                } else {
                    &self.local
                };
                let cells = pool[id as usize].iter();
                let pair = |c: &Option<(u32, u32)>| c.map_or([NONE; 2], |(p, t)| [p, t]);
                cells.flat_map(pair).flat_map(u32::to_le_bytes).collect()
            }
        };
        let old = self.saved.remove(&(part, id));
        let b = old.unwrap_or_else(bytes);
        Ok(self.saved.entry((part, id)).or_insert(b))
    }

    fn set_places(&mut self, places: &[u32]) -> Result<()> {
        self.places = places.to_vec();
        Ok(())
    }

    fn set_kv_blocks(&mut self, n: u32) -> Result<()> {
        if n == 0 || n > self.most.min(self.limits.global_blocks) {
            return Err(Error::Engine("no memory".into()));
        }
        // 返した分の中身は残らない
        for b in &mut self.global[n.min(self.open) as usize..self.limits.global_blocks as usize] {
            b.fill(None);
        }
        self.open = n;
        Ok(())
    }

    fn interrupter(&self) -> Arc<dyn Interrupt> {
        self.interrupted.clone()
    }

    fn stats(&self) -> Result<Stats> {
        Ok(self.stats)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Pick, Sampling, Save, Token};

    const LIMITS: Limits = Limits {
        vocab: 100,
        context: 600,
        max_batch: 8,
        max_read: 300,
        max_picks: 4,
        max_seqs: 2,
        global_blocks: 4,
        open_blocks: 4,
        local_blocks: 4,
        window: 100,
        states: 0,
        saved_states: 0,
        saved_blocks: [0; 2],
        draft: Some(DraftLimits {
            depth: 5,
            top_k: 3,
            chain: false,
        }),
    };

    /// 直前のトークン + 1 を出す。
    fn mock() -> MockBackend {
        MockBackend::new(
            LIMITS,
            Box::new(|h| h[h.len() - 1] + 1),
            Box::new(|n| Duration::from_millis(100 + u64::from(n))),
        )
    }

    fn chain(ids: &[u32], seq: u32) -> Vec<Token> {
        let parent = |i: usize| if i == 0 { NONE } else { i as u32 - 1 };
        let token = |(i, &id): (usize, &u32)| Token {
            id,
            seq,
            parent: parent(i),
        };
        ids.iter().enumerate().map(token).collect()
    }

    fn pick(token: u32) -> Pick {
        Pick {
            token,
            mask: NONE,
            sampling: Sampling::GREEDY,
        }
    }

    const EMPTY: SeqView = SeqView {
        global: &[],
        local: &[],
        length: 0,
        state: 0,
    };

    fn step<'a>(seqs: &'a [SeqView], tokens: &'a [Token], picks: &'a [Pick]) -> Step<'a> {
        Step {
            seqs,
            tokens,
            picks,
            masks: 0,
            logits: false,
        }
    }

    #[test]
    fn commit_writes_only_the_accepted_branch() {
        let mut m = mock();
        // 5 の子に 6 と 9、9 の子に 10
        let mut t = chain(&[5, 6, 9, 10], 0);
        t[2].parent = 0;
        let p = [pick(1), pick(3)];
        let k = m.submit(&step(&[EMPTY], &t, &p)).unwrap();
        let out: Vec<_> = m.wait(k).unwrap().outputs.iter().map(|o| o.token).collect();
        assert_eq!(out, [7, 11]);
        let seq = SeqView {
            global: &[3],
            local: &[1],
            length: 0,
            state: 0,
        };
        let bad = Commit {
            seq,
            tokens: &[0, 1, 2],
            save: None,
        };
        assert!(m.commit(k, &[bad]).is_err(), "兄弟は続かない");
        let k = m.submit(&step(&[EMPTY], &t, &p)).unwrap();
        m.wait(k).unwrap();
        let good = Commit {
            seq,
            tokens: &[0, 2],
            save: None,
        };
        m.commit(k, &[good]).unwrap();
        assert!(m.commit(k, &[good]).is_err(), "2 度は書けない");
        let seq = SeqView { length: 2, ..seq };
        assert_eq!(m.read(&seq).unwrap(), [5, 9]);
        m.copy_blocks(&[[3, 0]], &[[1, 0]]).unwrap();
        let copy = SeqView {
            global: &[0],
            local: &[0],
            length: 2,
            state: 0,
        };
        assert_eq!(m.read(&copy).unwrap(), [5, 9]);
        let wrong = SeqView { local: &[2], ..seq };
        assert!(m.read(&wrong).is_err(), "書いていないブロック");
        assert_eq!(m.now(), Duration::from_millis(208));
    }

    #[test]
    fn states_must_match_the_committed_tokens() {
        let l = Limits {
            states: 1,
            saved_states: 1,
            ..LIMITS
        };
        let mut m = MockBackend::new(
            l,
            Box::new(|h| h[h.len() - 1] + 1),
            Box::new(|_| Duration::ZERO),
        );
        let t = chain(&[5, 6, 7], 0);
        assert!(
            m.submit(&step(&[EMPTY], &t, &[])).is_err(),
            "初期化していない"
        );
        m.copy_states(&[[NONE, 0]]).unwrap();
        let run = |m: &mut MockBackend| {
            let k = m.submit(&step(&[EMPTY], &t, &[])).unwrap();
            m.wait(k).unwrap();
            k
        };
        let seq = SeqView {
            global: &[0],
            local: &[0],
            ..EMPTY
        };
        let c = |at, to| Commit {
            seq,
            tokens: &[0, 1, 2],
            save: Some(Save { at, to }),
        };
        for (at, to) in [(0, 1), (4, 1), (2, 0), (2, 2)] {
            let k = run(&mut m);
            assert!(m.commit(k, &[c(at, to)]).is_err());
        }
        let k = run(&mut m);
        m.commit(k, &[c(2, 1)]).unwrap();
        let at = |length| SeqView { length, ..seq };
        assert_eq!(m.read(&at(3)).unwrap(), [5, 6, 7]);
        assert!(m.read(&at(2)).is_err(), "状態は戻らない");
        m.copy_states(&[[1, 0]]).unwrap();
        assert_eq!(m.read(&at(2)).unwrap(), [5, 6]);
        assert!(m.copy_states(&[[0, 2]]).is_err());
    }

    #[test]
    fn reads_write_as_they_go() {
        let l = Limits {
            states: 1,
            saved_states: 1,
            ..LIMITS
        };
        let mut m = MockBackend::new(
            l,
            Box::new(|h| h[h.len() - 1] + 1),
            Box::new(|n| Duration::from_millis(n.into())),
        );
        m.copy_states(&[[NONE, 0]]).unwrap();
        let ids: Vec<u32> = (0..280).map(|i| i % 90).collect();
        let at = |length| SeqView {
            global: &[3, 1],
            local: &[0, 2],
            length,
            state: 0,
        };
        let part = |length, tokens, save| Commit {
            seq: at(length),
            tokens,
            save,
        };
        let read = |m: &mut MockBackend, c: Commit| {
            let p = [pick(0)];
            m.submit_read(&Read {
                seqs: &[c],
                picks: &p,
                masks: 0,
            })
        };
        let save = Some(Save { at: 260, to: 1 });
        let k = read(&mut m, part(0, &ids, save)).unwrap();
        assert_eq!(m.wait(k).unwrap().outputs[0].token, 280 % 90);
        assert!(m.commit(k, &[]).is_err(), "もう書いてある");
        assert_eq!(m.read(&at(280)).unwrap(), ids);
        assert_eq!((&m.batches[..], &m.reads[..]), (&[280][..], &[280][..]));
        // 途中でやめると、状態と、その先の KV が壊れる。残した状態からはやり直せる
        let k = read(&mut m, part(280, &[1, 2], None)).unwrap();
        m.interrupter().interrupt();
        assert!(matches!(m.wait(k), Err(Error::Cancelled)));
        assert!(m.read(&at(280)).is_err());
        m.copy_states(&[[1, 0]]).unwrap();
        assert_eq!(m.read(&at(260)).unwrap(), ids[..260]);
        for bad in [
            part(260, &[][..], None),
            part(260, &[0; 301], None),
            part(260, &[100], None),
            part(500, &[1; 20], None),
            part(260, &[1], Some(Save { at: 2, to: 1 })),
        ] {
            assert!(matches!(read(&mut m, bad), Err(Error::Invalid(_))));
        }
    }

    #[test]
    fn mask_arrives_after_submission() {
        let mut m = mock();
        let t = chain(&[5], 0);
        let p = [Pick { mask: 0, ..pick(0) }];
        let s = Step {
            masks: 1,
            ..step(&[EMPTY], &t, &p)
        };
        let k = m.submit(&s).unwrap();
        assert!(m.wait(k).is_err(), "マスクを待つ");
        assert!(m.submit(&s).is_err(), "同時に 1 つまで");
        assert!(m.set_mask(k, &[0; 3]).is_err());
        m.set_mask(k, &[1 << 9, 0, 0, 0]).unwrap();
        assert!(m.set_mask(k, &[0; 4]).is_err(), "2 回目は断る");
        assert_eq!(m.wait(k).unwrap().outputs[0].token, 9);
        assert!(m.wait(k).is_err());
    }

    #[test]
    fn interrupted_steps_report_it() {
        let mut m = mock();
        let i = m.interrupter();
        i.interrupt();
        let t = chain(&[5], 0);
        m.run(&step(&[EMPTY], &t, &[]))
            .expect("投入前の取り消しは関係ない");
        let k = m.submit(&step(&[EMPTY], &t, &[])).unwrap();
        i.interrupt();
        assert!(matches!(m.wait(k), Err(Error::Cancelled)));
        assert!(m.commit(k, &[]).is_err());
        m.run(&step(&[EMPTY], &t, &[])).unwrap();
    }

    #[test]
    fn drafts_contain_the_right_answer_as_often_as_asked() {
        let mut m = mock();
        for (accuracy, all) in [(100, true), (0, false)] {
            m.accuracy = accuracy;
            let d = Draft {
                seq: EMPTY,
                token: 7,
                least: 0.0,
            };
            let l = &m.draft(&[d]).unwrap()[0];
            assert_eq!((l.ids.len(), l.scores.len()), (15, 45));
            assert_eq!(l.ids[0] == 8 && l.ids[12] == 12, all, "{:?}", l.ids);
        }
    }

    #[test]
    fn bad_steps_are_refused() {
        let mut m = mock();
        let short = SeqView {
            global: &[0],
            local: &[0],
            length: 300,
            state: 0,
        };
        let gone = SeqView {
            global: &[0, 1],
            local: &[NONE, NONE],
            length: 300,
            state: 0,
        };
        let t = chain(&[1, 2], 0);
        let mut orphan = t.clone();
        orphan[1].parent = 1;
        let cases: [(&[SeqView], Vec<Token>, &[Pick]); 10] = [
            (&[EMPTY], vec![], &[]),
            (&[EMPTY], chain(&[0; 9], 0), &[]),
            (&[EMPTY], chain(&[1], 1), &[]),
            (&[EMPTY], chain(&[100], 0), &[]),
            (&[EMPTY], orphan, &[]),
            (&[EMPTY], t.clone(), &[pick(1), pick(0)]),
            (&[EMPTY], t.clone(), &[pick(2)]),
            (&[EMPTY; 3], t.clone(), &[]),
            (&[short], t.clone(), &[]),
            (&[gone], t.clone(), &[]),
        ];
        for (seqs, tokens, picks) in &cases {
            let r = m.run(&step(seqs, tokens, picks));
            assert!(matches!(r, Err(Error::Invalid(_))), "{tokens:?} {picks:?}");
        }
        let hot = Sampling {
            temperature: f32::NAN,
            ..Sampling::GREEDY
        };
        let p = [Pick {
            sampling: hot,
            ..pick(0)
        }];
        assert!(m.run(&step(&[EMPTY], &t, &p)).is_err());
    }
}
