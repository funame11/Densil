//! KV のブロックの割り当て、共有、解放。
//!
//! いっぱいになったブロックは複数の系列で共有し、書きかけのブロックは 1 つの系列だけが持つ。
//! 終わった系列は、空きが足りなくなるまで残しておき、同じ書き出しの入力に使い回す。
//!
//! VRAM が足りなくなったら、終わった系列のブロックを、長く使っていないものから RAM へ移す。使うときに VRAM へ
//! 戻すので、計算し直さずに済む。中身は写すだけなので、結果は変わらない。RAM も足りなくなったら捨てる。
//!
//! ローカル層のあるモデルでは、先へ進んだ系列を途中の長さから使うことができない。次の入力が分かれやすい長さでは、
//! そこから続けるのに要るブロックを残しておく([`Kv::pin`])。
//!
//! 手の空いている間に、残してある系列をファイルにも書く([`Kv::keep`])。起動し直した後や、RAM からもあふれた後は、
//! そこから読み戻す。
//!
//! 推論の深さのように、会話の始めに書く短い指定だけが変わったときは、その前後だけを計算し直し、続きの KV はそのまま
//! つなぐ([`Kv::join`])。
//!
//! 線形 Attention のあるモデルでは、系列ごとに大きさの決まった状態も持つ。状態は途中の長さに戻せないので、
//! 使い回せるのは、残しておいた状態の長さちょうどまでになる。次に使われやすい長さを選んで RAM に残す。

use crate::store::{Store, least};
use densil_core::{Error, Result, pick};
use densil_engine::{Backend, KV_BLOCK, Limits, NONE, Part, Save, SeqView};
use std::ops::Range;

/// VRAM の `vram` 個と、それに続く番号の、RAM の領域。
#[derive(Debug)]
struct Pool {
    refs: Vec<u32>,
    vram: u32,
    /// `vram` のうち、使える数。番号は先頭から続く。
    open: u32,
    free: Vec<u32>,
    /// RAM の空き。まだ使ったことのないものは、番号の大きい順に、先のほうに並ぶ。
    spare: Vec<u32>,
    /// RAM の領域のうち、使ってよい数と、使ったことのある数。メモリは、初めて使うときに確保される。
    kept: u32,
    warm: u32,
}

impl Pool {
    fn new(vram: u32, open: u32, ram: u32) -> Self {
        Self {
            refs: vec![0; (vram + ram) as usize],
            vram,
            open,
            free: (0..open).rev().collect(),
            spare: (vram..vram + ram).rev().collect(),
            kept: ram,
            warm: 0,
        }
    }
    /// RAM の空きを 1 つ取り出す。
    fn take_ram(&mut self) -> Option<u32> {
        let b = self.spare.pop()?;
        self.warm = self.warm.max(b - self.vram + 1);
        Some(b)
    }
    /// RAM の領域を `n` 個まで使う。もう使ったことのあるものは減らせない。
    fn keep(&mut self, n: u32) {
        let n = n.clamp(self.warm, self.refs.len() as u32 - self.vram);
        let (now, end) = (self.vram + self.kept, self.vram + n);
        self.spare.retain(|&b| b < end);
        self.spare.splice(0..0, (now..end).rev());
        self.kept = n;
    }
    fn alloc(&mut self) -> Option<u32> {
        let b = self.free.pop()?;
        self.refs[b as usize] = 1;
        Some(b)
    }
    fn retain(&mut self, b: u32) {
        if b != NONE {
            self.refs[b as usize] += 1;
        }
    }
    fn release(&mut self, b: u32) {
        if b != NONE {
            let r = &mut self.refs[b as usize];
            *r = r.checked_sub(1).expect("block already freed");
            if *r == 0 {
                self.give(b);
            }
        }
    }
    fn give(&mut self, b: u32) {
        if b < self.vram {
            self.free.push(b);
        } else {
            self.spare.push(b);
        }
    }
    /// `from` の中身を `to` へ写した後に、参照も移す。`to` は空きから取り出したもの。
    fn moved(&mut self, from: u32, to: u32) {
        self.refs.swap(from as usize, to as usize);
        self.give(from);
    }
    /// VRAM の、使用中のブロックの数。
    fn used(&self) -> usize {
        self.open as usize - self.free.len()
    }
    fn in_ram(&self, b: u32) -> bool {
        b != NONE && b >= self.vram
    }
}

/// ブロックの種類。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Global,
    Local,
}

/// 1 つの系列の、確定したトークンとブロックの表。
#[derive(Debug)]
pub struct Track {
    tokens: Vec<u32>,
    global: Vec<u32>,
    local: Vec<u32>,
    /// 状態の番号。進行中の系列は VRAM、残してある系列は RAM のもの。なければ [`NONE`]。
    state: u32,
    /// 通るときに状態を残す長さ。昇順。
    marks: Vec<usize>,
    /// ほかの入力と分かれるので、通り過ぎずに 1 度止まる長さ。
    stop: usize,
    /// 次の記録で残す、状態の長さと番号。
    saving: Option<(usize, u32)>,
    /// 通るときに、そこから続けられるよう残す長さ。`true` は、ほかの入力と分かれた長さ。
    pins: Vec<(usize, bool)>,
    /// `pins` のほかに、この長さごとにも残す。0 なら残さない。
    every: usize,
    /// この長さまで進んだら、古い系列の続きをつなぐ([`Kv::join`])。
    join: Option<usize>,
}

impl Default for Track {
    fn default() -> Self {
        Self {
            tokens: Vec::new(),
            global: Vec::new(),
            local: Vec::new(),
            state: NONE,
            marks: Vec::new(),
            stop: 0,
            saving: None,
            pins: Vec::new(),
            every: 0,
            join: None,
        }
    }
}

impl Track {
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }
    pub fn len(&self) -> usize {
        self.tokens.len()
    }
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }
    pub fn view(&self) -> SeqView<'_> {
        SeqView {
            global: &self.global,
            local: &self.local,
            length: self.tokens.len() as u32,
            state: self.state,
        }
    }
    fn table(&self, k: Kind) -> &Vec<u32> {
        match k {
            Kind::Global => &self.global,
            Kind::Local => &self.local,
        }
    }
    fn table_mut(&mut self, k: Kind) -> &mut Vec<u32> {
        match k {
            Kind::Global => &mut self.global,
            Kind::Local => &mut self.local,
        }
    }
}

struct Cached {
    track: Track,
    used: u64,
    /// ほかの入力と分かれた長さか。
    split: bool,
}

pub struct Kv {
    global: Pool,
    local: Pool,
    /// 状態を置く、VRAM と RAM の領域。
    states: Pool,
    saved: Pool,
    limits: Limits,
    cached: Vec<Cached>,
    clock: u64,
    /// RAM を確保できなかったので、もう移さない。
    full: bool,
    /// これより短い系列は、RAM にもファイルにも移さない。
    short: usize,
    /// これより短い続きは、つながずに計算し直す。
    joining: usize,
    disk: Option<Disk>,
}

/// ファイルに残すのに使うもの。
struct Disk {
    store: Store,
    /// 読み書きの間だけ中身を置く、RAM の領域。グローバル層とローカル層のブロックと、状態。ないものは [`NONE`]。
    desk: [u32; 3],
    /// これから書く、`cached` の添字。後ろから順に書く。`cached` が変わったら、作り直す。
    plan: Option<Vec<usize>>,
    /// この時刻までに使ったものは、もう書いたか、大きさの上限のために捨てた。
    done: u64,
}

/// 先頭から一致するトークンの数。
pub fn common(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(a, b)| a == b).count()
}

/// 続きをつなぐ元。`cached` か、ファイルに残したものの添字。
enum From {
    Memory(usize),
    Disk(usize),
}

/// `prompt` との違いが `spans` の中で始まる系列 `old` の、続きをつなぐ長さと、つないだ後の長さ。`from` は、もう
/// 計算してある長さ。
fn patched(
    old: &[u32],
    prompt: &[u32],
    spans: &[Range<usize>],
    from: usize,
) -> Option<(usize, usize)> {
    let first = common(old, prompt);
    let s = spans.iter().find(|s| s.contains(&first))?;
    let join = from.max(s.end).next_multiple_of(BLOCK);
    if join >= old.len().min(prompt.len()) {
        return None;
    }
    // つなぐ前に別の違いもあれば、同じ会話の続きとは言えない
    let same = |i: usize| old[i] == prompt[i] || spans.iter().any(|s| s.contains(&i));
    let n = join + common(&old[join..], &prompt[join..]);
    (first..join).all(same).then_some((join, n))
}

/// ローカル層のブロックを持っている、最初の番号。
fn held(t: &Track) -> usize {
    let gone = t.local.iter().rposition(|&x| x == NONE);
    gone.map_or(0, |i| i + 1)
}

/// ブロックを 1 つ写す。
fn copy(b: &mut dyn Backend, k: Kind, from: u32, to: u32) -> Result<()> {
    let pair = &[[from, to]][..];
    match k {
        Kind::Global => b.copy_blocks(pair, &[]),
        Kind::Local => b.copy_blocks(&[], pair),
    }
}

const BLOCK: usize = KV_BLOCK as usize;
/// 状態を残す価値がある、計算し直さずに済む長さ。
const WORTH: usize = 32;
/// 入力の最後のこの数より前で、状態を残す。会話の続きでは、応答の始まりの印と思考の部分が書き換わるため。
const TAIL: usize = 8;
/// これより短い系列は、計算し直しても速いので、RAM へ移さずに捨て、ファイルにも残さない。
const SHORT: usize = 1024;
/// ファイルから読み戻す価値がある、計算し直さずに済む長さ。
const WORTH_READING: usize = 256;
/// 古い系列の続きをつなぐ価値がある、計算し直さずに済む長さ。短ければ、正確に計算し直す。
const WORTH_JOINING: usize = 1024;
/// 途中から続けられる長さを、コンテキスト長の間に残す数。
const PINS: usize = 8;

impl Kv {
    pub fn new(limits: Limits) -> Self {
        Self {
            global: Pool::new(
                limits.global_blocks,
                limits.open_blocks,
                limits.saved_blocks[0],
            ),
            local: Pool::new(
                limits.local_blocks,
                limits.local_blocks,
                limits.saved_blocks[1],
            ),
            states: Pool::new(limits.states, limits.states, 0),
            saved: Pool::new(limits.saved_states, limits.saved_states, 0),
            limits,
            cached: Vec::new(),
            clock: 0,
            full: false,
            short: SHORT,
            joining: WORTH_JOINING,
            disk: None,
        }
    }

    /// 残した系列をファイルにも書き、使い回す。`open` には、ブロックと状態の大きさを渡す。使える RAM の領域が
    /// ないか、`open` がファイルを返さなければ `false`。
    pub fn attach(
        &mut self,
        b: &mut dyn Backend,
        open: impl FnOnce([u64; 3], Limits) -> Result<Option<Store>>,
    ) -> Result<bool> {
        let l = self.limits;
        let local = l.window > 0;
        // 状態の 1 つは、会話を残すのに使う
        if self.global.spare.is_empty()
            || (local && self.local.spare.is_empty())
            || (self.linear() && l.saved_states < 2)
        {
            return Ok(false);
        }
        self.clear();
        let mut desk = [NONE; 3];
        let take = |p: &mut Pool| {
            let b = p.take_ram().expect("nothing is saved yet");
            p.refs[b as usize] = 1;
            b
        };
        desk[0] = take(&mut self.global);
        if local {
            desk[1] = take(&mut self.local);
        }
        if self.linear() {
            desk[2] = l.states + self.saved.alloc().expect("nothing is saved yet");
        }
        let mut sizes = [0; 3];
        for (p, n) in [Part::Global, Part::Local, Part::State]
            .into_iter()
            .zip(&mut sizes)
        {
            if desk[p as usize] != NONE {
                *n = b.saved(p, desk[p as usize])?.len() as u64;
            }
        }
        let store = open(sizes, l)?;
        let ready = store.is_some();
        match store {
            Some(store) => {
                self.disk = Some(Disk {
                    store,
                    desk,
                    plan: None,
                    done: 0,
                });
            }
            None => self.put_back(desk),
        }
        Ok(ready)
    }

    fn put_back(&mut self, desk: [u32; 3]) {
        self.global.release(desk[0]);
        self.local.release(desk[1]);
        self.free_state(desk[2]);
    }

    /// ファイルを使うのをやめる。
    pub fn detach(&mut self) {
        if let Some(d) = self.disk.take() {
            self.put_back(d.desk);
        }
    }

    /// ファイルに残しているか。
    pub fn saving(&self) -> bool {
        self.disk.is_some()
    }

    /// ファイルに残してある大きさ。
    pub fn stored(&self) -> u64 {
        self.disk.as_ref().map_or(0, |d| d.store.bytes())
    }

    /// 残してある系列を、1 つずつファイルに書く。まだ書くものがあれば `true`。
    pub fn keep(&mut self, b: &mut dyn Backend) -> Result<bool> {
        let Some(mut d) = self.disk.take() else {
            return Ok(false);
        };
        let plan = d.plan.take();
        let mut plan = plan.unwrap_or_else(|| self.worth_keeping(&d.store, d.done));
        let r = match plan.last() {
            Some(&i) => self.keep_one(&mut d, i, b),
            None => Ok(false),
        };
        if matches!(r, Ok(true)) {
            plan.pop();
        }
        let more = !plan.is_empty();
        if r.is_ok() && !more && d.done < self.clock {
            d.done = self.clock;
            d.store.tidy();
        }
        d.plan = Some(plan);
        self.disk = Some(d);
        r.map(|_| more)
    }

    /// 捨てようとしている系列 `i` を、価値があればファイルに残す。RAM に移す場所がなくても、会話を失わないようにする。
    ///
    /// 書けなくても、捨てることはできる。書けないことは、次に [`Kv::keep`] を呼んだときに分かる。
    fn rescue(&mut self, i: usize, b: &mut dyn Backend) {
        // ファイルから読んでいる間は書かない。その前に書いてある
        let Some(mut d) = self.disk.take() else {
            return;
        };
        d.plan = None;
        if self.worth_keeping(&d.store, d.done).contains(&i) {
            while matches!(self.keep_one(&mut d, i, b), Ok(false)) {}
        }
        self.disk = Some(d);
    }

    /// 長さ `n` の系列を読み戻すと、手元のものを捨てることになるなら、先にすべて書く。
    fn rescue_all(&self, d: &mut Disk, n: usize, b: &mut dyn Backend) {
        let all = n.div_ceil(BLOCK);
        let local = all - self.limits.first_local(n as u32);
        let fits = |p: &Pool, n: usize| n <= p.free.len() + p.spare.len();
        let roomy = match self.linear() {
            true => !self.saved.free.is_empty(),
            false => fits(&self.local, local),
        };
        if roomy && fits(&self.global, all) {
            return;
        }
        for i in self.worth_keeping(&d.store, d.done) {
            while matches!(self.keep_one(d, i, b), Ok(false)) {}
        }
    }

    /// 系列に足りないものを 1 つ書く。そろって目次も書いたら `true`。
    fn keep_one(&self, d: &mut Disk, i: usize, b: &mut dyn Backend) -> Result<bool> {
        let (c, l) = (&self.cached[i], self.limits);
        let (t, all, first) = (&c.track, d.store.names(&c.track.tokens), held(&c.track));
        let Some((p, k)) = d.store.missing(&all, first) else {
            d.store.finish(&t.tokens, all, first, c.split)?;
            return Ok(true);
        };
        let (from, vram) = match p {
            Part::Global => (t.global[k], l.global_blocks),
            Part::Local => (t.local[k], l.local_blocks),
            Part::State => (t.state, l.states),
        };
        let desk = d.desk[p as usize];
        let at = if from >= vram { from } else { desk };
        if from < vram {
            match p {
                Part::Global => copy(b, Kind::Global, from, desk)?,
                Part::Local => copy(b, Kind::Local, from, desk)?,
                Part::State => b.copy_states(&[[from, desk]])?,
            }
        }
        d.store.put(p, all[k], b.saved(p, at)?)?;
        Ok(false)
    }

    /// ファイルに残す価値のある系列。大事なものほど後ろに置く。
    ///
    /// 会話の終わりと、そのすぐ手前のものと、続きが実際に分かれた長さだけを残す。一定の長さごとに残した途中の
    /// ものまで書くと、書く量が何倍にもなる。
    fn worth_keeping(&self, store: &Store, done: u64) -> Vec<usize> {
        let mut all: Vec<usize> = (0..self.cached.len()).collect();
        all.sort_by_key(|&i| std::cmp::Reverse(self.cached[i].track.len()));
        let part = |i: usize, of: usize| {
            let of = &self.cached[of].track.tokens;
            of.starts_with(&self.cached[i].track.tokens)
        };
        // 会話の終わりごとに、そのすぐ手前のものをもう見つけたか
        let mut ends: Vec<(usize, bool)> = Vec::new();
        let mut kept = Vec::new();
        for i in all {
            let (mut end, mut last) = (true, false);
            for (e, found) in &mut ends {
                if part(i, *e) {
                    end = false;
                    last |= !std::mem::replace(found, true);
                }
            }
            if end {
                ends.push((i, false));
            }
            if end || last || self.cached[i].split {
                kept.push(i);
            }
        }
        kept.retain(|&i| {
            let t = &self.cached[i].track;
            self.cached[i].used > done
                && t.len() >= self.short
                && !store.has(&store.names(&t.tokens), held(t))
        });
        kept.sort_by_key(|&i| (self.cached[i].used, self.cached[i].track.len()));
        kept
    }

    /// ファイルから、`prompt` の先頭の `n` トークンの系列を読み戻す。`have` と同じ部分は、読まずに共有する。
    fn load(
        &mut self,
        d: &Disk,
        (at, n): (usize, usize),
        prompt: &[u32],
        have: Option<&Track>,
        b: &mut dyn Backend,
    ) -> Result<Track> {
        let blocks = n.div_ceil(BLOCK);
        let first = self.limits.first_local(n as u32);
        let mut t = Track {
            tokens: prompt[..n].to_vec(),
            global: vec![NONE; blocks],
            local: vec![NONE; blocks],
            ..Track::default()
        };
        // 場所を空ける間に消えないよう、共有する分を先に押さえる
        let full = have.map_or(0, |h| h.len() / BLOCK).min(n / BLOCK);
        for i in 0..full {
            let h = have.expect("it has blocks");
            t.global[i] = h.global[i];
            self.global.retain(h.global[i]);
            if i >= first {
                t.local[i] = h.local[i];
                self.local.retain(h.local[i]);
            }
        }
        let r = self.load_blocks(d, at, first, &mut t, b);
        if let Err(e) = r.and_then(|()| self.fetch(&mut t, b)) {
            self.release(t);
            return Err(e);
        }
        Ok(t)
    }

    fn load_blocks(
        &mut self,
        d: &Disk,
        at: usize,
        first: usize,
        t: &mut Track,
        b: &mut dyn Backend,
    ) -> Result<()> {
        for (k, p) in [(Kind::Global, Part::Global), (Kind::Local, Part::Local)] {
            for i in 0..t.table(k).len() {
                if t.table(k)[i] != NONE || (k == Kind::Local && i < first) {
                    continue;
                }
                self.room(k, b)?;
                let to = self.pool(k).alloc().expect("just made room");
                t.table_mut(k)[i] = to;
                let desk = d.desk[p as usize];
                if desk != NONE {
                    d.store.read(at, p, i, b.saved(p, desk)?)?;
                    copy(b, k, desk, to)?;
                }
            }
        }
        if self.linear() {
            let last = t.global.len() - 1;
            let state = b.saved(Part::State, d.desk[2])?;
            d.store.read(at, Part::State, last, state)?;
        }
        Ok(())
    }

    /// `cached` が変わったので、ファイルに書くものを選び直す。
    fn changed(&mut self) {
        if let Some(d) = &mut self.disk {
            d.plan = None;
        }
    }

    fn pool(&mut self, k: Kind) -> &mut Pool {
        match k {
            Kind::Global => &mut self.global,
            Kind::Local => &mut self.local,
        }
    }

    /// 長さ `n` まで進める系列が、最も多いときに使うブロックの数(グローバル、ローカル)。
    pub fn need(&self, n: usize) -> (u32, u32) {
        let (g, l) = (n.div_ceil(BLOCK) as u32, &self.limits);
        // 1 度に進める分のブロックと、端数の 1 つも要る
        let once = l.max_read.max(l.max_batch).div_ceil(KV_BLOCK);
        (g, g.min(l.window.div_ceil(KV_BLOCK) + once + 1))
    }

    /// ブロックの総数(グローバル、ローカル)。
    pub fn capacity(&self) -> (u32, u32) {
        (self.limits.global_blocks, self.limits.local_blocks)
    }

    /// グローバル層のブロックのうち、いま VRAM にある数。
    pub fn open_blocks(&self) -> u32 {
        self.global.open
    }

    /// VRAM が増えたので、`n` 個まで使う。
    pub fn unfold(&mut self, n: u32) {
        let p = &mut self.global;
        // 若い番号から使えば、後で畳むときに移すものが少ない
        p.free.splice(0..0, (p.open..n).rev());
        p.open = p.open.max(n);
    }

    /// RAM に移してよいブロックの数と、そのうちもうメモリを確保してある数(グローバル層、ローカル層)。
    pub fn saved_room(&self) -> ([u32; 2], [u32; 2]) {
        let (g, l) = (&self.global, &self.local);
        ([g.kept, l.kept], [g.warm, l.warm])
    }

    /// RAM に移してよいブロックの数を変える。もうメモリを確保してあるものは減らせない。
    pub fn save_up_to(&mut self, n: [u32; 2]) {
        self.global.keep(n[0]);
        self.local.keep(n[1]);
        // 確保できなくて諦めていても、もう 1 度試す
        self.full = false;
    }

    /// 過去の系列だけが使う VRAM のブロックのうち、RAM に移す場所がない数。
    pub fn stuck(&self) -> u32 {
        let spare = if self.full {
            0
        } else {
            self.global.spare.len()
        };
        let idle = self.idle().iter().filter(|&&x| x).count();
        idle.saturating_sub(spare) as u32
    }

    /// グローバル層の VRAM のブロックごとに、過去の系列だけが使っているか。
    fn idle(&self) -> Vec<bool> {
        let p = &self.global;
        let mut seen = vec![0; p.vram as usize];
        for c in &self.cached {
            for &x in c.track.global.iter().filter(|&&x| x < p.vram) {
                seen[x as usize] += 1;
            }
        }
        let own = seen.iter().zip(&p.refs);
        own.map(|(&n, &r)| n > 0 && n == r).collect()
    }

    /// 使うブロックを番号 `[0, n)` に寄せ、残りの VRAM を返せるようにする。入りきらない過去の系列は、古い順に RAM へ
    /// 移す。`active` は、進行中のすべての系列。
    ///
    /// RAM にも入りきらないときは、`drop` なら古いものから捨て、そうでなければ何もせずに `false` を返す。
    pub fn fold<'a>(
        &mut self,
        n: u32,
        active: impl Iterator<Item = &'a mut Track>,
        drop: bool,
        b: &mut dyn Backend,
    ) -> Result<bool> {
        if n >= self.global.open {
            return Ok(true);
        }
        let over = self.global.used().saturating_sub(n as usize);
        let idle = self.idle().iter().filter(|&&x| x).count();
        if over > idle || (!drop && over > self.global.spare.len()) {
            return Ok(false);
        }
        while self.global.used() > n as usize {
            // 短い系列も、VRAM が足りないわけではないので捨てない
            if !self.stow(Kind::Global, 0, b)
                && !(drop && !self.full && self.evict(Kind::Global, b))
            {
                return Ok(false);
            }
        }
        // 若い番号の空きへ移す
        let p = &mut self.global;
        let mut low: Vec<u32> = p.free.iter().copied().filter(|&x| x < n).collect();
        let mut to = vec![NONE; p.vram as usize];
        let mut pairs = Vec::new();
        for x in n..p.open {
            if p.refs[x as usize] > 0 {
                let y = low.pop().expect("counted above");
                to[x as usize] = y;
                pairs.push([x, y]);
            }
        }
        b.copy_blocks(&pairs, &[])?;
        for [x, y] in pairs {
            p.refs.swap(x as usize, y as usize);
        }
        p.free = low;
        p.open = n;
        let rename = |t: &mut Track| {
            for x in &mut t.global {
                if let Some(&y) = to.get(*x as usize)
                    && y != NONE
                {
                    *x = y;
                }
            }
        };
        self.cached.iter_mut().for_each(|c| rename(&mut c.track));
        active.for_each(rename);
        self.changed();
        Ok(true)
    }

    /// 線形 Attention の状態を扱うか。
    pub fn linear(&self) -> bool {
        self.limits.states > 0
    }

    /// 途中の長さから続けるためのブロックを残すか。RAM に移せなければ、すぐに捨てることになる。
    fn pins(&self) -> bool {
        !self.linear() && self.limits.window > 0 && self.local.kept > 0
    }

    /// 途中の長さから続けられるか。
    pub fn resumable(&self) -> bool {
        !self.linear() || self.limits.saved_states > 0
    }

    fn reusable(&self, t: &Track, n: usize) -> bool {
        if self.linear() && n != t.len() {
            return false;
        }
        // ローカル層がなければ、その表のブロックは中身を持たない
        if self.limits.window == 0 {
            return true;
        }
        let first = self.limits.first_local(n as u32);
        (first..n.div_ceil(BLOCK)).all(|i| t.local[i] != NONE)
    }

    /// 入力 `prompt` の先頭のうち、`t` から使い回せる長さ。最後の 1 トークンは必ず計算する。
    fn shared(&self, t: &Track, prompt: &[u32]) -> usize {
        let n = common(&t.tokens, &prompt[..prompt.len().saturating_sub(1)]);
        if self.reusable(t, n) { n } else { 0 }
    }

    /// 使い回せる最も長い先頭部分の長さ。
    pub fn lookup<'a>(&'a self, prompt: &[u32], active: impl Iterator<Item = &'a Track>) -> usize {
        let cached = self.cached.iter().map(|c| &c.track);
        let held = cached.chain(active).map(|t| self.shared(t, prompt));
        let disk = self.disk.as_ref().and_then(|d| d.store.best(prompt));
        held.chain(disk.map(|x| x.1)).max().unwrap_or(0)
    }

    /// 新しい系列を始める。残っている系列や進行中の系列と同じ書き出しは、計算せずに引き継ぐ。
    pub fn open<'a>(
        &mut self,
        prompt: &[u32],
        active: impl Iterator<Item = &'a Track>,
        b: &mut dyn Backend,
    ) -> Result<Track> {
        self.clock += 1;
        let cached = self.cached.iter().enumerate();
        let all = cached.map(|(i, c)| (&c.track, Some(i)));
        let all = all.chain(active.map(|t| (t, None)));
        let all: Vec<_> = all.map(|(t, at)| (self.shared(t, prompt), t, at)).collect();
        // ほかの入力と分かれる長さは、今後も使われやすい
        let split = all.iter().map(|x| common(&x.1.tokens, prompt)).max();
        let split = split.unwrap_or(0);
        let marks = [split, prompt.len().saturating_sub(TAIL)];
        let found = all.into_iter().max_by_key(|x| x.0).filter(|x| x.0 > 0);
        let mut from = found.map_or(NONE, |f| f.1.state);
        let found = found.map(|(n, from, at)| {
            let full = n / BLOCK;
            let t = Track {
                tokens: prompt[..n].to_vec(),
                global: from.global[..full].to_vec(),
                local: from.local[..full].to_vec(),
                ..Track::default()
            };
            // 書きかけのブロックは共有できないので、写す
            let part = (n % BLOCK > 0).then(|| (from.global[full], from.local[full]));
            (t, part, from.len() == n, at)
        });
        let ready = found.as_ref().map_or(0, |f| f.0.len());
        let have = found.as_ref().map(|f| &f.0);
        let loaded = self.restore(prompt, ready, have, b);
        let mut t = match found {
            _ if loaded.is_some() => {
                from = self.disk.as_ref().map_or(NONE, |d| d.desk[2]);
                loaded.expect("just checked")
            }
            Some((t, part, whole, at)) => {
                if let Some(i) = at {
                    self.cached[i].used = self.clock;
                }
                self.share(t, part, whole, b)?
            }
            None => Track::default(),
        };
        if t.is_empty() {
            from = NONE;
        }
        if self.pins() && !prompt.is_empty() {
            // 同じ会話の途中を残したものは、まとめて新しくする
            for c in &mut self.cached {
                if prompt.starts_with(&c.track.tokens) {
                    c.used = self.clock;
                }
            }
            let window = self.limits.window as usize;
            t.every = (self.limits.context as usize / PINS)
                .max(4 * window)
                .next_multiple_of(BLOCK);
            for (n, split) in [(split, true), (marks[1], false)] {
                if n > t.len() && n >= BLOCK && n < prompt.len() {
                    t.pins.push((n, split));
                }
            }
        }
        if self.linear() {
            let state = self.states.alloc();
            t.state = state.unwrap_or(NONE);
            let ready = match state {
                Some(s) => b.copy_states(&[[from, s]]),
                None => Err(Error::Engine(
                    pick("not enough room for states", "状態の領域が足りません").into(),
                )),
            };
            if let Err(e) = ready {
                self.release(t);
                return Err(e);
            }
            for m in marks {
                if m >= t.len() + WORTH && m < prompt.len() {
                    self.mark(&mut t, m);
                }
            }
        }
        Ok(t)
    }

    /// ファイルにある系列のほうが、手元で使い回せる長さ `ready` より十分に長ければ、読み戻す。
    fn restore(
        &mut self,
        prompt: &[u32],
        ready: usize,
        have: Option<&Track>,
        b: &mut dyn Backend,
    ) -> Option<Track> {
        let mut d = self.disk.take()?;
        d.plan = None;
        d.store.touch(prompt);
        let mut t = None;
        let best = |d: &Disk| {
            let all = d.store.best(prompt);
            all.filter(|x| x.1 >= ready + WORTH_READING)
        };
        if let Some((_, n)) = best(&d) {
            self.rescue_all(&mut d, n, b);
        }
        while let Some((at, n)) = best(&d) {
            match self.load(&d, (at, n), prompt, have, b) {
                Ok(x) => {
                    t = Some(x);
                    break;
                }
                // 壊れているか、消された。使わずに計算する
                Err(_) => d.store.remove(at),
            }
        }
        self.disk = Some(d);
        if let Some(t) = &t
            && !self.linear()
        {
            self.pin(t, t.len(), false);
        }
        t
    }

    /// ほかの系列のブロックを並べた `t` を、使えるようにする。`part` は書きかけのブロック、`whole` は、
    /// 元の系列の全体を引き継ぐか。
    fn share(
        &mut self,
        mut t: Track,
        part: Option<(u32, u32)>,
        whole: bool,
        b: &mut dyn Backend,
    ) -> Result<Track> {
        let (n, full) = (t.len(), t.global.len());
        t.global.iter().for_each(|&b| self.global.retain(b));
        t.local.iter().for_each(|&b| self.local.retain(b));
        self.trim_to(&mut t, full * BLOCK);
        let mut ready = Ok(());
        if let Some((g, l)) = part {
            // 場所を空ける間に、元のブロックが消えないようにする
            self.global.retain(g);
            self.local.retain(l);
            let room = self.grow(&mut t, n, b).is_ok();
            if room {
                let local = [[l, t.local[full]]];
                let local = if l == NONE { &[][..] } else { &local };
                ready = b.copy_blocks(&[[g, t.global[full]]], local);
            }
            self.global.release(g);
            self.local.release(l);
            // コンテキスト長に近い系列では、写す間に要る 1 つ分の場所がないことがある
            if !room && (self.linear() || !self.reusable(&t, full * BLOCK)) {
                self.release(t);
                return Ok(Track::default());
            }
            if !room {
                t.tokens.truncate(full * BLOCK);
            }
        }
        self.trim(&mut t);
        let n = t.len();
        if let Err(e) = ready.and_then(|()| self.fetch(&mut t, b)) {
            self.release(t);
            return Err(e);
        }
        if !whole && !self.linear() {
            self.pin(&t, n / BLOCK * BLOCK, false);
        }
        Ok(t)
    }

    /// 長さ `n` から続けるのに要るブロックを、`t` とは別に持っておく。`t` が先へ進んでローカル層のブロックを
    /// 返しても、同じ書き出しの入力は `n` から始められる。
    fn pin(&mut self, t: &Track, n: usize, split: bool) {
        if n == 0 || !self.reusable(t, n) {
            return;
        }
        let known = |c: &&mut Cached| c.track.len() == n && c.track.tokens == t.tokens[..n];
        if let Some(c) = self.cached.iter_mut().find(known) {
            c.split |= split;
            return;
        }
        // 書きかけのブロックも共有する。元の系列が書くのは、`n` より後だけ
        let blocks = n.div_ceil(BLOCK);
        let mut p = Track {
            tokens: t.tokens[..n].to_vec(),
            global: t.global[..blocks].to_vec(),
            local: t.local[..blocks].to_vec(),
            ..Track::default()
        };
        p.global.iter().for_each(|&b| self.global.retain(b));
        p.local.iter().for_each(|&b| self.local.retain(b));
        // 少し手前で分かれても使えるようにする
        self.trim_to(&mut p, n.saturating_sub(TAIL));
        self.cached.push(Cached {
            track: p,
            used: self.clock,
            split,
        });
    }

    /// 長さ `n` まで書けるよう、ブロックを割り当てる。足りなければ、過去の系列のブロックを、古い順に RAM へ
    /// 移すか捨てる。
    pub fn grow(&mut self, t: &mut Track, n: usize, b: &mut dyn Backend) -> Result<()> {
        while t.global.len() < n.div_ceil(BLOCK) {
            self.room(Kind::Global, b)?;
            self.room(Kind::Local, b)?;
            t.global.extend(self.global.alloc());
            t.local.extend(self.local.alloc());
        }
        Ok(())
    }

    /// VRAM の空きを、1 つは作る。
    fn room(&mut self, k: Kind, b: &mut dyn Backend) -> Result<()> {
        while self.pool(k).free.is_empty() {
            if !self.stow(k, self.short, b) && !self.evict(k, b) {
                return Err(Error::Engine(
                    pick("not enough KV blocks", "KV のブロックが足りません").into(),
                ));
            }
        }
        Ok(())
    }

    /// 過去の系列だけが持つブロックのうち、最も長く使っていないものを RAM へ移す。`short` より短い系列のものなら、
    /// その系列を捨てる。どちらもできなければ `false`。
    fn stow(&mut self, k: Kind, short: usize, b: &mut dyn Backend) -> bool {
        let pool = match k {
            Kind::Global => &self.global,
            Kind::Local => &self.local,
        };
        if self.full || pool.refs.len() == pool.vram as usize {
            return false;
        }
        // ブロックごとの、最後に使った時刻と、過去の系列からの参照の数
        let mut seen = vec![(0, 0); pool.vram as usize];
        for c in &self.cached {
            for &x in c.track.table(k).iter().filter(|&&x| x < pool.vram) {
                let s: &mut (u64, u32) = &mut seen[x as usize];
                *s = (s.0.max(c.used), s.1 + 1);
            }
        }
        let own = |c: &Cached| {
            let mut all = c.track.table(k).iter().rev().copied();
            all.find(|&x| x < pool.vram && seen[x as usize] == (c.used, pool.refs[x as usize]))
        };
        let all = self.cached.iter().enumerate();
        let found = all.filter_map(|(i, c)| Some((c.used, i, own(c)?))).min();
        let Some((_, i, from)) = found else {
            return false;
        };
        if self.cached[i].track.len() < short {
            let c = self.cached.swap_remove(i);
            self.release(c.track);
            return true;
        }
        let Some(to) = self.pool(k).take_ram() else {
            return false;
        };
        if copy(b, k, from, to).is_err() {
            self.pool(k).spare.push(to);
            self.full = true;
            return false;
        }
        self.replace(k, from, to);
        true
    }

    /// `t` のブロックのうち、RAM にあるものを VRAM へ戻す。
    fn fetch(&mut self, t: &mut Track, b: &mut dyn Backend) -> Result<()> {
        for k in [Kind::Global, Kind::Local] {
            for i in 0..t.table(k).len() {
                let from = t.table(k)[i];
                if !self.pool(k).in_ram(from) {
                    continue;
                }
                self.room(k, b)?;
                let to = self.pool(k).free.pop().expect("just made room");
                if let Err(e) = copy(b, k, from, to) {
                    self.pool(k).free.push(to);
                    return Err(e);
                }
                self.replace(k, from, to);
                t.table_mut(k)[i] = to;
            }
        }
        Ok(())
    }

    /// 過去の系列が持つブロック `from` を、中身を写した `to` に置き換える。
    fn replace(&mut self, k: Kind, from: u32, to: u32) {
        self.pool(k).moved(from, to);
        for c in &mut self.cached {
            let mut all = c.track.table_mut(k).iter_mut();
            if let Some(x) = all.find(|x| **x == from) {
                *x = to;
            }
        }
    }

    /// 過去の系列を 1 つ捨てる。ファイルに残していなければ、先に書く。長く使っていないものから、捨てれば `k` のブロックが空くものを選ぶ。
    fn evict(&mut self, k: Kind, b: &mut dyn Backend) -> bool {
        let pool = match k {
            Kind::Global => &self.global,
            Kind::Local => &self.local,
        };
        let frees = |c: &Cached| {
            let held = c.track.table(k).iter().filter(|&&x| x != NONE);
            held.filter(|&&x| pool.refs[x as usize] == 1).count()
        };
        let oldest = |all: &mut dyn Iterator<Item = &Cached>| all.map(|c| c.used).min();
        let Some(used) = oldest(&mut self.cached.iter().filter(|c| frees(c) > 0)) else {
            return self.evict_oldest(b);
        };
        // 時刻が同じものは、1 つの会話の途中を残したもの
        let mut same: Vec<usize> = (0..self.cached.len())
            .filter(|&i| self.cached[i].used == used)
            .collect();
        same.sort_by_key(|&i| self.cached[i].track.len());
        let of = |&i: &usize| {
            let c = &self.cached[i];
            (c.track.len(), c.split, frees(c) as f64)
        };
        let all: Vec<_> = same.iter().map(of).collect();
        let i = same[least(&all).expect("one of them frees a block")];
        self.rescue(i, b);
        let c = self.cached.swap_remove(i);
        self.release(c.track);
        true
    }

    /// 最も長く使っていない、過去の系列を捨てる。
    fn evict_oldest(&mut self, b: &mut dyn Backend) -> bool {
        let oldest = (0..self.cached.len()).min_by_key(|&i| self.cached[i].used);
        let Some(i) = oldest else { return false };
        self.rescue(i, b);
        let c = self.cached.swap_remove(i);
        self.release(c.track);
        true
    }

    /// 状態を残す RAM の領域を得る。空きがなければ、過去の系列を捨てる。
    fn slot(&mut self, b: &mut dyn Backend) -> Option<u32> {
        if self.limits.saved_states == 0 {
            return None;
        }
        loop {
            if let Some(s) = self.saved.alloc() {
                return Some(self.limits.states + s);
            }
            if !self.evict_oldest(b) {
                return None;
            }
        }
    }

    fn free_state(&mut self, s: u32) {
        match s.checked_sub(self.limits.states) {
            _ if s == NONE => {}
            Some(k) => self.saved.release(k),
            None => self.states.release(s),
        }
    }

    /// 長さ `n` までを、ほかの入力が使い回せるようにする。状態のあるモデルでは、通るときに残す。ないモデルでは、
    /// 進みすぎてローカル層のブロックを返さないよう、そこで 1 度止まる。
    pub fn mark(&self, t: &mut Track, n: usize) {
        if !self.linear() {
            t.stop = n;
        }
        if self.linear()
            && self.limits.saved_states > 0
            && n > t.len()
            && let Err(i) = t.marks.binary_search(&n)
        {
            t.marks.insert(i, n);
        }
    }

    /// 入力の続きを計算する長さ `n` を、状態を残す長さが 1 つだけ入り、止まる長さを越えないところまでに縮める。
    pub fn span(&self, t: &Track, n: usize) -> usize {
        let n = match t.join.and_then(|j| j.checked_sub(t.len())) {
            None | Some(0) => n,
            Some(left) => n.min(left),
        };
        let n = match t.stop.checked_sub(t.len()) {
            None | Some(0) => n,
            Some(left) => n.min(left),
        };
        match t.marks.get(1) {
            Some(&m) => n.min(m - 1 - t.len()),
            None => n,
        }
    }

    /// 続く `n` トークンを記録するときに、残しておく状態。記録した後に [`Kv::advance`] を呼ぶ。
    pub fn save(&mut self, t: &mut Track, n: usize, b: &mut dyn Backend) -> Option<Save> {
        if let Some((_, s)) = t.saving.take() {
            self.free_state(s);
        }
        let passed = t.marks.partition_point(|&m| m <= t.len() + n);
        let at = t.marks.drain(..passed).next_back()?;
        let to = self.slot(b)?;
        t.saving = Some((at, to));
        Some(Save {
            at: (at - t.len()) as u32,
            to,
        })
    }

    /// KV に書いたトークンを加え、範囲から外れたローカル層のブロックを返す。
    pub fn advance(&mut self, t: &mut Track, tokens: impl IntoIterator<Item = u32>) {
        let from = t.len();
        t.tokens.extend(tokens);
        debug_assert!(t.len() <= t.global.len() * BLOCK);
        // ローカル層のブロックは、まだ前の長さの分だけを返してある
        if let Some(n) = t.len().checked_div(t.every).map(|k| k * t.every)
            && n > from
        {
            self.pin(t, n, false);
        }
        while let Some(at) = t.pins.iter().position(|p| p.0 <= t.len()) {
            let (n, split) = t.pins.swap_remove(at);
            self.pin(t, n, split);
        }
        if let Some((n, state)) = t.saving.take() {
            // 書きかけのブロックも共有する。元の系列が書くのは、残した長さより後だけ
            let blocks = n.div_ceil(BLOCK);
            let mut p = Track {
                tokens: t.tokens[..n].to_vec(),
                global: t.global[..blocks].to_vec(),
                local: t.local[..blocks].to_vec(),
                state,
                ..Track::default()
            };
            p.global.iter().for_each(|&b| self.global.retain(b));
            p.local.iter().for_each(|&b| self.local.retain(b));
            self.trim(&mut p);
            self.clock += 1;
            self.cached.push(Cached {
                track: p,
                used: self.clock,
                split: false,
            });
        }
        self.trim(t);
    }

    fn trim(&mut self, t: &mut Track) {
        self.trim_to(t, t.len());
    }

    /// 長さ `n` から続けるのに使わない、ローカル層のブロックを返す。
    fn trim_to(&mut self, t: &mut Track, n: usize) {
        let first = self.limits.first_local(n as u32).min(t.local.len());
        for b in t.local[..first].iter_mut().rev() {
            if *b == NONE {
                break;
            }
            self.local.release(*b);
            *b = NONE;
        }
    }

    /// 先頭の `n` トークンを、ほかの入力も使いそうな書き出しとして、通るときに残す。
    pub fn anchor(&mut self, t: &mut Track, prompt: &[u32], n: usize) {
        if n < t.len().max(self.short) || n == t.len() || n >= prompt.len() {
            return;
        }
        if self.linear() {
            self.mark(t, n);
        } else if self.pins() {
            t.pins.push((n, true));
        }
    }

    /// `spans` の中だけが変わった古い系列の続きを、使い回す用意をする。変わったところを含むブロックまでを計算し
    /// 直したら、[`Kv::join`] でその後ろへつなぐ。
    ///
    /// つないだ後ろの KV は、変わる前の値を見て計算したものなので、すべて計算し直した場合とわずかに違う。違いが
    /// 小さいと測って確かめた範囲だけを渡すこと(docs/QUALITY.md)。
    pub fn plan_join(&mut self, t: &mut Track, prompt: &[u32], spans: &[Range<usize>]) {
        t.join = None;
        if self.linear() || spans.is_empty() {
            return;
        }
        // 次に変わったときは、ここから計算し直す
        for s in spans.iter().filter(|_| self.pins()) {
            if s.start >= BLOCK && s.start > t.len() && s.end < prompt.len() {
                t.pins.push((s.start, true));
            }
        }
        if let Some((from, join, _)) = self.joinable(prompt, spans, t.len()) {
            t.join = Some(join);
            if let From::Memory(i) = from {
                // つなぐまでの間に、捨てられにくくする
                let used = self.cached[i].used;
                let same = self.cached.iter_mut().filter(|c| c.used == used);
                same.for_each(|c| c.used = self.clock);
            }
        }
    }

    /// 長さ `from` まで計算した後につなぐ系列のうち、最も長いもの。つなぐ長さと、つないだ後の長さも返す。
    fn joinable(
        &self,
        prompt: &[u32],
        spans: &[Range<usize>],
        from: usize,
    ) -> Option<(From, usize, usize)> {
        let prompt = &prompt[..prompt.len().saturating_sub(1)];
        let l = self.limits;
        let held = self.cached.iter().enumerate().filter_map(|(i, c)| {
            let (join, n) = patched(&c.track.tokens, prompt, spans, from)?;
            self.reusable(&c.track, n)
                .then_some((From::Memory(i), join, n))
        });
        let held = held.max_by_key(|x| x.2);
        let disk = self.disk.iter().flat_map(|d| d.store.entries().iter());
        let disk = disk.enumerate().filter_map(|(i, e)| {
            let (join, n) = patched(&e.tokens, prompt, spans, from)?;
            e.reaches(n, l).then_some((From::Disk(i), join, n))
        });
        let disk = disk.max_by_key(|x| x.2);
        let ready = held.as_ref().map_or(0, |x| x.2 + WORTH_READING);
        let best = disk.filter(|x| x.2 >= ready).or(held)?;
        (best.2 >= best.1 + self.joining).then_some(best)
    }

    /// 決めた長さまで計算した `t` に、古い系列の続きをつなぐ。つないで増えた長さを返す。
    pub fn join(
        &mut self,
        t: &mut Track,
        prompt: &[u32],
        spans: &[Range<usize>],
        b: &mut dyn Backend,
    ) -> Result<usize> {
        if t.join != Some(t.len()) {
            return Ok(0);
        }
        t.join = None;
        // 用意してから捨てられていれば、ふつうに計算を続ける
        let Some((from, at, n)) = self.joinable(prompt, spans, t.len()) else {
            return Ok(0);
        };
        if at != t.len() {
            return Ok(0);
        }
        self.trim_to(t, n);
        let old = std::mem::take(t);
        let made = match from {
            From::Memory(i) => {
                let c = &self.cached[i].track;
                let (k, full) = (at / BLOCK, n / BLOCK);
                let both = |a: &[u32], c: &[u32]| [&a[..k], &c[k..full]].concat();
                let new = Track {
                    tokens: prompt[..n].to_vec(),
                    global: both(&old.global, &c.global),
                    local: both(&old.local, &c.local),
                    ..Track::default()
                };
                let part = (n % BLOCK > 0).then(|| (c.global[full], c.local[full]));
                self.share(new, part, false, b)
            }
            From::Disk(i) => {
                let d = self.disk.take().expect("it was found there");
                let made = self.load(&d, (i, n), prompt, Some(&old), b);
                self.disk = Some(d);
                match made {
                    Ok(t) => {
                        self.pin(&t, n, false);
                        Ok(t)
                    }
                    Err(_) => {
                        if let Some(d) = &mut self.disk {
                            d.store.remove(i);
                        }
                        Ok(Track::default())
                    }
                }
            }
        };
        let (every, pins, stop) = (old.every, old.pins.clone(), old.stop);
        self.release(old);
        // つなげなければ空になり、初めから計算し直す
        *t = made?;
        t.every = every;
        t.stop = stop;
        t.pins = pins.into_iter().filter(|p| p.0 > t.len()).collect();
        let gained = t.len().saturating_sub(at);
        self.changed();
        self.plan_join(t, prompt, spans);
        Ok(gained)
    }

    /// 系列を終える。`keep` なら、次の入力のために残す。
    pub fn close(&mut self, mut t: Track, keep: bool, b: &mut dyn Backend) -> Result<()> {
        self.clock += 1;
        self.changed();
        // まとめて読む計算をやめたときは、書き終えていないブロックを持っている
        for k in [Kind::Global, Kind::Local] {
            let blocks = t.len().div_ceil(BLOCK);
            let extra = t.table_mut(k).drain(blocks..).collect::<Vec<_>>();
            extra.into_iter().for_each(|x| self.pool(k).release(x));
        }
        t.pins.clear();
        t.join = None;
        if self.linear() {
            let same = |c: &&mut Cached| c.track.tokens == t.tokens;
            if let Some(c) = self.cached.iter_mut().find(same) {
                c.used = self.clock;
            } else if keep
                && t.len() >= WORTH
                && let Some(to) = self.slot(b)
            {
                let copied = b.copy_states(&[[t.state, to]]);
                self.free_state(std::mem::replace(&mut t.state, to));
                if copied.is_ok() {
                    t.marks.clear();
                    self.cached.push(Cached {
                        track: t,
                        used: self.clock,
                        split: false,
                    });
                    return Ok(());
                }
                self.release(t);
                return copied;
            }
            self.release(t);
        } else if keep && !t.is_empty() {
            // 新しい系列に含まれる古い系列は、持っていても役に立たない
            let cached = std::mem::take(&mut self.cached);
            let (drop, stay): (Vec<_>, Vec<_>) = cached.into_iter().partition(|c| {
                let old = &c.track;
                t.tokens.starts_with(&old.tokens) && self.reusable(&t, old.len())
            });
            self.cached = stay;
            drop.into_iter().for_each(|c| self.release(c.track));
            self.cached.push(Cached {
                track: t,
                used: self.clock,
                split: false,
            });
        } else {
            self.release(t);
        }
        Ok(())
    }

    fn release(&mut self, t: Track) {
        self.free_state(t.state);
        self.free_state(t.saving.map_or(NONE, |s| s.1));
        t.global.into_iter().for_each(|b| self.global.release(b));
        t.local.into_iter().for_each(|b| self.local.release(b));
    }

    /// 残してある過去の系列をすべて捨てる。ファイルに残した分は、そのままにする。
    pub fn clear(&mut self) {
        self.changed();
        for c in std::mem::take(&mut self.cached) {
            self.release(c.track);
        }
    }

    /// VRAM の、使用中のブロックの数(グローバル、ローカル)。過去の系列の分も含む。
    pub fn used(&self) -> (usize, usize) {
        (self.global.used(), self.local.used())
    }

    /// 参照の数が、実際に持っている系列と合うかを確かめる。
    #[cfg(test)]
    pub fn audit(&self, active: &[&Track]) {
        let all = || {
            self.cached
                .iter()
                .map(|c| &c.track)
                .chain(active.iter().copied())
        };
        let states = |t: &Track| [t.state, t.saving.map_or(NONE, |s| s.1)];
        let desk = self.disk.as_ref().map_or([NONE; 3], |d| d.desk);
        let held = all().flat_map(states).chain([desk[2]]);
        let mut held: Vec<u32> = held.filter(|&s| s != NONE).collect();
        held.sort_unstable();
        let used = |p: &Pool, base: u32| {
            let ids = (0..p.refs.len()).filter(|&i| p.refs[i] > 0);
            ids.map(|i| i as u32 + base).collect::<Vec<_>>()
        };
        let mut want = used(&self.states, 0);
        want.extend(used(&self.saved, self.limits.states));
        assert_eq!(held, want, "state slots");
        for (pool, desk, of) in [
            (
                &self.global,
                desk[0],
                (|t| &t.global) as fn(&Track) -> &Vec<u32>,
            ),
            (&self.local, desk[1], |t| &t.local),
        ] {
            let mut want = vec![0; pool.refs.len()];
            if desk != NONE {
                want[desk as usize] = 1;
            }
            all().for_each(|t| {
                let held = of(t).iter().filter(|&&b| b != NONE);
                held.for_each(|&b| want[b as usize] += 1);
            });
            assert_eq!(want, pool.refs, "reference counts");
            let mut free = [&pool.free[..], &pool.spare].concat();
            free.sort_unstable();
            free.dedup();
            assert_eq!(
                free.len(),
                pool.free.len() + pool.spare.len(),
                "freed twice"
            );
            assert!(pool.free.iter().all(|&b| b < pool.open));
            let closed = &pool.refs[pool.open as usize..pool.vram as usize];
            assert!(closed.iter().all(|&r| r == 0), "used without memory");
            assert!(pool.spare.iter().all(|&b| b >= pool.vram));
            let mut held = active.iter().flat_map(|t| of(t));
            assert!(held.all(|&b| b < pool.vram || b == NONE), "used in RAM");
            assert!(free.iter().all(|&b| pool.refs[b as usize] == 0));
            let zero = pool.refs.iter().filter(|&&r| r == 0).count();
            let unused = pool.refs.len() - (pool.vram + pool.kept) as usize;
            assert_eq!(zero, free.len() + closed.len() + unused, "leak");
            let fresh = pool.vram + pool.warm;
            let order = pool.spare.iter().skip_while(|&&b| b >= fresh);
            assert!(order.clone().all(|&b| b < fresh), "used out of order");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use densil_engine::{Commit, MockBackend, Step, Token};
    use proptest::prelude::*;
    use std::time::Duration;

    fn limits(blocks: u32, window: u32) -> Limits {
        Limits {
            vocab: 1000,
            context: 4096,
            max_batch: 64,
            max_read: 0,
            max_picks: 16,
            max_seqs: 8,
            global_blocks: blocks,
            open_blocks: blocks,
            local_blocks: blocks,
            window,
            saved_blocks: [0; 2],
            states: 0,
            saved_states: 0,
            draft: None,
        }
    }

    fn linear(blocks: u32, saved_states: u32) -> Limits {
        Limits {
            states: 4,
            saved_states,
            ..limits(blocks, 0)
        }
    }

    fn mock(l: Limits) -> MockBackend {
        MockBackend::new(
            l,
            Box::new(|h| h.len() as u32),
            Box::new(|_| Duration::ZERO),
        )
    }

    /// `prompt` の残りを計算する。壊れた KV を読むと、模擬実装がエラーを返す。
    fn fill(kv: &mut Kv, b: &mut MockBackend, t: &mut Track, prompt: &[u32]) {
        fill_loose(kv, b, t, prompt, &[]);
    }

    /// 途中でつなぐこともある。つないで増えた長さを返す。
    fn fill_loose(
        kv: &mut Kv,
        b: &mut MockBackend,
        t: &mut Track,
        prompt: &[u32],
        spans: &[Range<usize>],
    ) -> usize {
        let mut joined = 0;
        kv.plan_join(t, prompt, spans);
        while t.len() < prompt.len() {
            joined += kv.join(t, prompt, spans, b).unwrap();
            let n = kv.span(t, 64.min(prompt.len() - t.len()));
            let chunk = &prompt[t.len()..t.len() + n];
            let tokens: Vec<_> = (0..chunk.len() as u32)
                .map(|i| Token {
                    id: chunk[i as usize],
                    seq: 0,
                    parent: i.checked_sub(1).unwrap_or(NONE),
                })
                .collect();
            let s = Step {
                seqs: &[t.view()],
                tokens: &tokens,
                picks: &[],
                masks: 0,
                logits: false,
            };
            let k = b.submit(&s).unwrap();
            b.wait(k).unwrap();
            kv.grow(t, t.len() + chunk.len(), b).unwrap();
            let all: Vec<u32> = (0..chunk.len() as u32).collect();
            let save = kv.save(t, chunk.len(), b);
            let c = Commit {
                seq: t.view(),
                tokens: &all,
                save,
            };
            b.commit(k, &[c]).unwrap();
            kv.advance(t, chunk.iter().copied());
        }
        joined
    }

    #[test]
    fn a_changed_setting_does_not_lose_the_conversation() {
        // 指定は、長いシステムプロンプトの後ろの 1 トークンと、先頭近くの日付
        let spans = [5..7, 2100..2101];
        let talk = |date: u32, effort: u32, n: u32| {
            let mut p: Vec<u32> = (0..n).map(|i| i % 700).collect();
            p[5] = 900 + date;
            p[2100] = 950 + effort;
            p
        };
        for window in [0, 600] {
            let l = Limits {
                saved_blocks: [48; 2],
                ..limits(16, window)
            };
            let f = Folder::new();
            let (mut kv, mut b) = (Kv::new(l), mock(l));
            assert!(f.attach(&mut kv, &mut b, u64::MAX));
            let run = |kv: &mut Kv, b: &mut MockBackend, p: &[u32]| {
                let mut t = kv.open(p, [].into_iter(), b).unwrap();
                let n = t.len();
                let joined = fill_loose(kv, b, &mut t, p, &spans);
                kv.audit(&[&t]);
                kv.close(t, true, b).unwrap();
                kv.audit(&[]);
                (n, joined)
            };
            assert_eq!(run(&mut kv, &mut b, &talk(0, 0, 3700)), (0, 0));
            // 計算し直すのは、指定を含むブロックの残りと、増えた分だけ
            let (n, joined) = run(&mut kv, &mut b, &talk(0, 1, 3800));
            assert_eq!((n, joined), (2100, 3700 - 2304), "window {window}");
            // 元の指定に戻しても、前の続きから
            let (n, joined) = run(&mut kv, &mut b, &talk(0, 0, 3801));
            assert!(3801 - n - joined < 400, "{n} {joined}");
            // 起動し直して、日付と指定の両方が変わった
            keep(&mut kv, &mut b);
            drop(kv);
            let (mut kv, mut b) = (Kv::new(l), mock(l));
            assert!(f.attach(&mut kv, &mut b, u64::MAX));
            let (n, joined) = run(&mut kv, &mut b, &talk(1, 2, 3900));
            assert_eq!(n, 0);
            assert!(3900 - joined < 800, "window {window}: {joined}");
            // 範囲の外が変われば、つながない
            let mut other = talk(1, 3, 3900);
            other[2110] = 1;
            assert_eq!(run(&mut kv, &mut b, &other), (2100, 0));
        }
    }

    /// 試験の間だけの置き場所。
    struct Folder(std::path::PathBuf);

    impl Folder {
        fn new() -> Self {
            use std::sync::atomic::{AtomicU32, Ordering};
            static NEXT: AtomicU32 = AtomicU32::new(0);
            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            let name = format!("densil-kv-{}-{n}", std::process::id());
            Self(std::env::temp_dir().join(name))
        }
        fn attach(&self, kv: &mut Kv, b: &mut MockBackend, room: u64) -> bool {
            kv.attach(b, |s, l| Store::open(&self.0, room, s, l))
                .unwrap()
        }
        fn files(&self, kind: &str) -> Vec<std::path::PathBuf> {
            let all = std::fs::read_dir(&self.0)
                .unwrap()
                .map(|f| f.unwrap().path());
            all.filter(|p| p.extension().is_some_and(|e| e == kind))
                .collect()
        }
    }

    impl Drop for Folder {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// 入力を最後まで計算して終える。使い回した長さを返す。
    fn once(kv: &mut Kv, b: &mut MockBackend, p: &[u32]) -> usize {
        let mut t = kv.open(p, [].into_iter(), b).unwrap();
        let n = t.len();
        fill(kv, b, &mut t, p);
        kv.audit(&[&t]);
        kv.close(t, true, b).unwrap();
        n
    }

    /// 書くものがなくなるまで書く。
    fn keep(kv: &mut Kv, b: &mut MockBackend) {
        while kv.keep(b).unwrap() {}
        kv.audit(&[]);
    }

    #[test]
    fn a_restart_does_not_lose_the_conversation() {
        for (window, states) in [(0, 0), (600, 0), (0, 4), (600, 4)] {
            let f = Folder::new();
            let l = Limits {
                states,
                saved_states: states,
                saved_blocks: [16; 2],
                ..limits(16, window)
            };
            let a: Vec<u32> = (0..1500).map(|i| i % 900).collect();
            let mut next = a.clone();
            next.extend([5; 200]);
            {
                let (mut kv, mut b) = (Kv::new(l), mock(l));
                assert!(f.attach(&mut kv, &mut b, u64::MAX));
                assert_eq!(once(&mut kv, &mut b, &a), 0);
                keep(&mut kv, &mut b);
                let n = kv.stored();
                assert!(n > 0);
                // もう書いてあるものは、書き直さない
                once(&mut kv, &mut b, &a);
                keep(&mut kv, &mut b);
                assert_eq!(kv.stored(), n);
                // 同じ場所を、2 つ目は使わない
                let (mut kv, mut b) = (Kv::new(l), mock(l));
                assert!(!f.attach(&mut kv, &mut b, u64::MAX));
                kv.audit(&[]);
            }
            let (mut kv, mut b) = (Kv::new(l), mock(l));
            assert!(f.attach(&mut kv, &mut b, u64::MAX));
            assert_eq!(kv.lookup(&next, [].into_iter()), 1500);
            assert_eq!(once(&mut kv, &mut b, &next), 1500, "window {window}");
            // 途中で変わった入力も、手前から続けられる
            if states == 0 && window == 0 {
                let mut other = a[..1000].to_vec();
                other.extend([7; 90]);
                kv.clear();
                assert_eq!(once(&mut kv, &mut b, &other), 1000);
            }
        }
    }

    /// 前の発言が短く、2 つの続きが同じところから始まっていても、そこを残す。
    #[test]
    fn a_restart_keeps_the_point_that_two_replies_share() {
        let l = Limits {
            states: 4,
            saved_states: 8,
            saved_blocks: [32; 2],
            ..limits(32, 0)
        };
        let first: Vec<u32> = (0..1500).map(|i| i % 900).collect();
        let second = [&first[..1495], &[8; 12]].concat();
        let f = Folder::new();
        {
            let (mut kv, mut b) = (Kv::new(l), mock(l));
            assert!(f.attach(&mut kv, &mut b, u64::MAX));
            for (prompt, reused) in [(&first, 0), (&second, 1492)] {
                let mut t = kv.open(prompt, [].into_iter(), &mut b).unwrap();
                assert_eq!(t.len(), reused);
                let whole = [&prompt[..], &[9; 40]].concat();
                fill(&mut kv, &mut b, &mut t, &whole);
                kv.close(t, true, &mut b).unwrap();
            }
            keep(&mut kv, &mut b);
        }
        let (mut kv, mut b) = (Kv::new(l), mock(l));
        assert!(f.attach(&mut kv, &mut b, u64::MAX));
        assert_eq!(once(&mut kv, &mut b, &second), 1492);
    }

    #[test]
    fn a_damaged_file_is_computed_again() {
        let l = Limits {
            saved_blocks: [16; 2],
            ..limits(16, 600)
        };
        let a: Vec<u32> = (0..1500).map(|i| i % 900).collect();
        for damage in 0..3 {
            let f = Folder::new();
            let (mut kv, mut b) = (Kv::new(l), mock(l));
            assert!(f.attach(&mut kv, &mut b, u64::MAX));
            once(&mut kv, &mut b, &a);
            keep(&mut kv, &mut b);
            drop(kv);
            let path = &f.files(if damage == 2 { "kv" } else { "g" })[0];
            let mut data = std::fs::read(path).unwrap();
            match damage {
                0 => std::fs::remove_file(path).unwrap(),
                _ => {
                    data[20] ^= 1;
                    std::fs::write(path, data).unwrap();
                }
            }
            let (mut kv, mut b) = (Kv::new(l), mock(l));
            assert!(f.attach(&mut kv, &mut b, u64::MAX));
            let n = once(&mut kv, &mut b, &a);
            assert!(n < 1499, "{damage}: {n}");
            // 書き直せば、また使える
            keep(&mut kv, &mut b);
            kv.clear();
            assert_eq!(once(&mut kv, &mut b, &a), 1499);
        }
    }

    #[test]
    fn files_stay_within_the_limit_and_keep_the_newest() {
        let l = Limits {
            saved_blocks: [16; 2],
            ..limits(16, 600)
        };
        let f = Folder::new();
        let (mut kv, mut b) = (Kv::new(l), mock(l));
        // 会話 1 つは、グローバル層 6 個とローカル層 3 個ほど
        let room = 25 * 8 * u64::from(KV_BLOCK);
        assert!(f.attach(&mut kv, &mut b, room));
        let talk = |k: u32| (0..1500).map(|i| (i % 90) + 100 * k).collect::<Vec<u32>>();
        for k in 0..8 {
            once(&mut kv, &mut b, &talk(k));
            keep(&mut kv, &mut b);
            assert!(kv.stored() <= room);
        }
        // 鍵の材料と、1 つ分の認証の印を除く
        let size = |k| {
            f.files(k)
                .iter()
                .map(|p| p.metadata().unwrap().len() - 32 - 16)
                .sum::<u64>()
        };
        assert_eq!(size("g") + size("l"), kv.stored());
        kv.clear();
        assert_eq!(kv.lookup(&talk(7), [].into_iter()), 1499);
        assert_eq!(kv.lookup(&talk(0), [].into_iter()), 0);
    }

    #[test]
    fn shares_full_blocks_and_copies_the_partial_one() {
        let l = limits(12, 600);
        let (mut kv, mut b) = (Kv::new(l), mock(l));
        let a: Vec<u32> = (0..700).collect();
        let mut x = kv.open(&a, [].into_iter(), &mut b).unwrap();
        assert!(x.is_empty());
        fill(&mut kv, &mut b, &mut x, &a);
        assert_eq!(kv.used(), (3, 3));
        // 進行中の系列とも共有する。300 = 1 ブロック + 44
        let mut p = a[..300].to_vec();
        p.extend([999; 100]);
        let mut y = kv.open(&p, [&x].into_iter(), &mut b).unwrap();
        assert_eq!((y.len(), kv.used()), (300, (4, 4)));
        fill(&mut kv, &mut b, &mut y, &p);
        kv.audit(&[&x, &y]);
        // 同じ入力でも、最後の 1 トークンは計算する
        kv.close(x, true, &mut b).unwrap();
        assert_eq!(kv.lookup(&a, [&y].into_iter()), 699);
        kv.close(y, false, &mut b).unwrap();
        kv.audit(&[]);
        kv.clear();
        assert_eq!(kv.used(), (0, 0));
    }

    #[test]
    fn the_shared_part_survives_after_the_first_user_moves_on() {
        let l = limits(40, 300);
        let (mut kv, mut b) = (Kv::new(l), mock(l));
        let system: Vec<u32> = (0..520).collect();
        let with = |tag: u32, n: usize| {
            let mut p = system.clone();
            p.extend(vec![tag; n]);
            p
        };
        let mut x = kv.open(&with(1, 9), [].into_iter(), &mut b).unwrap();
        fill(&mut kv, &mut b, &mut x, &with(1, 9));
        let mut y = kv.open(&with(2, 9), [&x].into_iter(), &mut b).unwrap();
        assert_eq!(y.len(), 520);
        // どちらも共通部分のローカル層を手放す
        fill(&mut kv, &mut b, &mut x, &with(1, 1000));
        fill(&mut kv, &mut b, &mut y, &with(2, 1000));
        assert_eq!(x.view().local[0], NONE);
        let mut z = kv.open(&with(3, 50), [&x, &y].into_iter(), &mut b).unwrap();
        assert_eq!(z.len(), 512, "分かれ目までのいっぱいのブロックが残る");
        fill(&mut kv, &mut b, &mut z, &with(3, 50));
        kv.audit(&[&x, &y, &z]);
    }

    /// 状態は途中の長さに戻せない。残した長さからだけ続けられる。
    #[test]
    fn states_are_saved_where_the_next_prompt_is_likely_to_split() {
        let l = linear(64, 8);
        let (mut kv, mut b) = (Kv::new(l), mock(l));
        let run = |kv: &mut Kv, b: &mut MockBackend, prompt: &[u32], reply: &[u32]| {
            let mut t = kv.open(prompt, [].into_iter(), b).unwrap();
            let reused = t.len();
            fill(kv, b, &mut t, prompt);
            fill(kv, b, &mut t, &[prompt, reply].concat());
            kv.close(t, true, b).unwrap();
            kv.audit(&[]);
            reused
        };
        let first: Vec<u32> = (0..300).collect();
        assert_eq!(run(&mut kv, &mut b, &first, &[7; 50]), 0);
        // 応答をそのまま含む続き
        let next = [&first[..], &[7; 50], &[8; 40]].concat();
        assert_eq!(run(&mut kv, &mut b, &next, &[]), 350);
        // 応答の始まりから書き換わった続き
        let next = [&first[..295], &[9; 60]].concat();
        assert_eq!(run(&mut kv, &mut b, &next, &[]), 292);
        // 初めて分かれた長さは、次から使い回せる
        let other = |tag: u32| [&first[..200], &[tag; 100][..]].concat();
        assert_eq!(run(&mut kv, &mut b, &other(500), &[]), 0);
        assert_eq!(run(&mut kv, &mut b, &other(501), &[]), 200);
        kv.clear();
        kv.audit(&[]);
        assert_eq!(kv.used(), (0, 0));
    }

    #[test]
    fn old_sequences_make_room() {
        let l = limits(4, 0);
        let (mut kv, mut b) = (Kv::new(l), mock(l));
        for i in 0..5u32 {
            let p = vec![i; 400];
            let mut t = kv.open(&p, [].into_iter(), &mut b).unwrap();
            fill(&mut kv, &mut b, &mut t, &p);
            kv.close(t, true, &mut b).unwrap();
            kv.audit(&[]);
        }
        assert_eq!(kv.lookup(&[4; 400], [].into_iter()), 399);
        assert_eq!(kv.lookup(&[2; 400], [].into_iter()), 0);
        let mut t = Track::default();
        assert!(
            kv.grow(&mut t, 5 * BLOCK, &mut b).is_err(),
            "全部捨てても足りない"
        );
        kv.close(t, false, &mut b).unwrap();
        assert_eq!(kv.used(), (0, 0));
    }

    /// VRAM にはローカル層のブロックが 1 系列分しかない。
    fn tiered(saved: [u32; 2]) -> Limits {
        Limits {
            context: 16384,
            max_read: 512,
            local_blocks: 11,
            saved_blocks: saved,
            ..limits(64, 2048)
        }
    }

    /// `prompt` と `reply` を計算して残す。使い回した長さを返す。
    fn chat(kv: &mut Kv, b: &mut MockBackend, prompt: &[u32], reply: &[u32]) -> usize {
        let mut t = kv.open(prompt, [].into_iter(), b).unwrap();
        let reused = t.len();
        fill(kv, b, &mut t, prompt);
        fill(kv, b, &mut t, &[prompt, reply].concat());
        kv.audit(&[&t]);
        kv.close(t, true, b).unwrap();
        kv.audit(&[]);
        reused
    }

    fn part(tag: u32, n: usize) -> Vec<u32> {
        (0..n as u32).map(|i| tag * 30 + i % 30).collect()
    }

    /// 途中に短い別のリクエストが入っても、会話の続きは計算し直さない。
    #[test]
    fn an_interruption_does_not_lose_the_conversation() {
        for (saved, want) in [([0; 2], 0), ([64, 108], 6100)] {
            let l = tiered(saved);
            let (mut kv, mut b) = (Kv::new(l), mock(l));
            let first = part(1, 6000);
            assert_eq!(chat(&mut kv, &mut b, &first, &part(2, 100)), 0);
            for i in 0..3 {
                assert_eq!(chat(&mut kv, &mut b, &part(3 + i, 900), &[7; 300]), 0);
            }
            let next = [first, part(2, 100), part(8, 50)].concat();
            assert_eq!(chat(&mut kv, &mut b, &next, &[]), want);
        }
        // グローバル層も足りなくなるほど長いとき
        let l = tiered([64, 108]);
        let (mut kv, mut b) = (Kv::new(l), mock(l));
        let first = part(1, 9000);
        chat(&mut kv, &mut b, &first, &[]);
        chat(&mut kv, &mut b, &part(2, 12000), &[]);
        assert_eq!(chat(&mut kv, &mut b, &first, &[]), 8999);
    }

    /// 先へ進んだ後でも、途中で分かれた入力は、その手前から続けられる。
    /// RAM に移す場所がなくても、捨てる前にファイルへ書くので、会話は失われない。
    #[test]
    fn without_room_in_ram_conversations_go_to_disk() {
        for l in [tiered([1, 1]), linear(64, 2)] {
            let f = Folder::new();
            let l = Limits {
                context: 16384,
                saved_blocks: [1; 2],
                ..l
            };
            let (mut kv, mut b) = (Kv::new(l), mock(l));
            assert!(f.attach(&mut kv, &mut b, u64::MAX));
            let (mut x, mut y) = (part(1, 5000), part(2, 4000));
            chat(&mut kv, &mut b, &x, &[]);
            for i in 0..3 {
                // 短いリクエストが入る
                chat(&mut kv, &mut b, &part(10 + i, 1100), &[]);
                // 長い会話が 2 つ、交互に続く
                for t in [&mut x, &mut y] {
                    let before = t.len();
                    t.extend(part(20 + i, 300));
                    let n = chat(&mut kv, &mut b, t, &[]);
                    assert!(
                        n + 600 > before || (i == 0 && before == 4000),
                        "{n} of {before}"
                    );
                }
            }
            kv.audit(&[]);
        }
    }

    /// 起動した後に RAM が空けば、途中からでも、会話を残せるようになる。
    #[test]
    fn room_that_appears_later_is_used() {
        let l = tiered([64, 108]);
        let (mut kv, mut b) = (Kv::new(l), mock(l));
        kv.save_up_to([0; 2]);
        let long = part(1, 6000);
        for room in [0, 30] {
            kv.save_up_to([room; 2]);
            chat(&mut kv, &mut b, &long, &[]);
            chat(&mut kv, &mut b, &part(2, 900), &[]);
            let n = chat(&mut kv, &mut b, &long, &[]);
            assert_eq!(n, if room == 0 { 0 } else { 5999 });
        }
        // 使った分は、減らしても残る
        let warm = kv.saved_room().1;
        kv.save_up_to([0; 2]);
        assert_eq!(kv.saved_room(), (warm, warm));
        assert!(warm[1] > 0);
        kv.audit(&[]);
    }

    #[test]
    fn prompts_that_split_in_the_middle_resume_near_the_split() {
        let l = tiered([64, 108]);
        let (mut kv, mut b) = (Kv::new(l), mock(l));
        let system = part(1, 9000);
        let first = [&system[..], &part(2, 3000)].concat();
        chat(&mut kv, &mut b, &first, &part(3, 2000));
        // 長い応答を書き換えた続き。応答の始まりの少し前から続ける
        let next = [&first[..], &part(4, 400)].concat();
        assert_eq!(chat(&mut kv, &mut b, &next, &[]), first.len() - TAIL);
        // 初めて分かれたときは、決まった間隔で残したところから
        let other = |tag: u32| [&system[..], &part(tag, 4000)].concat();
        assert_eq!(chat(&mut kv, &mut b, &other(5), &[]), 8192);
        // 分かれた長さは、次から使い回せる
        assert_eq!(chat(&mut kv, &mut b, &other(6), &[]), system.len());
        assert!(kv.cached.len() < 12, "{}", kv.cached.len());
    }

    /// RAM が足りなければ、会話の途中を間引いて、始めのほうと終わりを残す。
    #[test]
    fn a_long_conversation_keeps_the_start_and_the_end() {
        let l = tiered([64, 40]);
        let (mut kv, mut b) = (Kv::new(l), mock(l));
        let system = part(1, 3000);
        chat(
            &mut kv,
            &mut b,
            &[&system[..], &part(2, 3000)].concat(),
            &[],
        );
        let mut all = [&system[..], &part(3, 3000)].concat();
        chat(&mut kv, &mut b, &all, &[]);
        for i in 0..12 {
            let before = all.len();
            all.extend(part(10 + i, 700));
            assert_eq!(chat(&mut kv, &mut b, &all, &[]), before);
        }
        let other = [&system[..], &part(4, 3000)].concat();
        assert_eq!(chat(&mut kv, &mut b, &other, &[]), system.len());
        assert_eq!(kv.lookup(&all, [].into_iter()), all.len() - 1);
    }

    /// ローカル層がなければ、どの長さからでも続けられる。
    #[test]
    fn without_local_layers_any_prefix_is_reused() {
        let l = limits(16, 0);
        let (mut kv, mut b) = (Kv::new(l), mock(l));
        let all = part(1, 2000);
        chat(&mut kv, &mut b, &all, &[]);
        for n in [1024, 1500, 300] {
            let other = [&all[..n], &part(2, 100)].concat();
            assert_eq!(chat(&mut kv, &mut b, &other, &[]), n);
        }
    }

    /// 写す間の 1 つ分の場所がなくても、いっぱいのブロックは使い回す。
    #[test]
    fn a_full_context_can_still_be_reused() {
        // 状態と、範囲から外れたローカル層のブロックは、手前の長さには使えない
        for (l, want) in [(limits(4, 0), 768), (limits(4, 300), 0), (linear(4, 4), 0)] {
            let (mut kv, mut b) = (Kv::new(l), mock(l));
            let mut all = part(1, 1000);
            chat(&mut kv, &mut b, &all, &[]);
            all.extend([999; 10]);
            assert_eq!(chat(&mut kv, &mut b, &all, &[]), want);
        }
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(48))]
        /// 開始、進行、終了をどの順に繰り返しても、漏れ、二重使用、内容の取り違えがない。
        #[test]
        fn random_use_never_leaks(
            window in prop::sample::select(vec![0u32, 100, 700]),
            saved in prop::sample::select(vec![None, Some(0u32), Some(1), Some(3)]),
            ram in prop::array::uniform2(prop::sample::select(vec![0u32, 1, 7, 40])),
            room in prop::sample::select(vec![None, Some(60_000u64), Some(u64::MAX)]),
            short in prop::sample::select(vec![0usize, 300]),
            ops in prop::collection::vec((0u8..8, 0u32..3, 1usize..700, 0usize..4), 1..40),
        ) {
            let f = Folder::new();
            let l = Limits { window, saved_blocks: ram, ..saved.map_or(limits(24, 0), |s| linear(24, s)) };
            let (mut kv, mut b) = (Kv::new(l), mock(l));
            (kv.short, kv.joining) = (short, 1);
            if let Some(room) = room {
                f.attach(&mut kv, &mut b, room);
            }
            let mut live: Vec<Track> = Vec::new();
            for (op, family, n, at) in ops {
                let reserved: u32 = live.iter().map(|t| kv.need(t.len() + 700).0).sum();
                if op < 3 {
                    b.set_kv_blocks(24).unwrap();
                    kv.unfold(24);
                }
                match op {
                    6 => {
                        // 進行中の系列が使う分は、いつも残る
                        let to = 1 + (n % 24) as u32;
                        let before = kv.cached.len();
                        if kv.fold(to, live.iter_mut(), at % 2 == 0, &mut b).unwrap() {
                            let held: std::collections::HashSet<u32> = live.iter().flat_map(|t| t.global.clone()).collect();
                            prop_assert!(held.len() <= to as usize && held.iter().all(|&x| x < to));
                            b.set_kv_blocks(kv.open_blocks()).unwrap();
                        }
                        // 短い系列でも、捨ててよいと言われなければ減らない
                        prop_assert!(at % 2 == 0 || kv.cached.len() == before);
                    }
                    0 | 1 if live.len() < 4 && reserved + kv.need(1400).0 <= 24 => {
                        // 同じ family の入力は、書き出しを共有する
                        let mut p: Vec<u32> = (0..n as u32).map(|i| family * 300 + i % 300).collect();
                        if n > 300 {
                            p[270] = 990 + at as u32;
                        }
                        p.extend([op.into(), at as u32]);
                        let mut t = kv.open(&p, live.iter(), &mut b).unwrap();
                        fill_loose(&mut kv, &mut b, &mut t, &p, std::slice::from_ref(&(270..271)));
                        live.push(t);
                    }
                    2 if !live.is_empty() => {
                        let i = at % live.len();
                        let mut t = live.swap_remove(i);
                        let mut p = t.tokens().to_vec();
                        p.extend(vec![family; n % 300]);
                        if p.len() <= 1400 {
                            fill(&mut kv, &mut b, &mut t, &p);
                        }
                        live.push(t);
                    }
                    3 if !live.is_empty() => {
                        let t = live.swap_remove(at % live.len());
                        kv.close(t, n % 2 == 0, &mut b).unwrap();
                    }
                    // 空いている RAM が変わる。使ったことのある分は残る
                    7 => {
                        let warm = kv.saved_room().1;
                        let n = [n as u32 % 41, (n / 7) as u32 % 41];
                        kv.save_up_to(n);
                        let most = l.saved_blocks;
                        let want = [0, 1].map(|k| n[k].clamp(warm[k], most[k]));
                        prop_assert_eq!(kv.saved_room(), (want, warm));
                    }
                    // 途中までだけ書くこともある
                    4 => (0..n % 40).for_each(|_| assert!(kv.keep(&mut b).is_ok())),
                    5 if live.is_empty() && n % 3 == 0 => {
                        drop(kv);
                        (kv, b) = (Kv::new(l), mock(l));
                        (kv.short, kv.joining) = (short, 1);
                        if let Some(room) = room {
                            f.attach(&mut kv, &mut b, room);
                        }
                    }
                    _ => {}
                }
                kv.audit(&live.iter().collect::<Vec<_>>());
            }
            live.into_iter().for_each(|t| kv.close(t, false, &mut b).unwrap());
            kv.clear();
            kv.detach();
            kv.audit(&[]);
            prop_assert_eq!(kv.used(), (0, 0));
        }
    }
}
