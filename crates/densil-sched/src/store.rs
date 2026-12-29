//! 終わった系列の KV を、ファイルに残す。起動し直した後や、RAM からもあふれた後に、計算し直さずに続けられる。
//!
//! ブロックを 1 つずつ別のファイルにし、名前には、そのブロックの終わりまでのトークン列のハッシュを使う。同じ書き出しの
//! 会話は同じファイルを共有し、会話が伸びても、いっぱいになったブロックを書き直さない。ブロックの一覧に当たる目次は、
//! ブロックをすべて書いた後に書くので、途中で止められても、壊れた系列は残らない。
//!
//! 会話の中身が分かるものなので、すべて暗号化する([`crate::seal`])。

use crate::seal::{Seal, damaged, sealed};
use densil_core::{Error, Result, pick};
use densil_engine::{KV_BLOCK, Limits, Part};
use std::collections::{HashMap, HashSet};
use std::fs::{File, TryLockError};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

const BLOCK: usize = KV_BLOCK as usize;
const MAGIC: [u8; 8] = *b"DNSLKV01";
/// 使わないまま、この日数がたったものは捨てる。
const KEEP: Duration = Duration::from_secs(14 * 86400);
const PARTS: [Part; 3] = [Part::Global, Part::Local, Part::State];

/// トークン列のハッシュ。
type Name = blake3::Hash;

/// 残してある系列。
pub struct Entry {
    pub tokens: Vec<u32>,
    /// ローカル層のブロックがある、最初の番号。
    pub first: usize,
    /// ほかの入力と分かれた長さか。
    pub split: bool,
    /// 最後に使った時刻。同じ会話のものは同じ値にそろえる。
    pub used: SystemTime,
    /// ブロックごとの名前。最後のものは、系列の名前にも使う。
    names: Vec<Name>,
}

impl Entry {
    /// 長さ `n` から続けられるか。
    pub fn reaches(&self, n: usize, l: Limits) -> bool {
        (l.states == 0 || n == self.tokens.len())
            && (l.window == 0 || l.first_local(n as u32) >= self.first)
    }
}

pub struct Store {
    dir: PathBuf,
    /// 同じ場所を、2 つのプロセスが同時に使わないようにする。
    _lock: File,
    seal: Seal,
    /// 1 つのブロックと状態の大きさ。0 なら、そのモデルにはない。
    sizes: [u64; 3],
    limits: Limits,
    /// 使ってよいバイト数。
    room: u64,
    bytes: u64,
    entries: Vec<Entry>,
    /// ファイルごとの、使っている系列の数。
    files: HashMap<(Part, Name), u32>,
}

/// トークン列を区切ったブロックごとの名前。それより前のトークンもすべて含めて決まる。
fn names(tokens: &[u32], seal: &Seal) -> Vec<Name> {
    let mut last = [0; blake3::OUT_LEN];
    let next = |c: &[u32]| {
        let mut b = last.to_vec();
        c.iter().for_each(|t| b.extend(t.to_le_bytes()));
        let n = seal.name(&b);
        last = *n.as_bytes();
        n
    };
    tokens.chunks(BLOCK).map(next).collect()
}

/// 系列の途中を残したもののうち、なくても前後から続けやすいものを選ぶ。`all` は長さの順の
/// (長さ、ほかの入力と分かれた長さか、捨てて空く量)。空く量が 0 のものは選ばない。
///
/// 会話は終わりに近いところで分かれやすいので、終わりから遠いほど粗く残す。
pub fn least(all: &[(usize, bool, f64)]) -> Option<usize> {
    let last = all.last()?.0;
    let cost = |at: usize| {
        let (n, split, frees) = all[at];
        let before = if at == 0 { 0 } else { all[at - 1].0 };
        let after = all.get(at + 1).map_or(last + last - before, |a| a.0);
        let weight = if split { 4.0 } else { 1.0 };
        weight * (after - before) as f64 / (last - n + 4096) as f64 / frees
    };
    let some = (0..all.len()).filter(|&at| all[at].2 > 0.0);
    some.min_by(|&a, &b| cost(a).total_cmp(&cost(b)))
}

fn io(e: std::io::Error) -> Error {
    Error::io(pick("saved KV cache", "保存した KV キャッシュ"), e)
}

fn suffix(p: Part) -> &'static str {
    match p {
        Part::Global => "g",
        Part::Local => "l",
        Part::State => "s",
    }
}

/// 目次を読む。
fn read_entry(path: &Path, seal: &Seal) -> Option<Entry> {
    let b = seal.read_all(path).ok()?;
    let (head, tokens) = b.split_at_checked(16)?;
    if head[..8] != MAGIC {
        return None;
    }
    let word = |b: &[u8; 4]| u32::from_le_bytes(*b);
    let head = head.as_chunks::<4>().0;
    let tokens: Vec<u32> = tokens.as_chunks::<4>().0.iter().map(word).collect();
    Some(Entry {
        first: word(&head[2]) as usize,
        split: word(&head[3]) != 0,
        used: std::fs::metadata(path).and_then(|m| m.modified()).ok()?,
        names: names(&tokens, seal),
        tokens,
    })
}

impl Store {
    /// `dir` に残してあるものを開く。使うのは `room` バイトまで。別のプロセスが使っていれば `None`。
    /// `sizes` は、グローバル層のブロック、ローカル層のブロック、状態の大きさ。
    pub fn open(dir: &Path, room: u64, sizes: [u64; 3], limits: Limits) -> Result<Option<Self>> {
        std::fs::create_dir_all(dir).map_err(io)?;
        let lock = File::create(dir.join("lock")).map_err(io)?;
        match lock.try_lock() {
            Ok(()) => {}
            Err(TryLockError::WouldBlock) => return Ok(None),
            Err(TryLockError::Error(e)) => return Err(io(e)),
        }
        let mut s = Self {
            dir: dir.to_owned(),
            _lock: lock,
            seal: Seal::open(dir)?,
            sizes,
            limits,
            room,
            bytes: 0,
            entries: Vec::new(),
            files: HashMap::new(),
        };
        let mut found = HashMap::new();
        for f in std::fs::read_dir(dir).map_err(io)? {
            let f = f.map_err(io)?;
            found.insert(f.path(), f.metadata().map_err(io)?.len());
        }
        let now = SystemTime::now();
        for path in found.keys() {
            if path.extension().is_none_or(|e| e != "kv") {
                continue;
            }
            let Some(e) = read_entry(path, &s.seal) else {
                continue;
            };
            let old = now.duration_since(e.used).is_ok_and(|d| d > KEEP);
            let has =
                |(p, n): &(Part, Name)| found.get(&s.path(*p, n)) == Some(&sealed(s.size(*p)));
            if !old && !e.tokens.is_empty() && s.parts(&e).iter().all(has) {
                s.adopt(e);
            }
        }
        // 目次から使われていないファイルは、書いている途中で止められたときのもの
        let mut known: HashSet<PathBuf> = s.files.keys().map(|(p, n)| s.path(*p, n)).collect();
        known.extend(s.entries.iter().map(|e| s.index(e)));
        for path in found.keys().filter(|p| !known.contains(*p)) {
            let ours = |e: &std::ffi::OsStr| ["kv", "g", "l", "s", "part"].iter().any(|x| e == *x);
            if path.extension().is_some_and(ours) {
                let _ = std::fs::remove_file(path);
            }
        }
        s.shrink(None);
        Ok(Some(s))
    }

    fn size(&self, p: Part) -> u64 {
        self.sizes[p as usize]
    }
    fn path(&self, p: Part, n: &Name) -> PathBuf {
        self.dir
            .join(format!("{}.{}", &n.to_hex()[..40], suffix(p)))
    }
    fn index(&self, e: &Entry) -> PathBuf {
        let n = e.names.last().expect("never empty");
        self.dir.join(format!("{}.kv", &n.to_hex()[..40]))
    }

    /// ブロックごとの名前。
    pub fn names(&self, tokens: &[u32]) -> Vec<Name> {
        names(tokens, &self.seal)
    }

    pub fn entries(&self) -> &[Entry] {
        &self.entries
    }
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// 系列が使うファイル。
    fn parts(&self, e: &Entry) -> Vec<(Part, Name)> {
        self.list(&e.names, e.first)
            .map(|(p, i)| (p, e.names[i]))
            .collect()
    }

    /// 系列が使う、中身の種類とブロックの番号。
    fn list(&self, names: &[Name], first: usize) -> impl Iterator<Item = (Part, usize)> + use<> {
        let (n, sizes) = (names.len(), self.sizes);
        let from = move |p| match p {
            Part::Global => 0,
            Part::Local => first,
            Part::State => n.saturating_sub(1),
        };
        let some = PARTS.into_iter().filter(move |p| sizes[*p as usize] > 0);
        some.flat_map(move |p| (from(p)..n).map(move |i| (p, i)))
    }

    fn adopt(&mut self, e: Entry) {
        for f in self.parts(&e) {
            // 新しく書いたものは、書いたときに数えてある
            let refs = self.files.entry(f).or_insert_with(|| {
                self.bytes += self.sizes[f.0 as usize];
                0
            });
            *refs += 1;
        }
        self.entries.push(e);
    }

    /// 系列を捨て、ほかに使うもののないファイルを消す。
    pub fn remove(&mut self, at: usize) {
        let e = self.entries.swap_remove(at);
        // 目次を先に消す
        let _ = std::fs::remove_file(self.index(&e));
        for f in self.parts(&e) {
            let refs = self.files.get_mut(&f).expect("counted");
            *refs -= 1;
            if *refs == 0 {
                self.files.remove(&f);
                self.bytes -= self.size(f.0);
                let _ = std::fs::remove_file(self.path(f.0, &f.1));
            }
        }
    }

    /// 使い回せる部分が最も長い系列と、その長さ。最後の 1 トークンは必ず計算する。
    pub fn best(&self, prompt: &[u32]) -> Option<(usize, usize)> {
        let prompt = &prompt[..prompt.len().saturating_sub(1)];
        let all = self.entries.iter().enumerate().map(|(i, e)| {
            let n = crate::kv::common(&e.tokens, prompt);
            (i, if e.reaches(n, self.limits) { n } else { 0 })
        });
        all.max_by_key(|x| x.1).filter(|x| x.1 > 0)
    }

    /// `tokens` と同じ会話のものを、使ったばかりとする。
    pub fn touch(&mut self, tokens: &[u32]) {
        let now = SystemTime::now();
        for i in 0..self.entries.len() {
            if tokens.starts_with(&self.entries[i].tokens) {
                self.entries[i].used = now;
                // 起動し直した後の、捨てる順にだけ使う
                let f = File::options()
                    .write(true)
                    .open(self.index(&self.entries[i]));
                let _ = f.and_then(|f| f.set_modified(now));
            }
        }
    }

    /// 系列を残すのに、まだ書いていないものを 1 つ返す。
    pub fn missing(&self, names: &[Name], first: usize) -> Option<(Part, usize)> {
        self.list(names, first)
            .find(|&(p, i)| !self.files.contains_key(&(p, names[i])))
    }

    /// 系列をもう残してあるか。
    pub fn has(&self, names: &[Name], first: usize) -> bool {
        let same = |e: &&Entry| e.names.last() == names.last();
        self.entries
            .iter()
            .find(same)
            .is_some_and(|e| e.first <= first)
    }

    /// 1 つ書く。[`Store::finish`] を呼ぶまでは、どの系列のものでもない。
    pub fn put(&mut self, p: Part, name: Name, data: &[u8]) -> Result<()> {
        if data.len() as u64 != self.size(p) {
            return Err(damaged());
        }
        self.seal.write(&self.path(p, &name), data)?;
        self.files.insert((p, name), 0);
        self.bytes += data.len() as u64;
        Ok(())
    }

    /// ファイルがそろった系列の目次を書く。これに含まれる古い系列と、入りきらない分は捨てる。
    pub fn finish(
        &mut self,
        tokens: &[u32],
        names: Vec<Name>,
        first: usize,
        split: bool,
    ) -> Result<()> {
        let mut b = MAGIC.to_vec();
        let head = [first as u32, u32::from(split)];
        head.iter()
            .chain(tokens)
            .for_each(|x| b.extend(x.to_le_bytes()));
        let e = Entry {
            tokens: tokens.to_vec(),
            first,
            split,
            used: SystemTime::now(),
            names,
        };
        self.seal.write(&self.index(&e), &b)?;
        let l = self.limits;
        for i in (0..self.entries.len()).rev() {
            let old = &self.entries[i].tokens;
            if old != tokens && tokens.starts_with(old) && e.reaches(old.len(), l) {
                self.remove(i);
            }
        }
        // 前より多くのブロックを残した、同じ系列。目次は書き換えたので、数だけを直す
        if let Some(i) = self.entries.iter().position(|o| o.tokens == tokens) {
            let old = self.entries.swap_remove(i);
            self.adopt(e);
            for f in self.parts(&old) {
                *self.files.get_mut(&f).expect("counted") -= 1;
            }
        } else {
            self.adopt(e);
        }
        self.touch(tokens);
        self.shrink(Some(tokens));
        Ok(())
    }

    /// 書いたものの、目次を書く前にやめた分を消す。
    pub fn tidy(&mut self) {
        let unused = self.files.extract_if(|_, refs| *refs == 0);
        for (p, n) in unused.map(|x| x.0).collect::<Vec<_>>() {
            self.bytes -= self.size(p);
            let _ = std::fs::remove_file(self.path(p, &n));
        }
    }

    /// 決めた大きさに収まるまで、長く使っていない会話から捨てる。`keep` は残す。
    fn shrink(&mut self, keep: Option<&[u32]>) {
        while self.bytes > self.room {
            let kept = |e: &Entry| keep == Some(&e.tokens[..]);
            let Some(used) = self
                .entries
                .iter()
                .filter(|e| !kept(e))
                .map(|e| e.used)
                .min()
            else {
                break;
            };
            let mut same: Vec<usize> = (0..self.entries.len())
                .filter(|&i| self.entries[i].used == used)
                .collect();
            same.sort_by_key(|&i| self.entries[i].tokens.len());
            let of = |&i: &usize| {
                let e = &self.entries[i];
                let own = self.parts(e).into_iter().filter(|f| self.files[f] == 1);
                let frees: u64 = own.map(|f| self.size(f.0)).sum();
                let frees = if kept(e) { 0.0 } else { frees.max(1) as f64 };
                (e.tokens.len(), e.split, frees)
            };
            let all: Vec<_> = same.iter().map(of).collect();
            let Some(at) = least(&all) else { break };
            self.remove(same[at]);
        }
    }

    /// 系列 `at` の `i` 番目のものを読む。壊れていればエラー。
    pub fn read(&self, at: usize, p: Part, i: usize, out: &mut [u8]) -> Result<()> {
        if out.len() as u64 != self.size(p) {
            return Err(damaged());
        }
        let path = self.path(p, &self.entries[at].names[i]);
        self.seal.read(&path, out)
    }
}

/// `root` にある、別のモデルや前の版の分のうち、長く使っていないものを消す。
pub fn sweep(root: &Path, mine: &Path) {
    let newest = |dir: &Path| {
        let all = std::fs::read_dir(dir).ok()?.flatten();
        all.filter_map(|f| f.metadata().ok()?.modified().ok()).max()
    };
    for dir in std::fs::read_dir(root).into_iter().flatten().flatten() {
        let dir = dir.path();
        // 自分で作った場所だけを扱う
        if dir == mine || !dir.join("lock").is_file() {
            continue;
        }
        let age = newest(&dir).and_then(|t| SystemTime::now().duration_since(t).ok());
        let free = |f: File| f.try_lock().is_ok();
        if age.is_some_and(|a| a > KEEP) && File::open(dir.join("lock")).is_ok_and(free) {
            let _ = std::fs::remove_dir_all(&dir);
        }
    }
}
