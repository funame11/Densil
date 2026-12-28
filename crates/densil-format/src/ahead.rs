//! いくつものテンソルを、続けて先に読む。
//!
//! 読む、確かめる、使う、を重ねて進めるので、読み込みの時間は、最も遅い段だけでほぼ決まる。

use crate::dnst::{Entry, matches, read_at};
use densil_core::{Error, Result};
use std::fs::File;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::sync::{Arc, Mutex, PoisonError};

/// 1 度に読む量。NVMe の SSD は、大きく読むほど速い。
const STEP: usize = 16 << 20;
/// 読むスレッドの数。読み終えた分を写す間も、次を読み続ける。
const THREADS: usize = 4;
/// OS のキャッシュを通さずに読むときの、位置と長さの単位。
const SECTOR: usize = 4096;

/// 読むファイル。
pub(crate) struct Input {
    /// OS のキャッシュを通さない。
    direct: Option<File>,
    file: File,
}

impl Input {
    /// `direct` でも、使えない場所にあるファイルは、ふつうに読む。
    pub(crate) fn open(path: &Path, direct: bool) -> Result<Self> {
        let file = File::open(path).map_err(|e| Error::io(path.display(), e))?;
        let direct = if direct { open_direct(path) } else { None };
        Ok(Self { direct, file })
    }

    /// `at` から `out` を埋める。`room` は、どこかの `SECTOR` 境界から `STEP + SECTOR` バイト使える。
    fn read(&self, out: &mut [u8], at: u64, room: &mut [u8]) -> std::io::Result<()> {
        let skip = (at % SECTOR as u64) as usize;
        if let Some(f) = &self.direct
            && let Ok(()) = {
                let whole = &mut room[..(skip + out.len()).next_multiple_of(SECTOR)];
                read_some(f, whole, at - skip as u64, skip + out.len())
            }
        {
            out.copy_from_slice(&room[skip..skip + out.len()]);
            return Ok(());
        }
        read_at(&self.file, out, at)
    }
}

/// ファイルの終わりでは `b` を埋めきれないので、`need` バイトあればよい。
fn read_some(f: &File, b: &mut [u8], at: u64, need: usize) -> std::io::Result<()> {
    #[cfg(windows)]
    let n = std::os::windows::fs::FileExt::seek_read(f, b, at)?;
    #[cfg(unix)]
    let n = std::os::unix::fs::FileExt::read_at(f, b, at)?;
    match n >= need {
        true => Ok(()),
        false => Err(std::io::ErrorKind::UnexpectedEof.into()),
    }
}

#[cfg(windows)]
fn open_direct(path: &Path) -> Option<File> {
    use std::os::windows::fs::OpenOptionsExt;
    const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;
    let mut o = std::fs::OpenOptions::new();
    o.read(true).custom_flags(FILE_FLAG_NO_BUFFERING);
    o.open(path).ok()
}

#[cfg(not(windows))]
fn open_direct(_: &Path) -> Option<File> {
    None
}

/// 読んでいる途中のテンソル。
struct Job<'a> {
    entry: &'a Entry,
    input: &'a Input,
    at: *const u8,
    left: AtomicUsize,
    failed: Mutex<Option<std::io::Error>>,
    done: SyncSender<Outcome>,
}

// SAFETY: `at` は、すべてのかけらを読み終えた後に、最後の 1 スレッドだけが読む。
unsafe impl Send for Job<'_> {}
// SAFETY: 同上。
unsafe impl Sync for Job<'_> {}

pub(crate) enum Outcome {
    Good,
    /// チェックサムが違う。
    Wrong,
    Failed(std::io::Error),
}

struct Piece<'a> {
    job: Arc<Job<'a>>,
    out: &'a mut [u8],
    at: u64,
}

impl Piece<'_> {
    fn run(self, room: &mut [u8]) {
        let Self { job, out, at } = self;
        if let Err(e) = job.input.read(out, at, room) {
            *job.failed.lock().unwrap_or_else(PoisonError::into_inner) = Some(e);
        }
        if job.left.fetch_sub(1, Ordering::AcqRel) > 1 {
            return;
        }
        let failed = job
            .failed
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        let outcome = match failed {
            Some(e) => Outcome::Failed(e),
            None => {
                // SAFETY: かけらはすべて書き終わり、`out` への参照はもう使われない。
                // 領域は、`push` が借りた 'a の間は有効。
                let all =
                    unsafe { std::slice::from_raw_parts(job.at, job.entry.blob.len as usize) };
                match matches(&job.entry.blob, all) {
                    true => Outcome::Good,
                    false => Outcome::Wrong,
                }
            }
        };
        // 受け取る側が先にやめていれば、捨てる
        let _ = job.done.send(outcome);
    }
}

/// 読み終わるのを待つための札。
pub(crate) struct Waiting(Receiver<Outcome>);

impl Waiting {
    pub(crate) fn wait(self) -> Outcome {
        let gone = || Outcome::Failed(std::io::Error::other("a reading thread stopped"));
        self.0.recv().unwrap_or_else(|_| gone())
    }
}

pub(crate) struct Queue<'a>(mpsc::Sender<Piece<'a>>);

impl<'a> Queue<'a> {
    /// `spans`(位置と長さ)を順につなげて `out` へ読み始める。長さの合計は `out` と同じにする。
    pub(crate) fn push(
        &self,
        input: &'a Input,
        entry: &'a Entry,
        spans: &[(u64, usize)],
        out: &'a mut [u8],
    ) -> Waiting {
        let (done, wait) = mpsc::sync_channel(1);
        let count = spans.iter().map(|&(_, n)| n.div_ceil(STEP)).sum();
        if count == 0 {
            let _ = done.send(Outcome::Good);
            return Waiting(wait);
        }
        let job = Arc::new(Job {
            entry,
            input,
            at: out.as_ptr(),
            left: AtomicUsize::new(count),
            failed: Mutex::new(None),
            done,
        });
        let mut rest = out;
        for &(at, n) in spans {
            let (part, after) = rest.split_at_mut(n);
            rest = after;
            for (i, out) in part.chunks_mut(STEP).enumerate() {
                let at = at + (i * STEP) as u64;
                let job = job.clone();
                let _ = self.0.send(Piece { job, out, at });
            }
        }
        Waiting(wait)
    }
}

/// `f` が動いている間、`Queue` に入れたものを順に読む。`f` が戻った後、残りを読み終えてから戻る。
pub(crate) fn run<'a, T>(f: impl FnOnce(Queue<'a>) -> T) -> T {
    let (send, receive) = mpsc::channel::<Piece<'a>>();
    let receive = Mutex::new(receive);
    std::thread::scope(|s| {
        for _ in 0..THREADS {
            s.spawn(|| {
                let mut room = vec![0u8; STEP + 2 * SECTOR];
                let from = room.as_ptr().align_offset(SECTOR);
                loop {
                    let next = receive
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .recv();
                    let Ok(piece) = next else { return };
                    piece.run(&mut room[from..]);
                }
            });
        }
        f(Queue(send))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dnst::Blob;
    use densil_core::Encoding;

    fn entry(len: usize, blake3: String) -> Entry {
        Entry {
            name: "t".into(),
            encoding: Encoding::F32,
            first_row: 0,
            rows: 1,
            cols: 1,
            factor: None,
            blob: Blob {
                offset: 0,
                len: len as u64,
                blake3,
            },
            from: Vec::new(),
        }
    }

    /// 半端な位置から、1 度に読む量をまたいで、離れた場所をつなげて読める。
    #[test]
    fn joins_pieces_from_any_offset() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("f");
        let mut x = 1u32;
        let all: Vec<u8> = std::iter::repeat_with(|| {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (x >> 24) as u8
        })
        .take(2 * STEP + 12_345)
        .collect();
        std::fs::write(&path, &all).unwrap();
        let end = all.len();
        // 最後は、ファイルの終わりまで
        let lists: [&[(u64, usize)]; 4] = [
            &[(0, end)],
            &[(33, STEP + 7), (4096, 1), (STEP as u64 + 5, STEP)],
            &[(end as u64 - 1, 1)],
            &[],
        ];
        for direct in [false, true] {
            let input = Input::open(&path, direct).unwrap();
            for spans in lists {
                let want: Vec<u8> = spans
                    .iter()
                    .flat_map(|&(at, n)| &all[at as usize..at as usize + n])
                    .copied()
                    .collect();
                let good = entry(want.len(), blake3::hash(&want).to_hex().to_string());
                let bad = entry(want.len(), blake3::hash(b"x").to_hex().to_string());
                let (mut a, mut b) = (vec![0; want.len()], vec![0; want.len()]);
                let (one, two) = run(|q| {
                    let one = q.push(&input, &good, spans, &mut a);
                    let two = q.push(&input, &bad, spans, &mut b);
                    (one.wait(), two.wait())
                });
                assert!(matches!(one, Outcome::Good) && a == want, "{spans:?}");
                assert!(matches!(two, Outcome::Wrong) || want.is_empty());
            }
            // ファイルの終わりを越えたら、失敗を伝える
            let mut out = vec![0; 10];
            let e = entry(10, String::new());
            let got = run(|q| q.push(&input, &e, &[(end as u64 - 5, 10)], &mut out).wait());
            assert!(matches!(got, Outcome::Failed(_)));
        }
    }
}
