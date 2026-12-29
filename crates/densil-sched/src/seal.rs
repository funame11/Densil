//! ディスクに残すファイルの暗号化。
//!
//! 中身は AES-256-GCM で暗号化する。壊れたものや書き換えられたものは、読むときに分かる。塊ごとに別のスレッドで
//! 計算し、残すブロック(十数 MB)でも、読み書きそのものより短い時間で済むようにする。
//!
//! 鍵は置き場所ごとに作り、同じ場所のファイルに残す。Windows では、その鍵を DPAPI で暗号化するので、同じ PC の
//! 同じ利用者しか取り出せない。ほかの OS では、本人だけが読めるファイルにする。

use aes_gcm::aead::inout::InOutBuf;
use aes_gcm::aead::{AeadInOut, KeyInit};
use aes_gcm::{Aes256Gcm, Nonce, Tag};
use densil_core::{Error, Result, pick};
use rayon::prelude::*;
use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;

/// 1 度に暗号化する大きさ。
const CHUNK: usize = 1 << 18;
/// 書くときに、1 度に用意する大きさ。
const ONCE: usize = 32 * CHUNK;
const SALT: usize = 32;
const TAG: usize = 16;

/// ファイルの読み書きに使う鍵。
pub struct Seal {
    data: [u8; 32],
    names: [u8; 32],
}

fn io(e: std::io::Error) -> Error {
    Error::io(pick("saved KV cache", "保存した KV キャッシュ"), e)
}

pub fn damaged() -> Error {
    Error::invalid(pick(
        "a saved KV cache file is damaged",
        "保存した KV キャッシュのファイルが壊れています",
    ))
}

/// `n` バイトを暗号化したファイルの大きさ。
pub fn sealed(n: u64) -> u64 {
    SALT as u64 + n + n.div_ceil(CHUNK as u64) * TAG as u64
}

fn random() -> Result<[u8; 32]> {
    let mut b = [0; 32];
    getrandom::fill(&mut b).map_err(|e| io(e.into()))?;
    Ok(b)
}

/// 途中で止められても中途半端なファイルが残らないよう、別の名前で書いてから置き換える。
fn replace(path: &Path, fill: impl FnOnce(&mut File) -> std::io::Result<()>) -> Result<()> {
    let part = path.with_extension("part");
    let done = create(&part)
        .and_then(|mut f| fill(&mut f))
        .and_then(|()| std::fs::rename(&part, path));
    done.map_err(|e| {
        let _ = std::fs::remove_file(&part);
        io(e)
    })
}

/// 本人だけが読めるファイルを作る。Windows では、利用者のフォルダーの設定を引き継ぐ。
fn create(path: &Path) -> std::io::Result<File> {
    let mut o = File::options();
    o.write(true).create(true).truncate(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut o, 0o600);
    o.open(path)
}

impl Seal {
    /// `dir` の鍵を取り出す。なければ、または別の PC や利用者のもので取り出せなければ、新しく作る。そのときは、
    /// 前のファイルは読めなくなる。
    pub fn open(dir: &Path) -> Result<Self> {
        let path = dir.join("key");
        let old = std::fs::read(&path).ok().and_then(|b| os::unprotect(&b));
        let master: [u8; 32] = match old.and_then(|b| b.try_into().ok()) {
            Some(k) => k,
            None => {
                let k = random()?;
                let kept = os::protect(&k)?;
                replace(&path, |f| f.write_all(&kept))?;
                k
            }
        };
        Ok(Self {
            data: blake3::derive_key("densil 2026-12 saved kv cache: contents", &master),
            names: blake3::derive_key("densil 2026-12 saved kv cache: file names", &master),
        })
    }

    /// ファイルの名前に使うハッシュ。鍵がなければ、元の文章が合っているかも確かめられない。
    pub fn name(&self, b: &[u8]) -> blake3::Hash {
        blake3::keyed_hash(&self.names, b)
    }

    /// ファイルごとに別の鍵を使うので、塊の番号をそのままナンスにできる。
    fn cipher(&self, salt: &[u8; SALT]) -> Aes256Gcm {
        let key = blake3::keyed_hash(&self.data, salt);
        Aes256Gcm::new(key.as_bytes().into())
    }

    /// `data` を暗号化して書く。
    pub fn write(&self, path: &Path, data: &[u8]) -> Result<()> {
        let salt = random()?;
        let (cipher, about) = (self.cipher(&salt), about(path, data.len()));
        let mut buf = vec![0; data.len().min(ONCE)];
        let mut tags = Vec::with_capacity(data.len().div_ceil(CHUNK) * TAG);
        replace(path, |f| {
            f.write_all(&salt)?;
            for (k, part) in data.chunks(ONCE).enumerate() {
                let out = &mut buf[..part.len()];
                let pieces = part.par_chunks(CHUNK).zip(out.par_chunks_mut(CHUNK));
                let made: Vec<Tag> = pieces
                    .enumerate()
                    .map(|(i, (from, to))| {
                        let b = InOutBuf::new(from, to).expect("same length");
                        let n = nonce(k * (ONCE / CHUNK) + i);
                        let tag = cipher.encrypt_inout_detached(&n, &about, b);
                        tag.expect("a chunk is far below the limit")
                    })
                    .collect();
                made.iter().for_each(|t| tags.extend_from_slice(t));
                f.write_all(out)?;
            }
            f.write_all(&tags)
        })
    }

    /// `out` の大きさのものを読む。書いたときと同じ名前の、同じ中身でなければエラー。そのときの `out` は決まらない。
    pub fn read(&self, path: &Path, out: &mut [u8]) -> Result<()> {
        let mut f = File::open(path).map_err(io)?;
        if f.metadata().map_err(io)?.len() != sealed(out.len() as u64) {
            return Err(damaged());
        }
        let mut salt = [0; SALT];
        let mut tags = vec![0; out.len().div_ceil(CHUNK) * TAG];
        f.read_exact(&mut salt)
            .and_then(|()| f.read_exact(out))
            .and_then(|()| f.read_exact(&mut tags))
            .map_err(io)?;
        let (cipher, about) = (self.cipher(&salt), about(path, out.len()));
        let tags = tags.as_chunks::<TAG>().0;
        out.par_chunks_mut(CHUNK)
            .zip(tags)
            .enumerate()
            .try_for_each(|(i, (b, tag))| {
                cipher.decrypt_inout_detached(&nonce(i), &about, b.into(), tag.into())
            })
            .map_err(|_| damaged())
    }

    /// 大きさの分からないものを読む。
    pub fn read_all(&self, path: &Path) -> Result<Vec<u8>> {
        let len = std::fs::metadata(path).map_err(io)?.len() as usize;
        let body = len.checked_sub(SALT).ok_or_else(damaged)?;
        let n = body.checked_sub(body.div_ceil(CHUNK + TAG) * TAG);
        let mut out = vec![0; n.ok_or_else(damaged)?];
        self.read(path, &mut out)?;
        Ok(out)
    }
}

fn nonce(chunk: usize) -> Nonce<aes_gcm::aead::consts::U12> {
    let mut n = [0; 12];
    n[..8].copy_from_slice(&(chunk as u64).to_le_bytes());
    n.into()
}

/// 中身と一緒に確かめるもの。ファイルの名前を変えたり、途中で切ったりしたものを見分ける。
fn about(path: &Path, len: usize) -> Vec<u8> {
    let name = path.file_name().unwrap_or_default();
    let mut b = (len as u64).to_le_bytes().to_vec();
    b.extend(name.as_encoded_bytes());
    b
}

#[cfg(windows)]
mod os {
    use super::*;
    use windows::Win32::Foundation::{HLOCAL, LocalFree};
    use windows::Win32::Security::Cryptography::{
        CRYPT_INTEGER_BLOB, CRYPTPROTECT_UI_FORBIDDEN, CryptProtectData, CryptUnprotectData,
    };
    use windows::core::PCWSTR;

    fn blob(b: &[u8]) -> CRYPT_INTEGER_BLOB {
        CRYPT_INTEGER_BLOB {
            cbData: b.len() as u32,
            pbData: b.as_ptr().cast_mut(),
        }
    }

    /// OS が確保した結果を写し取り、元の場所を返す。
    fn take(b: CRYPT_INTEGER_BLOB) -> Vec<u8> {
        // SAFETY: 成功した呼び出しが返した場所と大きさ。写した後は使わない。
        unsafe {
            let v = std::slice::from_raw_parts(b.pbData, b.cbData as usize).to_vec();
            LocalFree(Some(HLOCAL(b.pbData.cast())));
            v
        }
    }

    pub fn protect(key: &[u8]) -> Result<Vec<u8>> {
        let (from, mut to) = (blob(key), CRYPT_INTEGER_BLOB::default());
        let ui = CRYPTPROTECT_UI_FORBIDDEN;
        // SAFETY: 入力は読むだけで、呼び出しの間は有効。
        let r = unsafe { CryptProtectData(&from, PCWSTR::null(), None, None, None, ui, &mut to) };
        r.map_err(|e| io(std::io::Error::other(e)))?;
        Ok(take(to))
    }

    pub fn unprotect(kept: &[u8]) -> Option<Vec<u8>> {
        let (from, mut to) = (blob(kept), CRYPT_INTEGER_BLOB::default());
        let ui = CRYPTPROTECT_UI_FORBIDDEN;
        // SAFETY: 入力は読むだけで、呼び出しの間は有効。
        let r = unsafe { CryptUnprotectData(&from, None, None, None, None, ui, &mut to) };
        r.ok().map(|()| take(to))
    }
}

#[cfg(not(windows))]
mod os {
    use super::*;

    pub fn protect(key: &[u8]) -> Result<Vec<u8>> {
        Ok(key.to_vec())
    }
    pub fn unprotect(kept: &[u8]) -> Option<Vec<u8>> {
        Some(kept.to_vec())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bytes(n: usize) -> Vec<u8> {
        (0..n).map(|i| (i * 7 % 251) as u8).collect()
    }

    #[test]
    fn reads_back_only_what_was_written() {
        let dir = std::env::temp_dir().join(format!("densil-seal-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let s = Seal::open(&dir).unwrap();
        let path = dir.join("a.g");
        for n in [1, 100, CHUNK - 1, CHUNK, CHUNK + 1, ONCE + CHUNK + 5] {
            let data = bytes(n);
            s.write(&path, &data).unwrap();
            let file = std::fs::read(&path).unwrap();
            assert_eq!(file.len() as u64, sealed(n as u64));
            // 鍵を開き直しても読める
            let mut out = vec![0; n];
            Seal::open(&dir).unwrap().read(&path, &mut out).unwrap();
            assert!(out == data);
            assert!(s.read_all(&path).unwrap() == data);
            // どこが変わっても分かる
            for at in [0, SALT, SALT + n / 2, SALT + n, file.len() - 1] {
                let mut bad = file.clone();
                bad[at] ^= 1;
                std::fs::write(&path, bad).unwrap();
                assert!(s.read(&path, &mut out).is_err(), "{n} {at}");
            }
            std::fs::write(&path, &file[..file.len() - 1]).unwrap();
            assert!(s.read(&path, &mut out).is_err());
            assert!(s.read_all(&path).is_err());
        }
        // 中身は読めず、同じものを書いても同じファイルにならない
        let data = bytes(5000);
        s.write(&path, &data).unwrap();
        let one = std::fs::read(&path).unwrap();
        assert!(!one.windows(16).any(|w| w == &data[..16]));
        s.write(&path, &data).unwrap();
        assert!(one != std::fs::read(&path).unwrap());
        // ほかの名前のファイルとは取り違えない
        std::fs::copy(&path, dir.join("b.g")).unwrap();
        assert!(s.read_all(&dir.join("b.g")).is_err());
        // 鍵がなくなれば、もう読めない
        #[cfg(windows)]
        assert!(!std::fs::read(dir.join("key")).unwrap().is_empty());
        std::fs::write(dir.join("key"), b"broken").unwrap();
        let new = Seal::open(&dir).unwrap();
        assert!(new.read_all(&path).is_err());
        assert!(new.name(b"x") != s.name(b"x"));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
