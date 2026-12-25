//! The store itself: an ordinary Rust struct with safe methods (no unsafe here).
use rayon::prelude::*;
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufReader, Read, Seek, SeekFrom, Write};
use std::path::Path;

pub const NO_PTR: u64 = u64::MAX;
pub const MAX_TOKENS: usize = u16::MAX as usize;
/// A unit's content is `rows` rows of `dim` int8 values plus one i8 exponent per row (value = int * 2^exp).
pub const MAX_ROWS: usize = 4096;
/// Keeps i32 dot products overflow-free: 128 * 128 * 65536 = 2^30.
pub const MAX_DIM: u32 = 65536;
const MAGIC: &[u8; 8] = b"LIFEST01";
const VERSION: u32 = 2;
const HDR_LEN: u64 = 16;
const REC_MAGIC: u32 = 0x4C46_5243;
const REC_OVERHEAD: u64 = 13; // magic 4 + kind 1 + payload_len 4 + crc 4
const KIND_UNIT: u8 = 0;
const KIND_PATCH: u8 = 1;
const UNIT_FIXED: usize = 30; // id 8 + end 8 + src 1 + sal 1 + flags 1 + level 1 + ptr 8 + n_tokens 2
const CHUNK: usize = 2048; // entries per rayon task

#[derive(Debug)]
pub enum Error {
    Null, Io(io::Error), Path, DimMismatch, BadHeader, NonMonotone, BadPtr, TooManyTokens, BadId, BufTooSmall, BadDim, Broken, TooManyRows, Panic,
}

impl Error {
    pub fn code(&self) -> i32 {
        use Error::*;
        match self {
            Null => -1, Io(_) => -2, Path => -3, DimMismatch => -4, BadHeader => -5, NonMonotone => -6, BadPtr => -7,
            TooManyTokens => -8, BadId => -9, BufTooSmall => -10, BadDim => -11, Broken => -12, TooManyRows => -13, Panic => -99,
        }
    }
}

impl From<io::Error> for Error {
    fn from(e: io::Error) -> Self { Error::Io(e) }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Meta {
    pub end_pos: u64, pub source: u8, pub salience: u8, pub flags: u8, pub level: u8, pub ptr: u64,
    /// The next entry on the same level (NO_PTR while none); derived from log order, not stored.
    pub nxt: u64, pub n_tokens: u32, pub rows: u32,
}

/// One entry to append. `content.len() == exps.len() * dim`.
pub struct Unit<'a> {
    pub tokens: &'a [u16], pub card: &'a [i8], pub content: &'a [i8], pub exps: &'a [i8],
    pub end_pos: u64, pub source: u8, pub salience: u8, pub flags: u8, pub level: u8, pub ptr: u64,
}

pub struct Store {
    file: File,
    dim: usize,
    pub(crate) cards: Vec<i8>, // N * dim
    pub(crate) end_pos: Vec<u64>,
    pub(crate) source: Vec<u8>,
    pub(crate) salience: Vec<u8>,
    pub(crate) flags: Vec<u8>,
    pub(crate) level: Vec<u8>,
    pub(crate) ptr: Vec<u64>,
    pub(crate) nxt: Vec<u64>,
    last_at: Vec<u64>, // per level: the latest entry on it
    pub(crate) tok_off: Vec<usize>, // N + 1 offsets into `tokens`
    tokens: Vec<u16>,
    row_off: Vec<usize>, // N + 1 offsets (in rows) into `content` / `exps`
    content: Vec<i8>,
    exps: Vec<i8>,
    dropped: u64,
    valid_len: u64, // end of the last valid record == file length
    sync_every: u32,
    pending: u32,
    broken: bool, // set after an unrecoverable I/O error: writes are refused
}

fn header(dim: u32) -> [u8; 16] {
    let mut h = [0u8; 16];
    h[..8].copy_from_slice(MAGIC);
    h[8..12].copy_from_slice(&VERSION.to_le_bytes());
    h[12..].copy_from_slice(&dim.to_le_bytes());
    h
}

fn crc(kind: u8, payload: &[u8]) -> u32 {
    let mut h = crc32fast::Hasher::new();
    h.update(&[kind]);
    h.update(payload);
    h.finalize()
}

pub(crate) fn encode_record(kind: u8, payload: &[u8]) -> Vec<u8> {
    let mut r = Vec::with_capacity(payload.len() + REC_OVERHEAD as usize);
    r.extend_from_slice(&REC_MAGIC.to_le_bytes());
    r.push(kind);
    r.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    r.extend_from_slice(payload);
    r.extend_from_slice(&crc(kind, payload).to_le_bytes());
    r
}

fn u64le(b: &[u8]) -> u64 { u64::from_le_bytes(b[..8].try_into().unwrap()) }
fn u32le(b: &[u8]) -> u32 { u32::from_le_bytes(b[..4].try_into().unwrap()) }

/// Ok(false) means clean EOF / truncation; other I/O errors are real errors.
fn read_full(r: &mut impl Read, b: &mut [u8]) -> Result<bool, Error> {
    match r.read_exact(b) {
        Ok(()) => Ok(true),
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => Ok(false),
        Err(e) => Err(e.into()),
    }
}

fn dot(a: &[i8], b: &[i8]) -> i32 { a.iter().zip(b).map(|(&x, &y)| x as i32 * y as i32).sum() }

type Key = (i32, Reverse<u64>); // larger = better: higher score, then lower id
type Heap = BinaryHeap<Reverse<Key>>; // min-heap: the worst kept candidate is on top

fn offer(h: &mut Heap, k: usize, key: Key) {
    if h.len() < k {
        h.push(Reverse(key));
    } else if h.peek().is_some_and(|w| key > w.0) {
        h.pop();
        h.push(Reverse(key));
    }
}

impl Store {
    /// Open (or create) `dir/log.bin`; a damaged tail is cut off (see `dropped_bytes`).
    pub fn open(dir: &Path, dim: u32) -> Result<Store, Error> {
        if dim == 0 || dim > MAX_DIM { return Err(Error::BadDim); }
        fs::create_dir_all(dir)?;
        let file = OpenOptions::new().read(true).write(true).create(true).truncate(false).open(dir.join("log.bin"))?;
        let file_len = file.metadata()?.len();
        let mut s = Store {
            file, dim: dim as usize, tok_off: vec![0], row_off: vec![0], valid_len: HDR_LEN, dropped: 0, sync_every: 0, pending: 0, broken: false,
            cards: vec![], end_pos: vec![], source: vec![], salience: vec![], flags: vec![], level: vec![], ptr: vec![], nxt: vec![],
            last_at: vec![NO_PTR; 256], tokens: vec![], content: vec![], exps: vec![],
        };
        let want = header(dim);
        if file_len < HDR_LEN {
            // Fresh file, or a crash while writing the header: start over.
            let mut have = Vec::new();
            s.file.read_to_end(&mut have)?;
            if !want.starts_with(&have) { return Err(Error::BadHeader); }
            s.dropped = file_len;
            s.file.set_len(0)?;
            s.file.seek(SeekFrom::Start(0))?;
            s.file.write_all(&want)?;
            s.file.sync_all()?;
            return Ok(s);
        }
        let mut rd = BufReader::with_capacity(1 << 20, s.file.try_clone()?);
        let mut h = [0u8; 16];
        rd.read_exact(&mut h)?;
        if h[..12] != want[..12] { return Err(Error::BadHeader); }
        if h[12..] != want[12..] { return Err(Error::DimMismatch); }
        let max_payload = (UNIT_FIXED + 2 * MAX_TOKENS + s.dim + 2 + MAX_ROWS * (s.dim + 1)) as u64;
        let (mut pos, mut buf) = (HDR_LEN, Vec::new());
        loop {
            let mut head = [0u8; 9];
            if !read_full(&mut rd, &mut head)? { break; }
            let (magic, kind, len) = (u32le(&head), head[4], u32le(&head[5..]) as u64);
            if magic != REC_MAGIC || len > max_payload || pos + REC_OVERHEAD + len > file_len { break; }
            buf.resize(len as usize, 0);
            let mut c = [0u8; 4];
            if !read_full(&mut rd, &mut buf)? || !read_full(&mut rd, &mut c)? { break; }
            if u32le(&c) != crc(kind, &buf) || s.apply(kind, &buf).is_none() { break; }
            pos += REC_OVERHEAD + len;
        }
        drop(rd);
        if pos < file_len {
            s.dropped = file_len - pos;
            s.file.set_len(pos)?;
            s.file.sync_all()?;
        }
        s.file.seek(SeekFrom::Start(pos))?;
        s.valid_len = pos;
        Ok(s)
    }

    /// Validate one decoded record and apply it to the in-memory arrays. `None` = invalid.
    /// Used by both `open` (replay) and the write path, so memory always equals the file.
    fn apply(&mut self, kind: u8, p: &[u8]) -> Option<()> {
        match kind {
            KIND_UNIT => {
                let d = self.dim;
                if p.len() < UNIT_FIXED + d + 2 { return None; }
                let (id, end, ptr) = (u64le(p), u64le(&p[8..]), u64le(&p[20..]));
                let n = u16::from_le_bytes([p[28], p[29]]) as usize;
                let c0 = UNIT_FIXED + 2 * n; // start of the card
                if p.len() < c0 + d + 2 { return None; }
                let rows = u16::from_le_bytes([p[c0 + d], p[c0 + d + 1]]) as usize;
                if rows > MAX_ROWS || p.len() != c0 + d + 2 + rows * (d + 1) || id != self.len() as u64 || self.check(end, ptr).is_err() {
                    return None;
                }
                let r0 = c0 + d + 2; // start of the content
                self.tokens.extend(p[UNIT_FIXED..c0].as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes(*c)));
                self.cards.extend(p[c0..c0 + d].iter().map(|&b| b as i8));
                self.content.extend(p[r0..r0 + rows * d].iter().map(|&b| b as i8));
                self.exps.extend(p[r0 + rows * d..].iter().map(|&b| b as i8));
                self.tok_off.push(self.tokens.len());
                self.row_off.push(self.row_off[self.row_off.len() - 1] + rows);
                self.end_pos.push(end);
                self.source.push(p[16]);
                self.salience.push(p[17]);
                self.flags.push(p[18]);
                self.level.push(p[19]);
                self.ptr.push(ptr);
                let lv = p[19] as usize;
                if self.last_at[lv] != NO_PTR { self.nxt[self.last_at[lv] as usize] = id; }
                self.last_at[lv] = id;
                self.nxt.push(NO_PTR);
            }
            KIND_PATCH if p.len() == 9 && u64le(p) < self.len() as u64 => self.salience[u64le(p) as usize] = p[8],
            _ => return None,
        }
        Some(())
    }

    fn check(&self, end_pos: u64, ptr: u64) -> Result<(), Error> {
        if self.end_pos.last().is_some_and(|&last| end_pos < last) { return Err(Error::NonMonotone); }
        if ptr != NO_PTR && ptr >= self.len() as u64 { return Err(Error::BadPtr); }
        Ok(())
    }

    /// Write one record (single `write_all`), apply it to memory, then honour the sync policy.
    fn commit(&mut self, kind: u8, payload: &[u8]) -> Result<(), Error> {
        if self.broken { return Err(Error::Broken); }
        let rec = encode_record(kind, payload);
        if let Err(e) = self.file.write_all(&rec) {
            // Roll back a possible partial write so file == memory.
            let back = self.file.set_len(self.valid_len).and_then(|_| self.file.seek(SeekFrom::Start(self.valid_len)));
            self.broken = back.is_err();
            return Err(e.into());
        }
        self.valid_len += rec.len() as u64;
        if self.apply(kind, payload).is_none() {
            self.broken = true; // unreachable: callers validate before writing
            return Err(Error::Broken);
        }
        self.pending += 1;
        if self.sync_every > 0 && self.pending >= self.sync_every {
            self.sync()?;
        }
        Ok(())
    }

    pub fn append(&mut self, u: &Unit) -> Result<u64, Error> {
        if u.tokens.len() > MAX_TOKENS { return Err(Error::TooManyTokens); }
        if u.exps.len() > MAX_ROWS { return Err(Error::TooManyRows); }
        if u.card.len() != self.dim || u.content.len() != u.exps.len() * self.dim { return Err(Error::BadDim); }
        self.check(u.end_pos, u.ptr)?;
        let id = self.len() as u64;
        let mut p = Vec::with_capacity(UNIT_FIXED + 2 * u.tokens.len() + self.dim + 2 + u.content.len() + u.exps.len());
        p.extend_from_slice(&id.to_le_bytes());
        p.extend_from_slice(&u.end_pos.to_le_bytes());
        p.extend_from_slice(&[u.source, u.salience, u.flags, u.level]);
        p.extend_from_slice(&u.ptr.to_le_bytes());
        p.extend_from_slice(&(u.tokens.len() as u16).to_le_bytes());
        u.tokens.iter().for_each(|t| p.extend_from_slice(&t.to_le_bytes()));
        p.extend(u.card.iter().map(|&c| c as u8));
        p.extend_from_slice(&(u.exps.len() as u16).to_le_bytes());
        p.extend(u.content.iter().map(|&c| c as u8));
        p.extend(u.exps.iter().map(|&c| c as u8));
        self.commit(KIND_UNIT, &p)?;
        Ok(id)
    }

    pub fn set_salience(&mut self, id: u64, value: u8) -> Result<(), Error> {
        self.idx(id)?;
        let mut p = id.to_le_bytes().to_vec();
        p.push(value);
        self.commit(KIND_PATCH, &p)
    }

    /// `every_n` = 0: only explicit `sync`; n > 0: `sync_data` after every n writes (units and patches).
    pub fn set_sync(&mut self, every_n: u32) { self.sync_every = every_n; }

    pub fn sync(&mut self) -> Result<(), Error> {
        if let Err(e) = self.file.sync_data() {
            self.broken = true; // after a failed fsync the file state is unknown
            return Err(e.into());
        }
        self.pending = 0;
        Ok(())
    }

    pub fn len(&self) -> usize { self.end_pos.len() }
    pub fn is_empty(&self) -> bool { self.end_pos.is_empty() }
    pub fn dim(&self) -> usize { self.dim }
    pub fn dropped_bytes(&self) -> u64 { self.dropped }
    pub fn file_len(&self) -> u64 { self.valid_len }

    fn idx(&self, id: u64) -> Result<usize, Error> {
        usize::try_from(id).ok().filter(|&i| i < self.len()).ok_or(Error::BadId)
    }

    pub fn meta(&self, id: u64) -> Result<Meta, Error> {
        let i = self.idx(id)?;
        Ok(Meta {
            end_pos: self.end_pos[i], source: self.source[i], salience: self.salience[i], flags: self.flags[i], level: self.level[i],
            ptr: self.ptr[i], nxt: self.nxt[i], n_tokens: (self.tok_off[i + 1] - self.tok_off[i]) as u32,
            rows: (self.row_off[i + 1] - self.row_off[i]) as u32,
        })
    }

    pub fn tokens(&self, id: u64) -> Result<&[u16], Error> {
        let i = self.idx(id)?;
        Ok(&self.tokens[self.tok_off[i]..self.tok_off[i + 1]])
    }

    pub fn card(&self, id: u64) -> Result<&[i8], Error> {
        let i = self.idx(id)?;
        Ok(&self.cards[i * self.dim..(i + 1) * self.dim])
    }

    /// The entry's content: (`rows * dim` int8 values, `rows` exponents).
    pub fn content(&self, id: u64) -> Result<(&[i8], &[i8]), Error> {
        let i = self.idx(id)?;
        let (a, b) = (self.row_off[i], self.row_off[i + 1]);
        Ok((&self.content[a * self.dim..b * self.dim], &self.exps[a..b]))
    }

    /// Number of entries with `end_pos <= max_end_pos` (they are always a prefix).
    pub fn prefix_len(&self, max_end_pos: u64) -> usize {
        self.end_pos.partition_point(|&e| e <= max_end_pos)
    }

    /// Exact top-k by int8 dot product over the eligible prefix: (id, score), score descending, ties lower id first.
    pub fn search(&self, query: &[i8], k: usize, max_end_pos: u64) -> Result<Vec<(u64, i32)>, Error> {
        if query.len() != self.dim { return Err(Error::BadDim); }
        let (n, d) = (self.prefix_len(max_end_pos), self.dim);
        if k == 0 || n == 0 { return Ok(vec![]); }
        let best = self.cards[..n * d]
            .par_chunks(CHUNK * d)
            .enumerate()
            .map(|(ci, chunk)| {
                let mut h = Heap::with_capacity(k.min(CHUNK) + 1);
                for (j, row) in chunk.chunks_exact(d).enumerate() {
                    offer(&mut h, k, (dot(row, query), Reverse((ci * CHUNK + j) as u64)));
                }
                h
            })
            .reduce(Heap::new, |mut a, b| {
                b.into_iter().for_each(|Reverse(key)| offer(&mut a, k, key));
                a
            });
        let mut v: Vec<(u64, i32)> = best.into_iter().map(|Reverse((s, Reverse(id)))| (id, s)).collect();
        v.sort_by_key(|&(id, s)| (Reverse(s), id));
        Ok(v)
    }
}

impl Drop for Store {
    fn drop(&mut self) { let _ = self.file.sync_data(); }
}
