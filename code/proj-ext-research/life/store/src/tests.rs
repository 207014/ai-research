use crate::store::{encode_record, Store, Unit, NO_PTR};
use crate::*;
use std::ffi::CString;
use std::fs;
use std::path::{Path, PathBuf};
use std::ptr::null;

/// Per-test scratch dir inside `target/` (never outside the crate directory).
struct Dir(PathBuf);
impl Dir {
    fn new(name: &str) -> Dir {
        let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("target").join("test_tmp").join(name);
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        Dir(p)
    }
    fn log(&self) -> PathBuf { self.0.join("log.bin") }
}
impl Drop for Dir {
    fn drop(&mut self) { let _ = fs::remove_dir_all(&self.0); }
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn card(&mut self, dim: usize, small: bool) -> Vec<i8> {
        (0..dim).map(|_| if small { (self.next() % 3) as i8 - 1 } else { (self.next() >> 56) as u8 as i8 }).collect()
    }
}

#[derive(Clone)]
struct U { tokens: Vec<u16>, card: Vec<i8>, content: Vec<i8>, exps: Vec<i8>, end: u64, src: u8, sal: u8, flags: u8, level: u8, ptr: u64 }
enum Op { Unit(U), Patch(u64, u8) }

fn rand_unit(r: &mut Rng, dim: usize, i: u64) -> U {
    let tokens = (0..r.next() % 6).map(|_| r.next() as u16).collect(); // includes 0 tokens
    let ptr = if i > 0 && r.next() & 1 == 0 { r.next() % i } else { NO_PTR };
    let rows = (r.next() % 4) as usize; // includes 0 rows
    let (content, exps) = ((0..rows * dim).map(|_| (r.next() >> 56) as u8 as i8).collect(), (0..rows).map(|_| (r.next() % 30) as i8 - 15).collect());
    U {
        tokens, card: r.card(dim, false), content, exps, end: i * 3 + r.next() % 3, src: r.next() as u8, sal: r.next() as u8,
        flags: r.next() as u8, level: (r.next() % 3) as u8, ptr,
    }
}

fn plain(tokens: &[u16], card: &[i8], end: u64, ptr: u64) -> U {
    U { tokens: tokens.to_vec(), card: card.to_vec(), content: vec![], exps: vec![], end, src: 0, sal: 0, flags: 0, level: 0, ptr }
}

fn unit_of(u: &U) -> Unit<'_> {
    Unit { tokens: &u.tokens, card: &u.card, content: &u.content, exps: &u.exps, end_pos: u.end, source: u.src, salience: u.sal, flags: u.flags, level: u.level, ptr: u.ptr }
}

fn put(s: &mut Store, u: &U) -> u64 { s.append(&unit_of(u)).unwrap() }

fn apply_op(s: &mut Store, op: &Op) {
    match op { Op::Unit(u) => assert_eq!(put(s, u), s.len() as u64 - 1), Op::Patch(id, v) => s.set_salience(*id, *v).unwrap() }
}

fn replay(ops: &[Op]) -> Vec<U> {
    let mut v: Vec<U> = vec![];
    for op in ops {
        match op { Op::Unit(u) => v.push(u.clone()), Op::Patch(id, val) => v[*id as usize].sal = *val }
    }
    v
}

fn check(s: &Store, model: &[U]) {
    assert_eq!(s.len(), model.len());
    for (i, u) in model.iter().enumerate() {
        let id = i as u64;
        let m = s.meta(id).unwrap();
        assert_eq!((m.end_pos, m.source, m.salience, m.flags, m.level, m.ptr), (u.end, u.src, u.sal, u.flags, u.level, u.ptr));
        assert_eq!((m.n_tokens as usize, m.rows as usize), (u.tokens.len(), u.exps.len()));
        let nxt = (i + 1..model.len()).find(|&j| model[j].level == u.level).map_or(NO_PTR, |j| j as u64); // next entry on the same level
        assert_eq!(m.nxt, nxt, "nxt of {i}");
        assert_eq!(s.tokens(id).unwrap(), &u.tokens[..]);
        assert_eq!(s.card(id).unwrap(), &u.card[..]);
        assert_eq!(s.content(id).unwrap(), (&u.content[..], &u.exps[..]));
    }
    assert!(s.meta(model.len() as u64).is_err());
}

/// 50 units with a salience patch after every 7th (plus a final patch if `last_patch`).
fn build(dir: &Dir, dim: u32, last_patch: bool) -> (Vec<Op>, Vec<u64>, Vec<u8>) {
    let mut r = Rng(7);
    let mut ops = vec![];
    for i in 0..50u64 {
        ops.push(Op::Unit(rand_unit(&mut r, dim as usize, i)));
        if i % 7 == 6 {
            ops.push(Op::Patch(i - 3, r.next() as u8));
        }
    }
    if last_patch {
        ops.push(Op::Patch(49, 77));
    }
    let mut s = Store::open(&dir.0, dim).unwrap();
    let mut bounds = vec![s.file_len()]; // bounds[m] = file length after m ops
    for op in &ops {
        apply_op(&mut s, op);
        bounds.push(s.file_len());
    }
    drop(s);
    let bytes = fs::read(dir.log()).unwrap();
    assert_eq!(bytes.len() as u64, *bounds.last().unwrap());
    (ops, bounds, bytes)
}

#[test]
fn roundtrip_preserves_every_field() {
    let dir = Dir::new("roundtrip");
    let mut r = Rng(1);
    let mut s = Store::open(&dir.0, 256).unwrap();
    let mut model = vec![];
    for i in 0..200u64 {
        let u = rand_unit(&mut r, 256, i);
        put(&mut s, &u);
        model.push(u);
    }
    let rows = crate::MAX_ROWS;
    let big = U {
        tokens: (0..65535).map(|i| i as u16).collect(), card: r.card(256, false), content: (0..rows * 256).map(|_| r.next() as u8 as i8).collect(),
        exps: (0..rows).map(|i| i as i8).collect(), end: 10_000, src: 9, sal: 8, flags: 7, level: 255, ptr: 199,
    };
    put(&mut s, &big);
    model.push(big);
    let too_many = U { content: vec![0; (rows + 1) * 256], exps: vec![0; rows + 1], ..plain(&[], &r.card(256, false), 10_001, NO_PTR) };
    assert!(matches!(s.append(&unit_of(&too_many)), Err(Error::TooManyRows)));
    check(&s, &model);
    drop(s);
    let s = Store::open(&dir.0, 256).unwrap();
    assert_eq!(s.dropped_bytes(), 0);
    check(&s, &model);
}

fn crash_case(name: &str, last_patch: bool) {
    let (dir, cut) = (Dir::new(name), Dir::new(&format!("{name}_cut")));
    let dim = 32;
    let (ops, bounds, bytes) = build(&dir, dim, last_patch);
    let last = ops.len();
    // every offset inside the last record, plus a sample over the whole file (incl. the header)
    let mut offsets: Vec<usize> = (bounds[last - 1] as usize..=bytes.len()).collect();
    offsets.extend((0..bytes.len()).step_by(11));
    for t in offsets {
        fs::write(cut.log(), &bytes[..t]).unwrap();
        let m = bounds.iter().rposition(|&b| b <= t as u64).unwrap_or(0);
        let keep = if t < 16 { 16 } else { bounds[m] };
        let mut s = Store::open(&cut.0, dim).unwrap();
        let model = replay(&ops[..m]);
        check(&s, &model);
        assert_eq!(s.dropped_bytes(), if t < 16 { t as u64 } else { t as u64 - keep }, "offset {t}");
        assert_eq!(s.file_len(), keep);
        assert_eq!(fs::metadata(cut.log()).unwrap().len(), keep);
        // appending after recovery works and survives another reopen
        let extra = rand_unit(&mut Rng(t as u64 + 1), dim as usize, 0);
        let extra = U { end: 100_000, ..extra };
        assert_eq!(put(&mut s, &extra), model.len() as u64);
        drop(s);
        let s = Store::open(&cut.0, dim).unwrap();
        assert_eq!(s.dropped_bytes(), 0);
        check(&s, &[model, vec![extra]].concat());
    }
}

#[test]
fn crash_truncation_last_record_unit() { crash_case("crash_unit", false); }

#[test]
fn crash_truncation_last_record_patch() { crash_case("crash_patch", true); }

#[test]
fn flipped_byte_keeps_only_prefix() {
    let (dir, cut) = (Dir::new("flip"), Dir::new("flip_cut"));
    let (ops, bounds, bytes) = build(&dir, 32, true);
    let rec = 25; // a record in the middle: flip every one of its bytes, one at a time
    let mut cases: Vec<(usize, usize)> = (bounds[rec] as usize..bounds[rec + 1] as usize).map(|p| (p, rec)).collect();
    let mid = bytes.len() / 2;
    cases.push((mid, bounds.iter().rposition(|&b| b <= mid as u64).unwrap()));
    for (pos, r) in cases {
        let mut b = bytes.clone();
        b[pos] ^= 0x5A;
        fs::write(cut.log(), &b).unwrap();
        let mut s = Store::open(&cut.0, 32).unwrap();
        check(&s, &replay(&ops[..r]));
        assert_eq!(s.dropped_bytes(), bytes.len() as u64 - bounds[r], "flip at {pos}");
        assert_eq!(fs::metadata(cut.log()).unwrap().len(), bounds[r]);
        s.set_salience(0, 1).unwrap(); // still writable
    }
}

#[test]
fn semantically_invalid_records_are_cut() {
    let (dir, cut) = (Dir::new("sem"), Dir::new("sem_cut"));
    let (ops, bounds, bytes) = build(&dir, 8, false);
    let n = bounds[ops.len()];
    // unit with no tokens, an all-zero 8-byte card and no content rows
    let unit = |id: u64, end: u64, ptr: u64| {
        encode_record(0, &[&id.to_le_bytes()[..], &end.to_le_bytes(), &[0, 0, 0, 0], &ptr.to_le_bytes(), &[0, 0], &[0; 8], &[0, 0]].concat())
    };
    let rows_without_content = encode_record(0, &[&51u64.to_le_bytes()[..], &20_000u64.to_le_bytes(), &[0, 0, 0, 0], &NO_PTR.to_le_bytes(), &[0, 0], &[0; 8], &[1, 0]].concat());
    let good = unit(50, 10_000, NO_PTR);
    let bad = [
        encode_record(1, &[&999u64.to_le_bytes()[..], &[5]].concat()), // patch for an unknown id
        unit(52, 20_000, NO_PTR),                                      // id gap
        unit(51, 1, NO_PTR),                                           // end_pos goes backwards
        unit(51, 20_000, 51),                                          // ptr to itself
        encode_record(2, &[0; 9]),                                     // unknown kind
        rows_without_content,                                          // claims one content row, carries none
    ];
    for b in bad {
        fs::write(cut.log(), [bytes.as_slice(), &good, &b, &good].concat()).unwrap(); // a valid record follows the bad one
        let s = Store::open(&cut.0, 8).unwrap();
        assert_eq!(s.len(), 51);
        assert_eq!(s.dropped_bytes(), (b.len() + good.len()) as u64);
        assert_eq!(s.file_len(), n + good.len() as u64);
    }
}

#[test]
fn rejects_bad_appends_and_leaves_store_unchanged() {
    let dir = Dir::new("reject");
    let mut s = Store::open(&dir.0, 4).unwrap();
    let c = [1i8, 2, 3, 4];
    s.append(&unit_of(&plain(&[1], &c, 10, NO_PTR))).unwrap();
    s.append(&unit_of(&plain(&[], &c, 10, 0))).unwrap(); // equal end_pos is fine
    let len = s.file_len();
    assert!(matches!(s.append(&unit_of(&plain(&[], &c, 9, NO_PTR))), Err(Error::NonMonotone)));
    assert!(matches!(s.append(&unit_of(&plain(&[], &c, 11, 2))), Err(Error::BadPtr)));
    assert!(matches!(s.append(&unit_of(&plain(&vec![0; 65536], &c, 11, NO_PTR))), Err(Error::TooManyTokens)));
    assert!(matches!(s.append(&unit_of(&plain(&[], &c[..3], 11, NO_PTR))), Err(Error::BadDim)));
    let bad_rows = U { content: vec![0; 7], exps: vec![0, 0], ..plain(&[], &c, 11, NO_PTR) }; // 2 rows of 4 need 8 values
    assert!(matches!(s.append(&unit_of(&bad_rows)), Err(Error::BadDim)));
    assert!(matches!(s.set_salience(2, 1), Err(Error::BadId)));
    assert_eq!((s.len(), s.file_len()), (2, len));
    assert_eq!(fs::metadata(dir.log()).unwrap().len(), len);
}

#[test]
fn salience_patch_survives_reopen() {
    let dir = Dir::new("patch");
    let mut s = Store::open(&dir.0, 4).unwrap();
    for i in 0..3 {
        s.append(&unit_of(&U { sal: 100, ..plain(&[i], &[1, 1, 1, 1], i as u64, NO_PTR) })).unwrap();
    }
    s.set_salience(1, 7).unwrap();
    s.set_salience(1, 9).unwrap();
    s.set_salience(2, 0).unwrap();
    drop(s);
    let s = Store::open(&dir.0, 4).unwrap();
    let sal: Vec<u8> = (0..3).map(|i| s.meta(i).unwrap().salience).collect();
    assert_eq!(sal, [100, 9, 0]);
}

#[test]
fn card_dim_mismatch_is_an_error() {
    let dir = Dir::new("dim");
    drop(Store::open(&dir.0, 16).unwrap());
    assert!(matches!(Store::open(&dir.0, 32), Err(Error::DimMismatch)));
    assert!(matches!(Store::open(&dir.0, 0), Err(Error::BadDim)));
    assert!(Store::open(&dir.0, 16).is_ok()); // the failed open did not damage the file
    fs::write(dir.log(), b"NOTLIFE-0123456789abcdef").unwrap();
    assert!(matches!(Store::open(&dir.0, 16), Err(Error::BadHeader)));
}

#[test]
fn search_matches_naive_scan() {
    let (dir, dim, n) = (Dir::new("search"), 256, 5000usize);
    let mut r = Rng(42);
    let mut s = Store::open(&dir.0, dim as u32).unwrap();
    let (mut cards, mut ends): (Vec<Vec<i8>>, Vec<u64>) = (vec![], vec![]);
    let mut end = 0u64;
    for i in 0..n {
        let card = match i % 3 {
            0 => r.card(dim, true),                                          // tiny range: many tied scores
            2 => cards[(r.next() % i as u64) as usize].clone(),              // exact duplicates
            _ => r.card(dim, false),                                         // full int8 range incl. -128
        };
        end += if i < 3 { 0 } else { r.next() % 3 }; // duplicate end_pos values
        s.append(&unit_of(&plain(&[], &card, end, NO_PTR))).unwrap();
        cards.push(card);
        ends.push(end);
    }
    let mut queries = vec![r.card(dim, false), r.card(dim, false), r.card(dim, true), vec![0; dim], cards[10].clone()];
    queries.push(cards[4000].iter().map(|&x| x.saturating_neg()).collect());
    let last = ends[n - 1];
    for q in &queries {
        let scores: Vec<i32> = cards.iter().map(|c| c.iter().zip(q).map(|(&a, &b)| a as i32 * b as i32).sum()).collect();
        for max in [0, 1, last / 2, last - 1, last, last + 5, u64::MAX] {
            let mut want: Vec<(u64, i32)> = (0..n).filter(|&i| ends[i] <= max).map(|i| (i as u64, scores[i])).collect();
            assert_eq!(s.prefix_len(max), want.len());
            want.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
            for k in [1, 3, 64, 6000] {
                assert_eq!(s.search(q, k, max).unwrap(), want[..k.min(want.len())], "max={max} k={k}");
            }
        }
    }
    assert!(s.search(&queries[0], 0, u64::MAX).unwrap().is_empty());
    assert!(matches!(s.search(&queries[0][..5], 1, 0), Err(Error::BadDim)));
}

#[test]
fn c_abi_smoke() {
    let dir = Dir::new("ffi");
    let path = CString::new(dir.0.to_str().unwrap()).unwrap();
    unsafe {
        let mut err = 1;
        assert!(ls_open(null(), 4, &mut err).is_null() && err == -1);
        let s = ls_open(path.as_ptr(), 4, &mut err);
        assert!(!s.is_null() && err == 0);
        assert_eq!((ls_len(s), ls_card_dim(s), ls_dropped_bytes(s)), (0, 4, 0));
        let (card, toks, cont, exps) = ([1i8, 2, 3, 4], [5u16, 6, 7], [9i8, 8, 7, 6, 5, 4, 3, 2], [-3i8, 4]);
        ls_set_sync(s, 2);
        assert_eq!(ls_append(s, toks.as_ptr(), 3, card.as_ptr(), cont.as_ptr(), exps.as_ptr(), 2, 10, 1, 2, 3, 1, NO_PTR), 0);
        assert_eq!(ls_append(s, null(), 0, card.as_ptr(), null(), null(), 0, 12, 0, 0, 0, 1, 0), 1);
        let bad = |t: *const u16, nt: u32, c: *const i8, rows: u32, end: u64, ptr: u64| ls_append(s, t, nt, c, cont.as_ptr(), exps.as_ptr(), rows, end, 0, 0, 0, 0, ptr);
        assert_eq!(bad(toks.as_ptr(), 3, card.as_ptr(), 0, 9, NO_PTR), -6);
        assert_eq!(bad(toks.as_ptr(), 3, card.as_ptr(), 0, 13, 2), -7);
        assert_eq!(bad(toks.as_ptr(), 65536, card.as_ptr(), 0, 13, NO_PTR), -8);
        assert_eq!(bad(toks.as_ptr(), 3, card.as_ptr(), 4097, 13, NO_PTR), -13);
        assert_eq!(bad(null(), 1, card.as_ptr(), 0, 13, NO_PTR), -1);
        assert_eq!(bad(toks.as_ptr(), 3, null(), 0, 13, NO_PTR), -1);
        assert_eq!(ls_set_salience(s, 0, 42), 0);
        assert_eq!(ls_set_salience(s, 2, 42), -9);
        let (mut e, mut src, mut sal, mut fl, mut lv, mut p, mut nx, mut n, mut rows) = (0u64, 0u8, 0u8, 0u8, 0u8, 0u64, 0u64, 0u32, 0u32);
        assert_eq!(ls_meta(s, 0, &mut e, &mut src, &mut sal, &mut fl, &mut lv, &mut p, &mut nx, &mut n, &mut rows), 0);
        assert_eq!((e, src, sal, fl, lv, p, nx, n, rows), (10, 1, 42, 3, 1, NO_PTR, 1, 3, 2)); // entry 1 is the next one on level 1
        assert_eq!(ls_meta(s, 5, &mut e, &mut src, &mut sal, &mut fl, &mut lv, &mut p, &mut nx, &mut n, &mut rows), -9);
        let mut tb = [0u16; 3];
        assert_eq!(ls_tokens(s, 0, tb.as_mut_ptr(), 2), -10);
        assert_eq!(ls_tokens(s, 0, tb.as_mut_ptr(), 3), 3);
        assert_eq!(tb, toks);
        let (mut cb, mut eb) = ([0i8; 8], [0i8; 2]);
        assert_eq!(ls_content(s, 0, cb.as_mut_ptr(), eb.as_mut_ptr(), 1), -10);
        assert_eq!(ls_content(s, 0, cb.as_mut_ptr(), eb.as_mut_ptr(), 2), 2);
        assert_eq!((cb, eb), (cont, exps));
        assert_eq!(ls_content(s, 1, cb.as_mut_ptr(), eb.as_mut_ptr(), 2), 0);
        let mut cd = [0i8; 4];
        assert_eq!(ls_card(s, 1, cd.as_mut_ptr()), 0);
        assert_eq!(cd, card);
        let (mut ids, mut sc) = ([0u64; 4], [0i32; 4]);
        assert_eq!(ls_search(s, card.as_ptr(), 4, 11, ids.as_mut_ptr(), sc.as_mut_ptr()), 1);
        assert_eq!((ids[0], sc[0], ls_prefix_len(s, 11), ls_prefix_len(s, 12)), (0, 30, 1, 2));
        assert_eq!(ls_search(s, card.as_ptr(), 4, 99, ids.as_mut_ptr(), sc.as_mut_ptr()), 2);
        assert_eq!((ids[..2].to_vec(), sc[..2].to_vec()), (vec![0, 1], vec![30, 30])); // tie: lower id first
        assert_eq!(ls_sync(s), 0);
        ls_close(s);
        assert!(ls_open(path.as_ptr(), 8, &mut err).is_null() && err == -4);
        let s = ls_open(path.as_ptr(), 4, &mut err);
        assert_eq!(ls_len(s), 2);
        ls_close(s);
    }
}

#[test]
fn batch_search_equals_single() {
    let dir = Dir::new("batch");
    let path = CString::new(dir.0.to_str().unwrap()).unwrap();
    let (dim, n, nq, k) = (16usize, 300usize, 5usize, 7usize);
    unsafe {
        let mut err = 0;
        let s = ls_open(path.as_ptr(), dim as u32, &mut err);
        let mut r = Rng(5);
        for i in 0..n {
            let card = r.card(dim, i % 2 == 0);
            assert_eq!(ls_append(s, null(), 0, card.as_ptr(), null(), null(), 0, 3 * i as u64, 0, 0, 0, 0, NO_PTR), i as i64);
        }
        let q: Vec<i8> = (0..nq).flat_map(|_| r.card(dim, false)).collect();
        let cut: Vec<i64> = vec![-1, 0, 100, 400, 100_000];
        let (mut ids, mut sc) = (vec![0i64; nq * k], vec![0i32; nq * k]);
        assert_eq!(ls_search_batch(s, q.as_ptr(), nq as u32, k as u32, cut.as_ptr(), ids.as_mut_ptr(), sc.as_mut_ptr()), 0);
        for i in 0..nq {
            let (mut oi, mut os) = ([0u64; 7], [0i32; 7]);
            let got = if cut[i] < 0 { 0 } else { ls_search(s, q[i * dim..].as_ptr(), k as u32, cut[i] as u64, oi.as_mut_ptr(), os.as_mut_ptr()) } as usize;
            for j in 0..k {
                let want = if j < got { (oi[j] as i64, os[j]) } else { (-1, 0) };
                assert_eq!((ids[i * k + j], sc[i * k + j]), want, "query {i} slot {j}");
            }
        }
        ls_close(s);
    }
}

#[test]
fn next_on_level_survives_reopen() {
    let dir = Dir::new("nxt");
    let mut s = Store::open(&dir.0, 2).unwrap();
    for (i, lv) in [0u8, 0, 1, 0, 1, 2, 0].iter().enumerate() {
        s.append(&unit_of(&U { level: *lv, ..plain(&[], &[1, 1], i as u64, NO_PTR) })).unwrap();
    }
    drop(s);
    let s = Store::open(&dir.0, 2).unwrap();
    let nxt: Vec<u64> = (0..7).map(|i| s.meta(i).unwrap().nxt).collect();
    assert_eq!(nxt, [1, 3, 4, 6, NO_PTR, NO_PTR, NO_PTR]);
}

/// `cargo test --release -- --ignored --nocapture`
#[test]
#[ignore]
fn timing_million_entries() {
    let (n, dim) = (1_000_000usize, 256usize);
    let dir = Dir::new("timing");
    let mut s = Store::open(&dir.0, dim as u32).unwrap();
    let mut r = Rng(99);
    // fill the in-memory arrays directly (a million fsync-free appends would only measure the disk)
    s.cards = (0..n * dim).map(|_| (r.next() >> 56) as u8 as i8).collect();
    s.end_pos = (0..n as u64).collect();
    (s.source, s.salience, s.flags) = (vec![0; n], vec![0; n], vec![0; n]);
    (s.ptr, s.tok_off) = (vec![NO_PTR; n], vec![0; n + 1]);
    let pool = rayon::ThreadPoolBuilder::new().num_threads(14).build().unwrap();
    let q = r.card(dim, false);
    let run = || s.search(&q, 64, u64::MAX).unwrap();
    let first = pool.install(run);
    assert_eq!(first.len(), 64);
    let reps = 20;
    let t = std::time::Instant::now();
    for _ in 0..reps {
        assert_eq!(pool.install(run), first);
    }
    println!("search n={n} dim={dim} k=64 threads=14: {:.2} ms/query", t.elapsed().as_secs_f64() * 1000.0 / reps as f64);
}
