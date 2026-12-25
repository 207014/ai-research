//! Thin C ABI wrappers. Every call is guarded by `catch_unwind`; errors are negative codes (see ABI.md).
#![allow(clippy::missing_safety_doc, clippy::too_many_arguments)]
use crate::store::{Error, Store, Unit, MAX_ROWS, MAX_TOKENS};
use std::ffi::{c_char, CStr};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;
use std::ptr::null_mut;

/// Run `f`, mapping Err and panics to negative codes.
fn run(f: impl FnOnce() -> Result<i64, Error>) -> i64 {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(v)) => v,
        Ok(Err(e)) => e.code() as i64,
        Err(_) => Error::Panic.code() as i64,
    }
}

unsafe fn input<'a, T>(p: *const T, n: usize) -> Result<&'a [T], Error> {
    match (n, p.is_null()) {
        (0, _) => Ok(&[]),
        (_, true) => Err(Error::Null),
        _ => Ok(std::slice::from_raw_parts(p, n)),
    }
}

unsafe fn output<'a, T>(p: *mut T, n: usize) -> Result<&'a mut [T], Error> {
    match (n, p.is_null()) {
        (0, _) => Ok(&mut []),
        (_, true) => Err(Error::Null),
        _ => Ok(std::slice::from_raw_parts_mut(p, n)),
    }
}

unsafe fn put<T>(p: *mut T, v: T) {
    if !p.is_null() { *p = v; }
}

#[no_mangle]
pub unsafe extern "C" fn ls_open(path: *const c_char, card_dim: u32, err: *mut i32) -> *mut Store {
    let r = catch_unwind(AssertUnwindSafe(|| {
        if path.is_null() { return Err(Error::Null); }
        let dir = CStr::from_ptr(path).to_str().map_err(|_| Error::Path)?;
        Store::open(Path::new(dir), card_dim)
    }));
    let (store, code) = match r {
        Ok(Ok(s)) => (Box::into_raw(Box::new(s)), 0),
        Ok(Err(e)) => (null_mut(), e.code()),
        Err(_) => (null_mut(), Error::Panic.code()),
    };
    put(err, code);
    store
}

#[no_mangle]
pub unsafe extern "C" fn ls_close(s: *mut Store) {
    if !s.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| drop(Box::from_raw(s))));
    }
}

#[no_mangle]
pub unsafe extern "C" fn ls_len(s: *const Store) -> u64 { s.as_ref().map_or(0, |s| s.len() as u64) }

#[no_mangle]
pub unsafe extern "C" fn ls_dropped_bytes(s: *const Store) -> u64 { s.as_ref().map_or(0, |s| s.dropped_bytes()) }

#[no_mangle]
pub unsafe extern "C" fn ls_card_dim(s: *const Store) -> u32 { s.as_ref().map_or(0, |s| s.dim() as u32) }

#[no_mangle]
pub unsafe extern "C" fn ls_set_sync(s: *mut Store, every_n: u32) {
    if let Some(s) = s.as_mut() { s.set_sync(every_n); }
}

#[no_mangle]
pub unsafe extern "C" fn ls_sync(s: *mut Store) -> i32 { run(|| s.as_mut().ok_or(Error::Null)?.sync().map(|_| 0)) as i32 }

#[no_mangle]
pub unsafe extern "C" fn ls_append(
    s: *mut Store, tokens: *const u16, n_tokens: u32, card: *const i8, content: *const i8, exps: *const i8, rows: u32,
    end_pos: u64, source: u8, salience: u8, flags: u8, level: u8, ptr: u64,
) -> i64 {
    run(|| {
        let s = s.as_mut().ok_or(Error::Null)?;
        if n_tokens as usize > MAX_TOKENS { return Err(Error::TooManyTokens); }
        if rows as usize > MAX_ROWS { return Err(Error::TooManyRows); }
        let dim = s.dim();
        let u = Unit {
            tokens: input(tokens, n_tokens as usize)?, card: input(card, dim)?, content: input(content, rows as usize * dim)?,
            exps: input(exps, rows as usize)?, end_pos, source, salience, flags, level, ptr,
        };
        s.append(&u).map(|id| id as i64)
    })
}

#[no_mangle]
pub unsafe extern "C" fn ls_set_salience(s: *mut Store, id: u64, value: u8) -> i32 {
    run(|| s.as_mut().ok_or(Error::Null)?.set_salience(id, value).map(|_| 0)) as i32
}

/// Any out pointer may be NULL (that field is skipped).
#[no_mangle]
pub unsafe extern "C" fn ls_meta(
    s: *const Store, id: u64, out_end_pos: *mut u64, out_source: *mut u8, out_salience: *mut u8, out_flags: *mut u8, out_level: *mut u8,
    out_ptr: *mut u64, out_nxt: *mut u64, out_n_tokens: *mut u32, out_rows: *mut u32,
) -> i32 {
    run(|| {
        let m = s.as_ref().ok_or(Error::Null)?.meta(id)?;
        put(out_end_pos, m.end_pos);
        put(out_source, m.source);
        put(out_salience, m.salience);
        put(out_flags, m.flags);
        put(out_level, m.level);
        put(out_ptr, m.ptr);
        put(out_nxt, m.nxt);
        put(out_n_tokens, m.n_tokens);
        put(out_rows, m.rows);
        Ok(0)
    }) as i32
}

#[no_mangle]
pub unsafe extern "C" fn ls_tokens(s: *const Store, id: u64, out: *mut u16, cap: u32) -> i32 {
    run(|| {
        let t = s.as_ref().ok_or(Error::Null)?.tokens(id)?;
        if t.len() > cap as usize { return Err(Error::BufTooSmall); }
        output(out, t.len())?.copy_from_slice(t);
        Ok(t.len() as i64)
    }) as i32
}

#[no_mangle]
pub unsafe extern "C" fn ls_card(s: *const Store, id: u64, out: *mut i8) -> i32 {
    run(|| {
        let s = s.as_ref().ok_or(Error::Null)?;
        output(out, s.dim())?.copy_from_slice(s.card(id)?);
        Ok(0)
    }) as i32
}

/// Writes `rows * dim` int8 values and `rows` exponents; `cap_rows` is the room in both buffers. Returns the number of rows.
#[no_mangle]
pub unsafe extern "C" fn ls_content(s: *const Store, id: u64, out: *mut i8, out_exps: *mut i8, cap_rows: u32) -> i32 {
    run(|| {
        let s = s.as_ref().ok_or(Error::Null)?;
        let (c, e) = s.content(id)?;
        if e.len() > cap_rows as usize { return Err(Error::BufTooSmall); }
        output(out, c.len())?.copy_from_slice(c);
        output(out_exps, e.len())?.copy_from_slice(e);
        Ok(e.len() as i64)
    }) as i32
}

#[no_mangle]
pub unsafe extern "C" fn ls_search(s: *const Store, query: *const i8, k: u32, max_end_pos: u64, out_ids: *mut u64, out_scores: *mut i32) -> i32 {
    run(|| {
        let s = s.as_ref().ok_or(Error::Null)?;
        let (q, ids, scores) = (input(query, s.dim())?, output(out_ids, k as usize)?, output(out_scores, k as usize)?);
        let hits = s.search(q, k as usize, max_end_pos)?;
        for (i, &(id, sc)) in hits.iter().enumerate() {
            (ids[i], scores[i]) = (id, sc);
        }
        Ok(hits.len() as i64)
    }) as i32
}

/// `nq` queries (`nq * dim` int8) in one call. `max_end_pos[r] < 0` = nothing eligible for query r. Row r of `out_ids` /
/// `out_scores` (k slots each) holds that query's hits, the rest is filled with -1 / 0. Returns 0.
#[no_mangle]
pub unsafe extern "C" fn ls_search_batch(
    s: *const Store, queries: *const i8, nq: u32, k: u32, max_end_pos: *const i64, out_ids: *mut i64, out_scores: *mut i32,
) -> i32 {
    run(|| {
        let s = s.as_ref().ok_or(Error::Null)?;
        let (nq, k, d) = (nq as usize, k as usize, s.dim());
        let (q, cut) = (input(queries, nq * d)?, input(max_end_pos, nq)?);
        let (ids, scores) = (output(out_ids, nq * k)?, output(out_scores, nq * k)?);
        ids.fill(-1);
        scores.fill(0);
        for r in 0..nq {
            if cut[r] < 0 { continue; }
            for (i, &(id, sc)) in s.search(&q[r * d..(r + 1) * d], k, cut[r] as u64)?.iter().enumerate() {
                (ids[r * k + i], scores[r * k + i]) = (id as i64, sc);
            }
        }
        Ok(0)
    }) as i32
}

#[no_mangle]
pub unsafe extern "C" fn ls_prefix_len(s: *const Store, max_end_pos: u64) -> u64 { s.as_ref().map_or(0, |s| s.prefix_len(max_end_pos) as u64) }
