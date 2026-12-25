# life_store C ABI (`life_store.dll`)

Append-only sentence store + exact int8 dot-product search. Entries have dense ids 0..N-1 in append order.
Threading: any number of concurrent readers (`ls_len/meta/tokens/card/search/prefix_len`) are fine; writers
(`ls_append/ls_set_salience/ls_sync/ls_set_sync/ls_close`) need exclusive access (serialise them yourself).
Search uses rayon's global pool (env `RAYON_NUM_THREADS` sets its size).
All integers are little-endian; `NONE = u64::MAX` (no pointer).

## Functions
- `Store* ls_open(const char* dir_utf8, u32 card_dim, i32* err)` creates `dir` if missing, opens/creates `dir/log.bin`,
  replays it, cuts a damaged tail. NULL on failure with `*err` = code (`err` may be NULL). card_dim in 1..=65536.
- `void ls_close(Store*)` best-effort fsync, then frees. NULL is ignored.
- `u64 ls_len(s)` entries; `u64 ls_dropped_bytes(s)` bytes cut off the file at open; `u32 ls_card_dim(s)`. (0 if s NULL)
- `void ls_set_sync(s, u32 every_n)` 0 = fsync only on `ls_sync`; n>0 = `sync_data` after every n writes (units and patches).
- `i32 ls_sync(s)` 0 or error.
- `i64 ls_append(s, const u16* tokens, u32 n_tokens, const i8* card, u64 end_pos, u8 source, u8 salience, u8 flags, u64 ptr)`
  returns the new id, or an error. `end_pos` must be >= the previous entry's; `ptr` must be NONE or < current len;
  n_tokens <= 65535 (`tokens` may be NULL only if n_tokens == 0); `card` has card_dim bytes. A failed call changes nothing.
- `i32 ls_set_salience(s, u64 id, u8 value)` appends a patch record and updates memory. 0 or error.
- `i32 ls_meta(s, u64 id, u64* end_pos, u8* source, u8* salience, u8* flags, u64* ptr, u32* n_tokens)` 0 or error;
  any out pointer may be NULL (skipped).
- `i32 ls_tokens(s, u64 id, u16* out, u32 cap)` returns the token count written, or -10 if `cap` is too small / -9 bad id.
- `i32 ls_card(s, u64 id, i8* out)` writes card_dim bytes. 0 or error.
- `i32 ls_search(s, const i8* query, u32 k, u64 max_end_pos, u64* out_ids, i32* out_scores)` returns the number of hits
  (<= k) among entries with `end_pos <= max_end_pos`, sorted by int8 dot product descending, ties: lower id first.
  `query` has card_dim bytes; `out_ids`/`out_scores` must have room for k items. Exact (full scan of the prefix).
- `u64 ls_prefix_len(s, u64 max_end_pos)` number of entries with `end_pos <= max_end_pos`.

## Error codes (negative)
-1 null pointer | -2 I/O error | -3 path not valid UTF-8 | -4 card_dim differs from the file's | -5 bad header (not a
life store / other version) | -6 end_pos not monotone | -7 bad ptr | -8 too many tokens | -9 unknown id |
-10 output buffer too small | -11 bad card_dim or wrong query/card length | -12 store broken (earlier write/fsync
failed: no more writes, reopen it; after a failed periodic fsync the entry just written may still exist, check `ls_len`) |
-99 internal panic (caught).

## File format: `log.bin`
Header (16 B): `"LIFEST01"` | u32 version = 1 | u32 card_dim.
Record: u32 magic `0x4C465243` | u8 kind | u32 payload_len | payload | u32 crc32(kind || payload).
- kind 0 UNIT payload: id u64 | end_pos u64 | source u8 | salience u8 | flags u8 | ptr u64 | n_tokens u16 | tokens u16[n] | card i8[card_dim]
- kind 1 SALIENCE PATCH payload: id u64 | value u8   (payload_len = 9)

Open scans the whole file and stops at the first bad record: truncated, bad magic, payload_len > maximum or past EOF,
bad crc, unknown kind, wrong payload length, id != next dense id, end_pos going backwards, ptr >= id and != NONE,
or a patch for an unknown id. The file is then truncated (set_len + fsync) to the end of the last good record and the
dropped byte count is reported by `ls_dropped_bytes`. A file shorter than the header whose bytes are a prefix of the
expected header is treated as new (a crash while creating it). Each record is written with one `write_all`.
