# Baseline audit: D:\试验

Date: 2026-11-24
Baseline method: read-only source review plus independent line-level verification. No training or GPU benchmark was run for the archived baseline; the new-prototype section below records separate experiments.

## Fingerprinted baseline

| File | SHA-256 |
|---|---|
| `D:\试验\方程.txt` | `dc9a7324bc91bcf1882fba45799a84828ae584b52054569b5b912e00ca000e10` |
| `D:\试验\engine\src\net.rs` | `c2b25dea47de21a8b7be4a6321b435afdb5785cf0fe965de9fc7a2d8cc13aa05` |
| `D:\试验\engine\src\gpu18.rs` | `e9ad219ef90605d26f00372f7de4818acb4be4658d4c206c5611bc9755b858d4` |
| `D:\试验\engine\src\main.rs` | `ad653870ef6e9ade75fb8b0e6ea623b6142b779648468105c5d4f5ebbdcaea63` |
| `D:\试验\engine\src\tick18.wgsl` | `a79d986b8ee3cba666e5d02a7dbb4da17a1be16e8792333e09bc9ba3ab4a7cdf` |
| `D:\试验\life.json` | `b67c5499bc1f3a58c24f334cd45a11f5903fc3713ee09e96b22d0f722777a9a4` |
| `D:\试验\emergence.json` | `c43b65efb9c52bb14842192a0393c088a3b102c64d8fc405f7de2254b05a4276` |
| `D:\试验\real_world.txt` | `0947215ba885cbefc667a39380b52d2ffdcd645347769484693d65d6a300ee59` |

## Verified implementation deviations

1. **CPU gradients are not reset per window.**
   - `net.rs:376-396` clears `gw2`, pending credit, schedules and markers, but not `gw1`, `gb1`, or `gb2`.
   - `net.rs:537-546` marks touched cells using `sgw2`; `sw1` is allocated and cleared but never used.
   - `net.rs:544-564` accumulates `gw1/gb1/gb2`; `net.rs:611-629` applies them every window.
   - Consequence: historical gradients are reclipped and reapplied, contaminating parameter updates and `contrib`.

2. **The implementation is not exact BPTT as written.**
   - `方程.txt` §16 requires readout credit to be the actual readout-weight gradient.
   - `net.rs:143` defines feedback `B` as fixed at birth; `net.rs:212-217` initializes it randomly; no update path exists.
   - Readout `W2` is plastic (`net.rs:624-625`), so fixed random `B != V^T` in general.
   - Consequence: recurrent credit is a feedback-alignment approximation, not the exact gradient of the declared loss.

3. **v16b homeostasis is not implemented.**
   - `方程.txt:364-368` specifies: only when output variance `< 1e-4`, multiply `b2` by `0.98`; never amplify `W2`.
   - `net.rs:631-648` and `tick18.wgsl:446,480-485` instead clamp `b2` to `[-3,3]` unconditionally and leave `W2` untouched.
   - Consequence: code and blueprint differ; old v16b acceptance numbers cannot be attributed to this implementation.

4. **GPU `gb2` batch reduction is inconsistent.**
   - `tick18.wgsl:350-360` sums `gb2` over all clones.
   - `tick18.wgsl:374-385` divides groups 0-3 by batch, but not group 4.
   - Consequence: for `B>1`, the bias update is `B` times larger than the declared batch-mean rule.

5. **Training and measurement consume different byte timelines.**
   - `main.rs:378-380` trains on `window-1` transitions per block.
   - `main.rs:486-487` measures every adjacent held-out byte.
   - Consequence: the final byte of each training block is skipped as an input and the first byte of the next block is not predicted from the prior state.

6. **Checkpoint does not preserve the full stochastic/temporal state.**
   - `net.rs:900-1017` stores parameters, graph, clocks and counters but not RNG state, pending credit, eligibility state, event-queue origin or window tape.
   - `net.rs:1094` reseeds RNG from `seed + steps`.
   - Consequence: restore is state migration, not exact trajectory continuation.

7. **The reported GPU throughput includes deliberate sleep.**
   - `main.rs:186-190` defaults to `chunk=4`, `yield_ms=12`.
   - `gpu18.rs:397-421,424-435` sleeps between 32 submissions per batch.
   - A `B=256, T=64` batch contains 16 KiB of experience; 384 ms of sleep implies an upper bound near 0.041 MB/s before compute.
   - Consequence: 0.033 MB/s is not a clean measure of model compute throughput.

## Implications

- The existing negative result (`emergence.json`: 162.737 sparse held-out bits/byte vs bigram 4.821) is real for that saved state, but it does not isolate the mathematical route from these implementation deviations.
- A new minimal prototype must first establish blueprint-code parity, then rerun capability and performance measurements.
- Old `life.json` is a pathological baseline, not a starting checkpoint for the new prototype.

## Data and evaluation deviations

- `real_world.txt` is 1,000,000,000 bytes. The archived generator declares a 50/25/10/10/5 dialogue/code/novel/Chinese/math mix but performs no document deduplication (`_archive/python-version/corpus.py:80-99`).
- The 128 KiB held-out slice is `[997902848, 998033920)`, inside the 4 MiB tail reserve. There is no direct byte-index leakage, but long-line prefix duplication is substantial and the held-out head/tail are English code/API documentation rather than the declared mixed-domain distribution.
- The saved checkpoint has `b2` in `[-238.5000, 49.3868]`, outside the current source's `[-3,3]` clamp. Its timestamp precedes the latest CPU/GPU source changes, so it is an old-binary state.
- `free_generation` reports average Bernoulli-bit entropy before temperature scaling, not decoded-text entropy. Its 256-byte sample and fixed prefix cannot establish fluency.
- The unigram/bigram values in `emergence.json` are internally reproducible, but the ruler differs from training in window boundaries, cold-start state and precision.

## Deep audit decisions

- `D:\局部误差`: reuse leaky continuous state, local next-observation credit, and resource accounting. Do not inherit the old training stack or treat §41 as passed; its own roadmap still blocks implementation/training.
- `D:\嵌合`: the five online-model failures only show that those implementations lost to a hand-built lookup table; they do not falsify learnable representation. Reuse the consistency-trace insight and strict checkpoint lessons, not the 18-cell lookup table.
- `D:\智能涌现`: reuse conservation/energy accounting and precision layering. Its Vulkan f64 path is f32 in arithmetic, and the short run is not intelligence evidence.
- `D:\aimx`: reuse Vulkan engineering and benchmark instrumentation only. The snapshot lacks model weights, hardcodes `C:\aimx`, and its FTS5 memory is lexical recall rather than a cognitive core.

## GPU implementation audit

- Final release rerun on RX 6800 XT: 5/5 parity tests passed; maximum state relative error `1.80e-7`, maximum parameter relative error `4.00e-8`, maximum eligibility relative error `2.59e-7`.
- Kernel fusion reduced dispatches from 646 to 259 per window. Final throughput was `0.296225 MiB/s` at N=1024, T=64, batch=1; P95 was `3.4998 ms`.
- The throughput target of 0.25 MiB/s was met. The separate P95 <= 0.25 ms target was not met and remains a performance research item.

## New prototype findings

- **Growth probability scale:** applying a per-cell split probability independently to every eligible cell created positive-feedback cloning. The 100k sparse run grew from 1 to 1,532 cells without improving held-out CE over the 8-cell dense baseline. The formal path now divides by the number of eligible cells; a 64-cell/128-window regression produced one split. Split partitions recurrent/input contacts instead of duplicating them, adds zero-weight mother/daughter contacts so future gradients can learn cell-to-cell pathways without changing the instant readout, and resets both lineages' ages. The first connected variant still reached 37,249 edges at 193 cells; contact partitioning is the sparse fix. At 1.1M events the partitioned variant had 424 recurrent edges, 16 input contacts, 142 cells, 3.41 s for the resumed 1M events, and valid CE 7.0199 versus 7.1556 for the disconnected covered-input baseline.
- **Input observability:** one birth cell with two random contacts per modality permanently omitted six byte dimensions because splitting only copied contacts. Birth now guarantees at least one contact per input dimension.
- **Birth saturation:** `b ~ +/-U(0.8,1.2)` pushed `tanh` into a near-constant regime. Birth now samples `theta ~ U(0.02,0.2)` then `b ~ +/-U(theta+0.05,0.4)`, guaranteeing a first-due spark without saturation.
- **Bias homeostasis conflict:** calling low-variance output-bias decay in formal training prevented unigram calibration. The function remains as a control API but is no longer called by `Life::finish_window`.
- **Corpus scope:** `data/manifest.json` is a verified smoke subset (`full_build_ready=false`, `status=pass_with_warnings`), not a full knowledge-base build. Results must not be extrapolated to all D-drive corpora.
- **Overfitting and early stop:** the full 17.65M-event run reached valid CE 7.2301, worse than the 1.115M-event checkpoint at 6.9954. The selected early-stop model has 142 cells/424 recurrent edges and diagnostic test CE 6.9300, but still loses to unigram (6.1833 test) and bigram (4.0937 test). More training and more cells are not evidence of stronger learning.
