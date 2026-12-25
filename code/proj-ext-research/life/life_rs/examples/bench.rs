//! Benchmark + numerical-equivalence harness for the delta fused kernels.
//! Uses the raw cube backend (no burn-fusion) with a corrected memory-pool
//! configuration (the stock 2 GB pages fail to allocate on this Vulkan driver).
//!
//! Usage:
//!   bench.exe check                 -> fused tri_inv vs burn reference (fwd+bwd)
//!   bench.exe bench D L STEPS FUSED -> throughput (FUSED=0 burn ops, 1 fused)

use burn::backend::wgpu::{
    graphics::AutoGraphicsApi, init_device, init_setup, CubeBackend, RuntimeOptions, WgpuDevice,
    WgpuRuntime,
};
use burn::backend::Autodiff;
use burn::optim::{AdamWConfig, GradientsParams, Optimizer};
use burn::prelude::*;
use burn::tensor::activation;
use cubecl_runtime::memory_management::{MemoryConfiguration, MemoryPoolOptions, PoolType};
use life_rs::fused;
use life_rs::model::{CoreConfig, CoreModel};
use std::time::Instant;

type Inner = CubeBackend<WgpuRuntime, f32, i32, u32>;
type B = Autodiff<Inner>;

fn mem_config() -> MemoryConfiguration {
    const MB: u64 = 1024 * 1024;
    MemoryConfiguration::Custom {
        pool_options: vec![
            MemoryPoolOptions { pool_type: PoolType::ExclusivePages { max_alloc_size: 0 }, dealloc_period: None },
            MemoryPoolOptions { pool_type: PoolType::SlicedPages { page_size: 32 * MB, max_slice_size: 4 * MB }, dealloc_period: None },
            MemoryPoolOptions { pool_type: PoolType::SlicedPages { page_size: 128 * MB, max_slice_size: 32 * MB }, dealloc_period: None },
            MemoryPoolOptions { pool_type: PoolType::SlicedPages { page_size: 512 * MB, max_slice_size: 512 * MB }, dealloc_period: None },
            // 1GB 档：d1536 的优化器状态（130M 参数 × m/v 两份 ≈ 1.04GB）单块就要这么大，
            // 512MB 档装不下（实测 "No pool handles allocation of size 1061158912"）。
            // 注：2GB 大页曾因碎片 OOM（vendor patch 限 256MB 页根治），1GB 是否重演碎片需实测。
            MemoryPoolOptions { pool_type: PoolType::SlicedPages { page_size: 1024 * MB, max_slice_size: 1024 * MB }, dealloc_period: None },
        ],
    }
}

fn device() -> WgpuDevice {
    let dev = WgpuDevice::DiscreteGpu(0);
    let setup = init_setup::<AutoGraphicsApi>(
        &dev,
        RuntimeOptions { memory_config: mem_config(), ..Default::default() },
    );
    init_device(setup, RuntimeOptions { memory_config: mem_config(), ..Default::default() })
}

// Reference (I-A)^-1 via repeated squaring — identical to model.rs::tri_inv.
fn tri_inv_burn<Bk: Backend>(a: Tensor<Bk, 5>, c: usize) -> Tensor<Bk, 5> {
    let device = a.device();
    let sh = a.shape().dims;
    let eye = Tensor::<Bk, 2>::eye(c, &device)
        .unsqueeze::<5>()
        .repeat_dim(0, sh[0]).repeat_dim(1, sh[1]).repeat_dim(2, sh[2]);
    let mut result = eye.clone() + a.clone();
    let mut ap = a.clone();
    let mut k = 2;
    while k < c {
        ap = ap.clone().matmul(ap.clone());
        result = result.matmul(eye.clone() + ap.clone());
        k *= 2;
    }
    result
}

fn make_a(dev: &WgpuDevice, batch: usize, h: usize, n: usize, c: usize) -> Tensor<B, 5> {
    // strictly-lower-triangular nilpotent A with bounded entries (like the delta law).
    let mut data = vec![0f32; batch * h * n * c * c];
    let mut seed = 12345u64;
    let mut rnd = || { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); ((seed >> 33) as f32 / u32::MAX as f32) * 0.1 - 0.05 };
    for b in 0..batch { for hh in 0..h { for ni in 0..n {
        for i in 0..c { for j in 0..i {
            data[((((b * h + hh) * n + ni) * c + i) * c) + j] = rnd();
        }}
    }}}
    Tensor::<B, 1>::from_data(data.as_slice(), dev).reshape([batch, h, n, c, c])
}

fn check() {
    let dev = device();
    B::seed(7);
    let (batch, h, n, c) = (2, 2, 2, 64);
    let a = make_a(&dev, batch, h, n, c);

    // forward equivalence
    let tb = tri_inv_burn(a.clone(), c);
    let tf = fused::tri_inv(a.clone(), c);
    let fdiff = (tb.clone() - tf.clone()).abs().max().into_scalar();
    let tmax = tb.clone().abs().max().into_scalar();
    println!("[tri_inv forward] max|T_burn - T_fused| = {:.3e}  (max|T|={:.3})", fdiff, tmax);

    // backward equivalence: loss = sum(T * W), grad_A = T^T W T^T
    let w = Tensor::<B, 5>::random([batch, h, n, c, c], burn::tensor::Distribution::Uniform(-1.0, 1.0), &dev);
    let a1 = a.clone().require_grad();
    let lb = (tri_inv_burn(a1.clone(), c) * w.clone()).sum();
    let g1 = lb.backward();
    let ga_b = a1.grad(&g1).unwrap();

    let a2 = a.clone().require_grad();
    let lf = (fused::tri_inv(a2.clone(), c) * w.clone()).sum();
    let g2 = lf.backward();
    let ga_f = a2.grad(&g2).unwrap();

    let bdiff = (ga_b.clone() - ga_f.clone()).abs().max().into_scalar();
    let bmax = ga_b.abs().max().into_scalar();
    println!("[tri_inv backward] max|gradA_burn - gradA_fused| = {:.3e}  (max|gradA|={:.3})", bdiff, bmax);
    println!("CHECK {}", if fdiff < 2e-3 && bdiff < 2e-3 { "PASS" } else { "FAIL" });
}

const CHARS: &str = "0123456789+-×÷^=？。()fx.";
fn cid(c: char) -> i32 { CHARS.chars().position(|x| x == c).unwrap() as i32 }
fn encode(s: &str) -> Vec<i32> { s.chars().map(cid).collect() }
fn problem(rng: &mut impl rand::Rng, max_nd: u32) -> (String, String) {
    let nd = rng.gen_range(1..=max_nd);
    let lo = 10i64.pow(nd - 1); let hi = 10i64.pow(nd) - 1;
    let a = rng.gen_range(lo..=hi); let b = rng.gen_range(lo..=hi);
    let kind = rng.gen_range(0..8);
    let (q, ans) = match kind {
        0 => (format!("{a}+{b}"), a + b),
        1 => { let (a, b) = (a.max(b), a.min(b)); (format!("{a}-{b}"), a - b) }
        2 => { let (a, b) = (a.max(b), a.min(b)); (format!("{a}×{b}"), a * b) }
        3 => { let k = rng.gen_range(2..=12); let bb = rng.gen_range(2..=12); (format!("{}÷{bb}", k * bb), k) }
        4 => { let c = rng.gen_range(2..=9); let (a, b) = (rng.gen_range(2..=20), rng.gen_range(2..=20)); (format!("({a}+{b})×{c}"), a * b + c) }
        5 => { let (a, b, c) = (rng.gen_range(2..=12), rng.gen_range(2..=12), rng.gen_range(2..=20)); (format!("{a}×{b}+{c}"), a * b + c) }
        6 => { let a = rng.gen_range(2..=25); (format!("{a}^2"), a * a) }
        _ => { let (a, b, n) = (rng.gen_range(2..=9), rng.gen_range(1..=9), rng.gen_range(2..=12)); (format!("f(x)={a}x+{b}.f({n})"), a * n + b) }
    };
    (q, ans.to_string())
}

fn bench(d: usize, layers: usize, steps: usize, use_fused: bool, batch: usize, tlen: usize) {
    let dev = device();
    B::seed(7);
    let vocab = CHARS.chars().count();
    let cfg = CoreConfig { vocab_size: vocab, d, n_layers: layers, heads: d / 128, dk: 128, dv: 128,
        conv_k: 4, chunk: 64, ffn: d * 2, n_lo: 0, beta_max: 2.0 };
    let mut model = CoreModel::<B>::init(&cfg, &dev);
    let mut optim = AdamWConfig::new().with_weight_decay(0.1).init::<B, CoreModel<B>>();
    let mut rng = rand::thread_rng();
    println!("bench d{d}/{layers}L steps{steps} batch{batch} tlen{tlen} fused={use_fused} (cube backend, no burn-fusion)");
    let t0 = Instant::now();
    let mut last = Instant::now();
    for step in 0..steps {
        let mut ids = vec![0i32; batch * tlen];
        let mut tgt = vec![0i32; batch * tlen];
        let mut mask = vec![false; batch * tlen];
        for bi in 0..batch {
            let (q, ans) = problem(&mut rng, 3);
            let seq = encode(&format!("{q}=？{ans}。"));
            let qmark = encode(&format!("{q}=？")).len();
            for (ti, &tok) in seq.iter().enumerate().take((tlen - 1).min(seq.len().saturating_sub(1))) {
                ids[bi * tlen + ti] = tok;
                tgt[bi * tlen + ti] = seq[ti + 1];
                if ti + 1 >= qmark { mask[bi * tlen + ti] = true; }
            }
        }
        let x = Tensor::<B, 1, Int>::from_data(ids.as_slice(), &dev).reshape([batch, tlen]);
        let y = Tensor::<B, 1, Int>::from_data(tgt.as_slice(), &dev).reshape([batch * tlen]);
        let m = Tensor::<B, 1, Bool>::from_data(mask.as_slice(), &dev);
        let logits = if use_fused { model.forward_fused(x) } else { model.forward(x) }.reshape([batch * tlen, vocab]);
        let logp = activation::log_softmax(logits, 1);
        let nll = -logp.gather(1, y.reshape([batch * tlen, 1])).reshape([batch * tlen]);
        let mf = m.float();
        let loss = (nll * mf.clone()).sum() / mf.sum();
        let gp = GradientsParams::from_grads(loss.backward(), &model);
        model = optim.step(1e-3, model, gp);
        if (step + 1) % 100 == 0 {
            let dt = last.elapsed().as_secs_f64();
            let toks = (batch * tlen * 100) as f64;
            println!("step{} loss={:.3} tok/s={:.0} (100-step {:.1}s)", step + 1,
                loss.into_data().iter::<f32>().next().unwrap(), toks / dt, dt);
            last = Instant::now();
        }
    }
    let total = t0.elapsed().as_secs_f64();
    println!("TOTAL fused={use_fused} steps{steps} {:.1}s avg_tok/s={:.0}", total, (batch * tlen * steps) as f64 / total);
}

fn tri_bench(batch: usize, iters: usize) {
    let dev = device();
    B::seed(7);
    let (h, n, c) = (6usize, 2usize, 64usize);
    let tiles = batch * h * n;
    let a = make_a(&dev, batch, h, n, c);
    let w = Tensor::<B, 5>::random([batch, h, n, c, c], burn::tensor::Distribution::Uniform(-1.0, 1.0), &dev);
    println!("tri_bench tiles={tiles} (batch{batch} h{h} n{n} c{c}) iters={iters}: forward+backward of (I-A)^-1");

    // burn reference (repeated squaring)
    let t0 = Instant::now();
    let mut acc = 0f32;
    for _ in 0..iters {
        let a2 = a.clone().require_grad();
        let t = tri_inv_burn(a2.clone(), c);
        let loss = (t * w.clone()).sum();
        let g = loss.backward();
        let ga = a2.grad(&g).unwrap();
        acc += ga.sum().into_scalar(); // force sync, bound memory
    }
    let dt_burn = t0.elapsed().as_secs_f64();

    // fused kernel
    let t1 = Instant::now();
    let mut acc2 = 0f32;
    for _ in 0..iters {
        let a2 = a.clone().require_grad();
        let t = fused::tri_inv(a2.clone(), c);
        let loss = (t * w.clone()).sum();
        let g = loss.backward();
        let ga = a2.grad(&g).unwrap();
        acc2 += ga.sum().into_scalar();
    }
    let dt_fused = t1.elapsed().as_secs_f64();

    println!("burn  {:.1} ms/iter (fwd+bwd)  [acc={:.3}]", dt_burn / iters as f64 * 1e3, acc);
    println!("fused {:.1} ms/iter (fwd+bwd)  [acc={:.3}]", dt_fused / iters as f64 * 1e3, acc2);
    println!("tri_inv speedup = {:.2}x", dt_burn / dt_fused);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mode = args.get(1).map(|s| s.as_str()).unwrap_or("check");
    match mode {
        "check" => check(),
        "tri" => {
            let batch: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(8);
            let iters: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(30);
            tri_bench(batch, iters);
        }
        "bench" => {
            let d: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(768);
            let l: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(8);
            let s: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(300);
            let f: usize = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(1);
            let batch: usize = args.get(6).and_then(|s| s.parse().ok()).unwrap_or(32);
            let tlen: usize = args.get(7).and_then(|s| s.parse().ok()).unwrap_or(128);
            bench(d, l, s, f != 0, batch, tlen);
        }
        _ => println!("unknown mode {mode}"),
    }
}