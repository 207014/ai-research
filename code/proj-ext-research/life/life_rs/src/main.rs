#![recursion_limit = "512"]
use life_rs::model;

use burn::backend::{Autodiff, Wgpu};
use burn::module::AutodiffModule;
use burn::optim::{AdamWConfig, GradientsParams, Optimizer};
use burn::prelude::*;
use burn::tensor::activation;
use model::{CoreConfig, CoreModel};
use std::time::Instant;

type Inner = burn::backend::wgpu::CubeBackend<burn::backend::wgpu::WgpuRuntime, f32, i32, u32>;
type B = Autodiff<Inner, burn_autodiff::checkpoint::strategy::BalancedCheckpointing>;

/// 显存池配置：与 examples/bench.rs 同一套（实测 B32 可跑）。
fn mem_config() -> cubecl_runtime::memory_management::MemoryConfiguration {
    use cubecl_runtime::memory_management::{MemoryConfiguration, MemoryPoolOptions, PoolType};
    const MB: u64 = 1024 * 1024;
    MemoryConfiguration::Custom {
        pool_options: vec![
            MemoryPoolOptions { pool_type: PoolType::ExclusivePages { max_alloc_size: 0 }, dealloc_period: None },
            MemoryPoolOptions { pool_type: PoolType::SlicedPages { page_size: 32 * MB, max_slice_size: 4 * MB }, dealloc_period: None },
            MemoryPoolOptions { pool_type: PoolType::SlicedPages { page_size: 128 * MB, max_slice_size: 32 * MB }, dealloc_period: None },
            MemoryPoolOptions { pool_type: PoolType::SlicedPages { page_size: 512 * MB, max_slice_size: 512 * MB }, dealloc_period: None },
            MemoryPoolOptions { pool_type: PoolType::SlicedPages { page_size: 1536 * MB, max_slice_size: 1536 * MB }, dealloc_period: None },
        ],
    }
}

fn device() -> burn::backend::wgpu::WgpuDevice {
    use burn::backend::wgpu::{graphics::AutoGraphicsApi, init_device, init_setup, RuntimeOptions};
    let dev = burn::backend::wgpu::WgpuDevice::DiscreteGpu(0);
    let setup = init_setup::<AutoGraphicsApi>(
        &dev,
        RuntimeOptions { memory_config: mem_config(), ..Default::default() },
    );
    init_device(setup, RuntimeOptions { memory_config: mem_config(), ..Default::default() })
}

fn main() {
    let device = device();
    let d: usize = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(1024);
    let layers: usize = std::env::args().nth(2).and_then(|s| s.parse().ok()).unwrap_or(8);
    let steps: usize = std::env::args().nth(3).and_then(|s| s.parse().ok()).unwrap_or(2000);
    let batch: usize = std::env::args().nth(4).and_then(|s| s.parse().ok()).unwrap_or(16);
    let tlen: usize = std::env::args().nth(5).and_then(|s| s.parse().ok()).unwrap_or(128);
    let bin_path = std::env::args().nth(6)
        .unwrap_or_else(|| r"C:\权重研究\reverse_35b\pretrain_ids.bin".to_string());
    let vocab: usize = 32284;

    // 读预编码 token ids（np.int32 小端）
    let bytes = std::fs::read(&bin_path).expect("read pretrain_ids.bin");
    let ids_all: Vec<i32> = bytes.chunks_exact(4)
        .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    let n = ids_all.len();
    if n < tlen + 2 { panic!("ids too short: {}", n); }
    let n_train = (n as f64 * 0.98) as usize;

    let cfg = CoreConfig { vocab_size: vocab, d, n_layers: layers, heads: d / 128, dk: 128, dv: 128,
        conv_k: 4, chunk: 64, ffn: d * 2, n_lo: 0, beta_max: 2.0 };
    let mut model = CoreModel::<B>::init(&cfg, &device);
    // 先编：加载编入的 emb（认字坐标），再训练
    let emb_path = std::env::args().nth(7)
        .unwrap_or_else(|| r"C:\权重研究\reverse_35b\compiled_emb.bin".to_string());
    if std::path::Path::new(&emb_path).exists() {
        let eb = std::fs::read(&emb_path).expect("read compiled emb");
        let ef: Vec<f32> = eb.chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        model.load_emb(&ef, vocab, d, &device);
        println!("loaded compiled emb {} floats", ef.len());
    }
    // 先编：加载编入的 MLP 知识（正负拆分）
    let mlp_path = std::env::args().nth(8)
        .unwrap_or_else(|| r"C:\权重研究\reverse_35b\compiled_mlp.bin".to_string());
    if std::path::Path::new(&mlp_path).exists() {
        let mb = std::fs::read(&mlp_path).expect("read compiled mlp");
        let mf: Vec<f32> = mb.chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        let up_n = d * (d * 2);
        let (up, down) = mf.split_at(up_n);
        model.load_mlp(up, down, d, d * 2, &device);
        println!("loaded compiled mlp knowledge");
    }
    let mut optim = AdamWConfig::new().with_weight_decay(0.1).init::<B, CoreModel<B>>();
    println!("GPU lang d{d}/{layers}L vocab{vocab} steps{steps} B{batch} T{tlen} ids{n} train{n_train}");
    let t0 = Instant::now();

    for step in 0..steps {
        let mut ids = vec![0i32; batch * tlen];
        let mut tgt = vec![0i32; batch * tlen];
        for bi in 0..batch {
            let off = ((step * batch + bi) * 7919 + bi * 131) % (n_train - tlen - 1);
            for ti in 0..tlen {
                ids[bi * tlen + ti] = ids_all[off + ti];
                tgt[bi * tlen + ti] = ids_all[off + ti + 1];
            }
        }
        let x = Tensor::<B, 1, Int>::from_data(ids.as_slice(), &device).reshape([batch, tlen]);
        let y = Tensor::<B, 1, Int>::from_data(tgt.as_slice(), &device).reshape([batch * tlen]);
        let logits = model.forward_fused(x).reshape([batch * tlen, vocab]);
        let logp = activation::log_softmax(logits, 1);
        let nll = -logp.gather(1, y.reshape([batch * tlen, 1])).reshape([batch * tlen]);
        let loss = nll.mean();
        let gp = GradientsParams::from_grads(loss.backward(), &model);
        model = optim.step(3e-5, model, gp);
        if step < 5 || (step + 1) % 100 == 0 {
            println!("step{} loss={:.3} ({:.0}s)", step + 1,
                loss.into_data().iter::<f32>().next().unwrap(), t0.elapsed().as_secs_f64());
        }
    }

    // held-out 语言损失
    let model_valid = model.valid();
    let nb = 20;
    let mut tot = 0.0f32;
    for ei in 0..nb {
        let off = n_train + ei * tlen;
        if off + tlen + 1 >= n { break; }
        let ids: Vec<i32> = (0..tlen).map(|t| ids_all[off + t]).collect();
        let tgt: Vec<i32> = (0..tlen).map(|t| ids_all[off + t + 1]).collect();
        let x = Tensor::<Inner, 1, Int>::from_data(ids.as_slice(), &device).reshape([1, tlen]);
        let y = Tensor::<Inner, 1, Int>::from_data(tgt.as_slice(), &device).reshape([tlen]);
        let logits = model_valid.forward_fused(x).reshape([tlen, vocab]);
        let logp = activation::log_softmax(logits, 1);
        let nll = -logp.gather(1, y.reshape([tlen, 1])).reshape([tlen]);
        tot += nll.mean().into_data().iter::<f32>().next().unwrap();
    }
    println!("held-out loss={:.3} ppl={:.1} ({:.0}s)",
        tot / nb as f32, (tot / nb as f32).exp(), t0.elapsed().as_secs_f64());
}
