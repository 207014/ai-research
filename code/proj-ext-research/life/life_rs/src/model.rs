//! 统一核心 burn 实现（忠实移植 life/core，chunk 并行形，GPU 通用后端）。
//! delta 写律 + MLP 基质 + 短 conv + softplus 输入依赖衰减 + 冻结坐标。数学同 30号§6.1。
use burn::module::Param;
use burn::nn::conv::{Conv1d, Conv1dConfig};
use burn::nn::{Embedding, EmbeddingConfig, Linear, LinearConfig, RmsNorm, RmsNormConfig};
use burn::prelude::*;
use burn::tensor::activation;

use crate::fused::{self, FusedOps};

fn softplus<B: Backend, const D: usize>(x: Tensor<B, D>) -> Tensor<B, D> {
    x.clone().clamp_min(0.0) + (-x.abs()).exp().log1p()
}

// (I-A)^-1 = Σ_{i=0}^{C-1} A^i（A 严格下三角 nilpotent）。Horner 累加 result=I+A·result：
// 中间 result 是有界部分和，训练中 A 增大也不溢出（重复平方中间幂会溢出→NaN）。
fn tri_inv<B: Backend>(a: Tensor<B, 5>, c: usize) -> Tensor<B, 5> {
    let device = a.device();
    let sh = a.shape().dims;
    let eye = Tensor::<B, 2>::eye(c, &device)
        .unsqueeze::<5>()
        .repeat_dim(0, sh[0]).repeat_dim(1, sh[1]).repeat_dim(2, sh[2]);
    let mut result = eye.clone();
    for _ in 0..c - 1 {
        result = eye.clone() + a.clone().matmul(result);
    }
    result
}

#[derive(Config, Debug)]
pub struct CoreConfig {
    pub vocab_size: usize,
    pub d: usize,
    pub n_layers: usize,
    pub heads: usize,
    pub dk: usize,
    pub dv: usize,
    pub conv_k: usize,
    pub chunk: usize,
    pub ffn: usize,
    pub n_lo: usize,
    #[config(default = 2.0)]
    pub beta_max: f32,
}

#[derive(Module, Debug)]
pub struct DeltaLayer<B: Backend> {
    /// q/k/v 合成一个投影（d -> h*(2dk+dv)），替代原来 3 个 matmul + 1 次 cat。
    /// 输出通道顺序保持 q,k,v，与下面的 slice 切分一致；数学等价（任一线性映射 d->cch 都可视为三个堆叠映射）。
    wqkv: Linear<B>,
    wb: Linear<B>,
    wa: Linear<B>,
    wg: Linear<B>,
    wo: Linear<B>,
    conv: Conv1d<B>,
    a_log: Param<Tensor<B, 1>>,
    dt_bias: Param<Tensor<B, 1>>,
    norm: RmsNorm<B>,
    up: Linear<B>,
    down: Linear<B>,
    /// chunk 掩码常量（c×c，与训练无关）。缓存成参数，省每层 3 次 ones+triu/tril（6 次派单/层）。
    /// require_grad=false：只作常量参与广播，不进优化器。
    /// 必须 detach：triu/tril 输出是非叶子张量，`Param::from_tensor` 内部调 `require_grad()` 会 panic。
    cum: Param<Tensor<B, 2>>,
    ml: Param<Tensor<B, 2>>,
    ms: Param<Tensor<B, 2>>,
    h: usize,
    dk: usize,
    dv: usize,
    chunk: usize,
    beta_max: f32,
}

impl<B: Backend> DeltaLayer<B> {
    pub fn init(cfg: &CoreConfig, device: &B::Device) -> Self {
        let (d, h, dk, dv) = (cfg.d, cfg.heads, cfg.dk, cfg.dv);
        let cch = h * (2 * dk + dv);
        let c = cfg.chunk;
        let hl = 4.0f32;
        let a_log = Tensor::<B, 1>::full([h], (2.0f32.ln() / hl).ln(), device);
        let ones = Tensor::<B, 2>::ones([c, c], device);
        Self {
            wqkv: LinearConfig::new(d, cch).with_bias(false).init(device),
            wb: LinearConfig::new(d, h).init(device),
            wa: LinearConfig::new(d, h).init(device),
            wg: LinearConfig::new(d, h * dv).with_bias(false).init(device),
            wo: LinearConfig::new(h * dv, d).with_bias(false).init(device),
            conv: Conv1dConfig::new(cch, cch, cfg.conv_k).with_groups(cch).with_bias(false).init(device),
            a_log: Param::from_tensor(a_log),
            dt_bias: Param::from_tensor(Tensor::full([h], 0.5413, device)),
            norm: RmsNormConfig::new(d).init(device),
            up: LinearConfig::new(d, cfg.ffn).init(device),
            down: LinearConfig::new(cfg.ffn, d).init(device),
            cum: Param::from_tensor(ones.clone().triu(0).detach()).set_require_grad(false),
            ml: Param::from_tensor(ones.clone().tril(0).detach()).set_require_grad(false),
            ms: Param::from_tensor(ones.tril(-1).detach()).set_require_grad(false),
            h, dk, dv, chunk: c, beta_max: cfg.beta_max,
        }
    }

    /// 共享前向体。`inv` 决定 (I-A)^-1 用 burn 参考实现还是融合核。
    /// 两条路径共用一份实现，避免各写一遍而走样（历史上 forward / forward_fused 需人工同步）。
    fn body<F>(&self, x: Tensor<B, 3>, inv: F) -> Tensor<B, 3>
    where
        F: Fn(Tensor<B, 5>, usize) -> Tensor<B, 5>,
    {
        let device = x.device();
        let sh = x.shape().dims;
        let (batch, tlen) = (sh[0], sh[1]);
        let (h, dk, dv, c) = (self.h, self.dk, self.dv, self.chunk);
        let n = tlen / c;
        // 派单优化①：q/k/v 合成一次投影（原 3 matmul + 1 cat）
        let qkv = self.wqkv.forward(x.clone());
        // 因果 depthwise conv：左 pad conv_k-1=3 保 T
        let cch = qkv.shape().dims[2];
        let qkv_t = qkv.swap_dims(1, 2);
        let pad = Tensor::<B, 3>::zeros([batch, cch, 3], &device);
        let qkv = activation::silu(self.conv.forward(Tensor::cat(vec![pad, qkv_t], 2)).swap_dims(1, 2));
        let split = h * dk;
        let q = qkv.clone().slice([0..batch, 0..tlen, 0..split]).reshape([batch, n, c, h, dk]).swap_dims(1, 3).swap_dims(2, 3);
        let k = qkv.clone().slice([0..batch, 0..tlen, split..2 * split]).reshape([batch, n, c, h, dk]).swap_dims(1, 3).swap_dims(2, 3);
        let v = qkv.slice([0..batch, 0..tlen, 2 * split..2 * split + h * dv]).reshape([batch, n, c, h, dv]).swap_dims(1, 3).swap_dims(2, 3);
        let qn = q.clone().powf_scalar(2.0).sum_dim(4).sqrt();
        let q = (q / (qn + 1e-6)) * (dk as f32).powf(-0.5);
        let kn = k.clone().powf_scalar(2.0).sum_dim(4).sqrt();
        let k = k / (kn + 1e-6);
        let beta = activation::sigmoid(self.wb.forward(x.clone())).reshape([batch, n, c, h]).swap_dims(1, 3).swap_dims(2, 3) * self.beta_max;
        let g = (-self.a_log.val().reshape([1, 1, h]).exp()) * softplus(self.wa.forward(x.clone()) + self.dt_bias.val().reshape([1, 1, h]));
        let g = g.reshape([batch, n, c, h]).swap_dims(1, 3).swap_dims(2, 3);
        let kb = k.clone() * beta.clone().unsqueeze_dim::<5>(4);
        let vb = v.clone() * beta.unsqueeze_dim::<5>(4);
        // 派单优化②：掩码常量从参数取（原每层 3 次 ones + triu/tril）
        let gc = g.matmul(self.cum.val().unsqueeze::<4>());
        let ml = self.ml.val().unsqueeze::<5>();
        let ms = self.ms.val().unsqueeze::<5>();
        let decay = (gc.clone().unsqueeze_dim::<5>(4) - gc.clone().unsqueeze_dim::<5>(3)).mul(ml.clone()).exp().mul(ml.clone());
        let a = -(kb.clone().matmul(k.clone().swap_dims(3, 4))).mul(decay.clone()).mul(ms);
        let tm = inv(a, c);
        let u = tm.clone().matmul(vb);
        let w = tm.matmul(kb * gc.clone().exp().unsqueeze_dim::<5>(4));
        // 派单优化③：与快权重 S 无关的量全部按 n 批处理，移出 chunk 循环
        //   attn_all [b,h,n,c,c]  = (q kᵀ) ⊙ decay ⊙ ml
        //   qs_all   [b,h,n,c,dk] = q ⊙ exp(gc)
        //   ks_all   [b,h,n,c,dk] = k ⊙ exp(last - gc)
        let attn_all = (q.clone().matmul(k.clone().swap_dims(3, 4))).mul(decay).mul(ml);
        let qs_all = q * gc.clone().exp().unsqueeze_dim::<5>(4);
        let last_all = gc.clone().slice([0..batch, 0..h, 0..n, c - 1..c]); // [b,h,n,1]
        let ks_all = k * (last_all.clone().unsqueeze_dim::<5>(3) - gc.unsqueeze_dim::<5>(4)).exp();
        let mut s = Tensor::<B, 4>::zeros([batch, h, dk, dv], &device);
        let mut outs = Vec::with_capacity(n);
        for ni in 0..n {
            let qs = qs_all.clone().slice([0..batch, 0..h, ni..ni + 1, 0..c, 0..dk]).reshape([batch, h, c, dk]);
            let ks = ks_all.clone().slice([0..batch, 0..h, ni..ni + 1, 0..c, 0..dk]).reshape([batch, h, c, dk]);
            let an = attn_all.clone().slice([0..batch, 0..h, ni..ni + 1, 0..c, 0..c]).reshape([batch, h, c, c]);
            let un = u.clone().slice([0..batch, 0..h, ni..ni + 1, 0..c, 0..dv]).reshape([batch, h, c, dv]);
            let wn = w.clone().slice([0..batch, 0..h, ni..ni + 1, 0..c, 0..dk]).reshape([batch, h, c, dk]);
            let last = last_all.clone().slice([0..batch, 0..h, ni..ni + 1]).reshape([batch, h, 1]);
            let vnew = un - wn.matmul(s.clone());
            let on = qs.matmul(s.clone()) + an.matmul(vnew.clone());
            s = s.clone() * last.clone().exp().unsqueeze_dim::<4>(3)
                + ks.swap_dims(2, 3).matmul(vnew);
            outs.push(on.unsqueeze_dim::<5>(2));
        }
        let o = Tensor::cat(outs, 2).reshape([batch, tlen, h * dv]);
        let gate = activation::sigmoid(self.wg.forward(x.clone()));
        let x = x + self.wo.forward(o * gate);
        let m = activation::relu(self.up.forward(self.norm.forward(x.clone())));
        x + self.down.forward(m)
    }

    /// x [B,T,d] -> [B,T,d]，chunk 并行形（批量训练）。tri_inv 用 burn 参考实现（Horner 累加）。
    pub fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        self.body(x, tri_inv::<B>)
    }

    /// 融合变体：与 `forward` 数学完全相同，只是 (I-A)^-1 由自定义核一次算完（替代 ~10 次 matmul）。
    /// 需要后端实现 `FusedOps`（cube 后端 + autodiff）。
    pub fn forward_fused(&self, x: Tensor<B, 3>) -> Tensor<B, 3>
    where
        B: FusedOps,
    {
        self.body(x, fused::tri_inv::<B>)
    }
}

#[derive(Module, Debug)]
pub struct CoreModel<B: Backend> {
    emb: Embedding<B>,
    layers: Vec<DeltaLayer<B>>,
    fnorm: RmsNorm<B>,
    head: Linear<B>,
    d: usize,
}

impl<B: Backend> CoreModel<B> {
    pub fn init(cfg: &CoreConfig, device: &B::Device) -> Self {
        let layers = (0..cfg.n_layers).map(|_| DeltaLayer::init(cfg, device)).collect();
        let emb = EmbeddingConfig::new(cfg.vocab_size, cfg.d)
            .with_initializer(burn::nn::Initializer::Normal { mean: 0.0, std: (cfg.d as f64).powf(-0.5) })
            .init(device);
        // 字典(emb)与笔(head)分离：字典冻结保认字坐标一生有效，笔终身可训。
        // 绑在一起时冻字典会连带冻死读出（随机投影永不学）——这是代码事实；
        // 「冻字典→grok 差」则是 seed0 单点，3 种子核验不成立（40号 §五），勿当配置级事实。
        // 笔从字典克隆起步=保函数（此刻与绑定版逐位等价）。同步 life/core/model.py。
        // detach 必需：`emb.weight.val().transpose()` 是非叶子张量，而 `Param::from_tensor` 内部调
        // `require_grad()`，对非叶子会 panic（vendor/burn-autodiff/src/tensor.rs:86
        // "Can't convert a non leaf tensor into a tracked tensor"）。加 detach 前本文件从未成功运行过。
        let head = Linear { weight: Param::from_tensor(emb.weight.val().swap_dims(0, 1).detach()), bias: None };
        Self {
            emb,
            layers,
            fnorm: RmsNormConfig::new(cfg.d).init(device),
            head,
            d: cfg.d,
        }
    }

    /// 加载编入的 emb 权重（先编再训练）。data 为 [vocab*d] f32。
    pub fn load_emb(&mut self, data: &[f32], vocab: usize, d: usize, device: &B::Device) {
        let t = Tensor::<B, 1>::from_floats(data, device).reshape([vocab, d]);
        self.emb.weight = Param::from_tensor(t);
        // head 同步从 emb 起步（保函数）
        self.head.weight = Param::from_tensor(self.emb.weight.val().swap_dims(0, 1).detach());
    }

    /// 加载编入的 MLP 知识（正负拆分 up/down），写入所有层的 MLP。
    pub fn load_mlp(&mut self, up: &[f32], down: &[f32], d: usize, ffn: usize, device: &B::Device) {
        let ut = Tensor::<B, 1>::from_floats(up, device).reshape([d, ffn]);
        let dt = Tensor::<B, 1>::from_floats(down, device).reshape([ffn, d]);
        for ly in &mut self.layers {
            ly.up.weight = Param::from_tensor(ut.clone());
            ly.down.weight = Param::from_tensor(dt.clone());
        }
    }

    /// ids [B,T] (int) -> logits [B,T,V]。
    pub fn forward(&self, ids: Tensor<B, 2, Int>) -> Tensor<B, 3> {
        let mut x = self.emb.forward(ids); // [B,T,d]
        for ly in &self.layers {
            x = ly.forward(x);
        }
        let x = self.fnorm.forward(x);
        self.head.forward(x) // 独立读出（笔），非绑定 [B,T,V]
    }

    /// Fused variant of `forward` (delta tri_inv computed by custom kernel).
    pub fn forward_fused(&self, ids: Tensor<B, 2, Int>) -> Tensor<B, 3>
    where
        B: FusedOps,
    {
        let mut x = self.emb.forward(ids);
        for ly in &self.layers {
            x = ly.forward_fused(x);
        }
        let x = self.fnorm.forward(x);
        self.head.forward(x)
    }
}