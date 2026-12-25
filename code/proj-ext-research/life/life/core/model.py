"""统一核心模型（简架构）：词嵌入 → N 层统一联想律 → 独立读出（笔）。
一个读出（下一字预测）。**字典（emb）与笔（head）分离**：字典 + 前 n_lo 层一生冻结 = 认字坐标系
（经历库记录与 39号先验积木的键对齐依赖此条）；**笔终身可训**（绑在一起会被连带冻死，见下）。
无 PKM/SWA/库检索/做梦（31号 v0.2 裁决：精确召回是手段非目的，表面点积检索=捷径，反强化 F8 的表面记忆）。
经历库在 CoreLife.lib：只追加、仅供睡眠重放，无检索路径（essential ② 满足）。
字典生长准入判据见 31号 §3b（按频次合并、够常用才占一行；旧行锁死、新行可训）——机制当前未实现。"""
import torch
import torch.nn as nn

from life.core.law import DeltaLayer


class CoreModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(cfg.vocab_size, cfg.d)
        nn.init.normal_(self.emb.weight, std=cfg.d ** -0.5)
        bands = [(cfg.hl_base ** l, cfg.hl_base ** (l + 1)) for l in range(cfg.n_layers)]
        self.layers = nn.ModuleList([DeltaLayer(cfg, band=b) for b in bands])
        if cfg.use_mlp:
            self.mlps = nn.ModuleList([
                nn.Sequential(nn.RMSNorm(cfg.d), nn.Linear(cfg.d, cfg.ffn), nn.ReLU(), nn.Linear(cfg.ffn, cfg.d))
                for _ in range(cfg.n_layers)])
        else:
            self.mlps = None
        self.fnorm = nn.RMSNorm(cfg.d)
        # 字典（emb=认字坐标）与笔（head=写答案）分离。字典一生冻结，保经历库记录与先验积木键一生对得上号；
        # 笔终身可训——绑在一起时冻字典会连带冻死笔（随机投影永不学），grok 0.687→0.340
        # （evidence/grok_attribution_20261204，B 组 15/15 逐点复现历史轨迹）。
        # 笔从字典克隆起步=保函数（此刻与绑定版逐位等价），之后独立学；等于继承预训练学好的读出再持续学。
        self.head = nn.Linear(cfg.d, cfg.vocab_size, bias=False)
        self.head.weight.data = self.emb.weight.data.clone()
        self.freeze_base()

    def freeze_base(self):
        """冻结认字坐标：emb（字典）+ 前 n_lo 层（delta+MLP）。笔（head）不在内，终身可训。
        冻结边界=清梯度=裁剪同一集合：真 requires_grad=False **且清掉已有梯度**，不残留/不污染裁剪（审查§6.1）。
        清梯度这步不可省：基座阶段全参数可训会留下梯度，只翻 requires_grad 会让冻参数带着旧梯度
        （learn_step 的 opt.zero_grad 只清优化器内参数，清不到它们）。
        基座阶段先全参数可训（pretrain），学完调用本方法冻坐标——顺序不可反（随机冻死读出 grok 0.687→0.340）。"""
        frozen = [self.emb.weight]
        for l in range(self.cfg.n_lo):
            frozen += list(self.layers[l].parameters())
            if self.mlps is not None:
                frozen += list(self.mlps[l].parameters())
        for p in frozen:
            p.requires_grad_(False)
            p.grad = None

    def init_state(self, B, device=None, dtype=torch.float32):
        return [layer.init_state(B, device, dtype) for layer in self.layers]

    def forward(self, ids, states=None, impl="auto"):
        x = self.emb(ids)
        states = states if states is not None else self.init_state(ids.shape[0], ids.device, x.dtype)
        new = []
        for l, layer in enumerate(self.layers):
            x, st = layer(x, states[l], impl=impl)
            if self.mlps is not None:
                x = x + self.mlps[l](x)        # MLP 非线性基质：规则电路制造（F5）
            new.append(st)
        logits = self.head(self.fnorm(x))
        return logits, new

    def upper_params(self):
        """可终身学习的参数：上层联想律投影 + fnorm + 笔（head）。冻 emb（字典）+ 前 n_lo 层（认字坐标系一生不变）。"""
        out = [self.fnorm.weight, self.head.weight]
        for l, layer in enumerate(self.layers):
            if l < self.cfg.n_lo:
                continue
            out += list(layer.parameters())
            if self.mlps is not None:
                out += list(self.mlps[l].parameters())
        return out

    def param_count(self):
        return sum(p.numel() for p in self.parameters())