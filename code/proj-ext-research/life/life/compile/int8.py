"""int8 常驻原语（50 号）：权重 int8+行 scale 常驻 GPU，前向逐层反量化 fp32 临时算。

显存账：40 块主干 fp32 ~7GB 超 13.6GB 可用（加 out/专家池/激活）。int8 存储 ~1.7GB，
前向每层反量化 fp32 临时（~176MB）算完释放 ⇒ 峰值 ~7GB。
数学：与 fp32 权重逐位同（反量化 = q*scale，源量化格式），仅 fp32 求和序差。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Int8Linear(nn.Module):
    """nn.Linear 的 int8 存储版。weight_int8 [out,in] + scale [out,1] 常驻；
    forward 反量化 fp32 临时（在输入设备上）做 F.linear。bias 可选 fp32。

    两种可写形式（全参数在线更新，67 号负责人纠偏：35B 只是出生初始化，无永久冻结区）：
      · delta（fp32，writable=True）：w = dequant(q) + delta。旧 ANIL 尾段形式，保留兼容。
      · res（fp16 残差，enable_res()）：w = dequant(q) + res。梯度落 res（int8 量级内存），
        更新经 requant_() 就地重量化写回 q/scale —— **消化：改动合并回底座本身**，
        无永久「foreign base + our delta」二分。res 是重量化误差反馈缓冲（roundtrip err≈0）。
    int8 只是存储格式：前向逐层临时反量化 fp32 建图，计算图不存全量 fp32 权重副本。"""

    def __init__(self, linear: nn.Linear, writable=False):
        super().__init__()
        w = linear.weight.data
        scale = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / 127.0
        q = torch.round(w / scale).clamp(-127, 127).to(torch.int8)
        self.register_buffer("q", q)
        self.register_buffer("scale", scale.float())
        self.bias = linear.bias
        self.in_features, self.out_features = linear.in_features, linear.out_features
        self.delta = nn.Parameter(torch.zeros_like(w)) if writable else None
        self.res = None          # fp16 残差（enable_res 后为 nn.Parameter）；梯度落此

    def enable_res(self, dtype=torch.float16):
        """全参数可写：加 fp16 残差缓冲（零初始化）。w = dequant(q) + res。
        内存 int8 量级：res 仅 2 bytes/权重（vs fp32 delta 4 bytes）。"""
        if self.res is None:
            self.res = nn.Parameter(torch.zeros(self.out_features, self.in_features,
                                                dtype=dtype, device=self.q.device))
        return self.res

    @torch.no_grad()
    def requant_(self, w_new):
        """就地重量化消化：把更新后的 fp32 权重 w_new 写回 q/scale，残差存量化误差。
        w_new = dequant(q_new) + res_new（roundtrip 精确）。底座随经验演化，无外挂 delta。"""
        s = w_new.abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / 127.0
        qq = torch.round(w_new / s).clamp(-127, 127).to(torch.int8)
        self.q.copy_(qq)
        self.scale.copy_(s)
        if self.res is not None:
            self.res.copy_((w_new - qq.float() * s).to(self.res.dtype))
        Int8Linear._wc.pop(id(self), None)   # 失效反量化缓存

    _wc = {}
    def forward(self, x):
        # host(CPU)缓存反量化结果;GPU 用完即弃(16GB显存装不下全部反量化权重,防OOM)
        key = id(self)
        wh = self._wc.get(key)
        if wh is None:
            wh = self.q.float() * self.scale               # CPU 反量化
            if wh.numel() <= 16*1024*1024:
                self._wc[key] = wh
        w = wh.to(x.device)
        if self.res is not None:
            w = w + self.res.float()
        if self.delta is not None:
            w = w + self.delta
        return F.linear(x, w, self.bias)

    @property
    def weight(self):
        w = self.q.float() * self.scale
        if self.res is not None:
            w = w + self.res.float()
        return w + self.delta if self.delta is not None else w


def int8ize(module, skip=(), writable=False):
    """把模块里所有 nn.Linear 换成 Int8Linear（skip 名字跳过）。返回替换数。
    writable=True 时加 fp32 delta（可学习，零初始化）。"""
    n = 0
    for name, child in module.named_children():
        if isinstance(child, nn.Linear) and name not in skip:
            setattr(module, name, Int8Linear(child, writable=writable))
            n += 1
        else:
            n += int8ize(child, skip, writable)
    return n