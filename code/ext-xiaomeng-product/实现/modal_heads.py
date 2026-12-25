# -*- coding: utf-8 -*-
"""
modal_heads.py — B0 三路模态头（施工 S4 · J59-J61 结构代码，不训练）

依据：《C:\\AI\\xiaomeng成品\\图纸\\施工图纸_第1-2章_B0架构_2026-08-22.md》
  §2.4.1 视觉输入头 VisionHead（3.44M）：patch16 Conv2d(3→256) + 4 层 ViT(d=256,ff=768) + 2×2 merge + 投影 256→1152
  §2.4.2 语音输入头 AudioInHead（1.27M）：mel[80,T] → Linear(80→192) + 3 层编码器(d=192,ff=512) + Linear(192→1152)
  §2.4.3 语音输出头 SpeechOutHead（5.04M）：Linear(1152→384) + 2 层解码器(d=384,ff=1024) + 声学 4 轨 + codec 4×Linear(384→1024)
  §2.5   assemble_b0_inputs：三路连续表征序列组装骨架（模态分隔 token 由调用方编码进文本路）

参数口径（与 verify_beyond_modal.mjs 31 GREEN 公式一致）：
  - attn = 4d²（qkv 合并 Linear(3d,d) + o Linear(d,d)，与头数无关）、FFN = 2d·ff
  - 结构性 Linear 全部 bias=False（图纸公式不计数 bias）；仅声学 dur/f0/eng 三轨按
    §2.4.3 公式 "384×128+128" 计 bias=True（128 = bias）
  - 实装含 LayerNorm（图纸标注 LN），LN 参数 2-4K/头，远小于 ±0.05M 验收容差
  - 声学 mel 轨公式分歧记录（决策）：
      §2.4.3 写 "(384×256+256×80) = 120,064"（算术笔误：98,304+20,480 = 118,784）
      verify_beyond_modal.mjs 同公式算 118,784（算术正确）
      两者语音头合计四舍五入均为 5.04M，验收 ±0.05M 内一致 → 实现按 verify_beyond 公式
      （mel = Linear(384→256,bias=False) → Linear(256→80,bias=False) = 118,784）

token 预算（§2.4.1 / §2.4.2 / verify_beyond 第4节）：
  - 视觉：224² → patch16 = 14×14 = 196 patch → 2×2 merge → 49 token（+2 起止符由调用方拼 = 51 图纸口径）
  - 音频：40ms/帧 → 25 帧/s；2 帧合并 → 12.5 token/s → T 帧 → T//2 token
  - 语音输出：逐 token 输出声学参数 + codec 码本 logits

本模块为结构代码 + 前向冒烟用途；**不训练**（用户 2026-08-23 拍板：B0 全量重训后置，模态头在重训后启用）。
B0LM 主干（lm_model.py）**零改动**：本模块独立，拼装前向由 run_b0_trunk_on_embeddings() 走
B0LM.blocks —— 即未来 forward_b0（§2.5）的接入点（结构先行，训练/接线后置）。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

# =====================================================================
# B0 模态头参数权威常量（图纸 §2.4 逐项公式，供 verify 脚本与后续训练脚本引用）
# =====================================================================
B0_MODAL = {
    "dim_model": 1152,                      # 入主干维（B0 d=1152，§2.4）
    # ---- 视觉输入头 §2.4.1 ----
    "vision": {
        "patch": 16, "conv_in": 3, "d": 256, "L": 4, "ff": 768,
        "patch_params": 196608,             # 3×16×16×256
        "layer_params": 655360,             # 4×256² + 2×256×768
        "merge_params": 327680,             # 4×256×256 + 256×256（merge MLP + 内部投影）
        "proj_params": 294912,              # 256×1152
        "total": 3440640,                   # = 3.44M（图纸）
    },
    # ---- 语音输入头 §2.4.2 ----
    "audio_in": {
        "mel": 80, "d": 192, "L": 3, "ff": 512, "merge_frames": 2,
        "proj0": 15360,                     # 80×192
        "layer_params": 344064,             # 4×192² + 2×192×512
        "proj1": 221184,                    # 192×1152
        "total": 1268736,                   # = 1.27M（图纸）
    },
    # ---- 语音输出头 §2.4.3 ----
    "speech_out": {
        "d": 384, "L": 2, "ff": 1024,
        "cross": 442368,                    # 1152×384
        "layer_params": 1376256,            # 4×384² + 2×384×1024
        "acoustic_blueprint": 267904,       # §2.4.3 原文：3×(384×128+128) + (384×256+256×80) = 147,840+120,064
        "acoustic_beyond": 266624,          # verify_beyond 公式：147,840+118,784（算术正确；mel=118,784）
        "codec": 1572864,                   # 4×1024×384
        "total_blueprint": 5035648,         # 442,368+2,752,512+267,904+1,572,864 = 5.04M（图纸）
        "total_beyond": 5034368,            # 442,368+2,752,512+266,624+1,572,864 = 5.04M（verify_beyond）
    },
    # ---- 合计 ----
    "total_modal_blueprint": 9745024,       # 3.44064+1.268736+5.035648 ≈ 9.75M
    "total_modal_beyond": 9743744,          # 3.44064+1.268736+5.034368 ≈ 9.75M
    # B0 主干口径（def 见 verify_b0_struct/verify_blueprint_modal）：
    "b0_trunk_mha_paper": 250598400,        # 图纸口径 250.60M（4d² MHA：24000×1152 + 18×(4×1152²+2×1152×3072)）
    "b0_trunk_gqa4_impl": 214770000,        # 实现口径 214.77M（GQA-4，verify_b0_struct V1）
}


# =====================================================================
# 通用自注意力（编码器式，非因果；qkv 合并 + o，参数 = 4d²，与头数无关）
# =====================================================================
class SelfAttention(nn.Module):
    """缩放点积自注意力（无 causal mask，模态头编码器/解码器使用）。

    参数 = Linear(3d→d) + Linear(d→d) = 3d² + d² = 4d² —— 与图纸公式 4×d² 严格一致
    （头数只影响分组，不改变参数：q/k/v 维度恒为 d）。
    """

    def __init__(self, d: int, n_head: int = 8):
        super().__init__()
        assert d % n_head == 0, f"d={d} 需被头数 {n_head} 整除"
        self.d = d
        self.n_head = n_head
        self.d_head = d // n_head
        self.scale = self.d_head ** 0.5
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.n_head, self.d_head).permute(2, 0, 3, 1, 4)
        att = (q @ k.transpose(-2, -1)) / self.scale          # [B,h,T,T]
        att = torch.softmax(att, dim=-1)
        out = (att @ v).transpose(1, 2).contiguous().view(B, T, self.d)
        return self.o(out)


# =====================================================================
# 通用编码器层（attn + LN + FFN + LN；参数 = 4d² + 2d·ff + LN）
# =====================================================================
class EncoderLayer(nn.Module):
    """模态头通用 Transformer 层（图纸 §2.4 的 ViT 层 / 语音编码器层 / 输出解码器层同构）。

    线性参数 = 4d²（attn）+ 2d·ff（FFN）—— 与 §2.4 每层公式 4×d² + 2×d×ff 严格一致。
    LN 为 nn.LayerNorm（2 个/层，各 2d 参数，图纸标注 LN）。
    """

    def __init__(self, d: int, ff: int, n_head: int = 8):
        super().__init__()
        self.attn = SelfAttention(d, n_head)
        self.ln1 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(
            nn.Linear(d, ff, bias=False), nn.GELU(), nn.Linear(ff, d, bias=False)
        )
        self.ln2 = nn.LayerNorm(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.ln1(x + self.attn(x))
        x = self.ln2(x + self.ffn(x))
        return x


# =====================================================================
# §2.4.1 视觉输入头 VisionHead（3.44M）
#   [B,3,H,W] → patch16 Conv2d(3→256) → 4 层 ViT(d=256,ff=768) → 2×2 merge
#   → Linear(256→1152) → [B, (H/32)×(W/32), 1152]
#   224² → 196 patch → 49 token（+2 起止符由调用方拼 = 51，§2.4.1 图纸口径）
# =====================================================================
class VisionHead(nn.Module):
    def __init__(self, d_model: int = B0_MODAL["dim_model"], n_head: int = 8):
        super().__init__()
        d = B0_MODAL["vision"]["d"]
        ff = B0_MODAL["vision"]["ff"]
        patch = B0_MODAL["vision"]["patch"]
        self.d_model = d_model
        self.patch = patch
        self.conv = nn.Conv2d(3, d, kernel_size=patch, stride=patch, bias=False)   # patch 嵌入
        self.blocks = nn.ModuleList([
            EncoderLayer(d, ff, n_head=n_head) for _ in range(B0_MODAL["vision"]["L"])
        ])
        # 2×2 patch merge：相邻 2×2 patch 拼接 → Linear(4d→d)（token ÷4），再加内部投影 Linear(d→d)
        # 参数 = 4×256×256 + 256×256 = 327,680（§2.4.1 原文）
        self.merge = nn.Sequential(
            nn.Linear(4 * d, d, bias=False), nn.GELU(), nn.Linear(d, d, bias=False)
        )
        self.proj = nn.Linear(d, d_model, bias=False)                              # 投影器 256→1152

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B,3,H,W] → [B, n_img, 1152]，n_img = (H/16×W/16)/4 = (H/32)×(W/32)。"""
        B, C, H, W = x.shape
        if H % 32 != 0 or W % 32 != 0:
            raise ValueError(f"VisionHead: H,W 需能被 32 整除（patch16×merge2），实得 {H}×{W}")
        x = self.conv(x)                                          # [B,256,H/16,W/16]
        _, D, Hp, Wp = x.shape
        x = x.flatten(2).transpose(1, 2)                          # [B, Hp*Wp, 256]
        for blk in self.blocks:
            x = blk(x)
        # 2×2 merge（行主序 patch 网格 → 1/4 token）
        x = x.view(B, Hp // 2, 2, Wp // 2, 2, D)
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous()              # [B, Hp/2, Wp/2, 2, 2, D]
        x = x.view(B, (Hp // 2) * (Wp // 2), 4 * D)               # [B, n_img, 1024]
        x = self.merge(x)
        return self.proj(x)                                       # [B, n_img, 1152]


# =====================================================================
# §2.4.2 语音输入头 AudioInHead（1.27M）
#   [B,80,T] → Linear(80→192) → 2 帧合并(mean,零参数,12.5 token/s) → 3 层编码器(d=192,ff=512)
#   → Linear(192→1152) → [B, T//2, 1152]
# =====================================================================
class AudioInHead(nn.Module):
    def __init__(self, d_model: int = B0_MODAL["dim_model"], n_head: int = 8):
        super().__init__()
        d = B0_MODAL["audio_in"]["d"]
        ff = B0_MODAL["audio_in"]["ff"]
        self.d_model = d_model
        self.merge_frames = B0_MODAL["audio_in"]["merge_frames"]
        self.proj0 = nn.Linear(B0_MODAL["audio_in"]["mel"], d, bias=False)         # mel80→192
        self.blocks = nn.ModuleList([
            EncoderLayer(d, ff, n_head=n_head) for _ in range(B0_MODAL["audio_in"]["L"])
        ])
        self.proj1 = nn.Linear(d, d_model, bias=False)                             # 192→1152

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        """mel: [B,80,T_frames] → [B, T//2, 1152]（2 帧合并 → 12.5 token/s，40ms/帧）。"""
        x = mel.transpose(1, 2)                                   # [B,T,80]（逐帧投影）
        x = self.proj0(x)                                         # [B,T,192]
        B, T, D = x.shape
        T2 = T // 2
        # 2 帧合并：相邻两帧取平均（零参数——§2.4.2 公式不计数合并层；40ms×2=80ms/token=12.5 token/s）
        x = x[:, : T2 * 2].view(B, T2, self.merge_frames, D).mean(dim=2)
        for blk in self.blocks:
            x = blk(x)
        return self.proj1(x)                                      # [B, T//2, 1152]


# =====================================================================
# §2.4.3 语音输出头 SpeechOutHead（5.04M）——双轨（声学参数轨 + codec 轨）
#   [B,T,1152] → Linear(1152→384) → 2 层解码器(d=384,ff=1024) → feat [B,T,384]
#   声学参数轨 heads(feat) → (mel_params[80], f0[128], dur[128], eng[128])
#   codec 轨 codec(feat) → [B,T,4,1024]（4 码本 × Linear(384→1024)）
#   MathVocoder 零训练声码器复用现有实现不动（§2.5 注明）
# =====================================================================
class SpeechOutHead(nn.Module):
    def __init__(self, d_model: int = B0_MODAL["dim_model"], n_head: int = 8):
        super().__init__()
        d = B0_MODAL["speech_out"]["d"]
        ff = B0_MODAL["speech_out"]["ff"]
        self.d_model = d_model
        self.d_out = d
        self.cross_proj = nn.Linear(d_model, d, bias=False)                       # 1152→384
        self.blocks = nn.ModuleList([
            EncoderLayer(d, ff, n_head=n_head) for _ in range(B0_MODAL["speech_out"]["L"])
        ])
        # 声学参数头 4 轨（§2.4.3 公式）：
        #   dur/f0/eng = Linear(384→128)（bias=True，公式 "384×128+128" = 49,280/轨）
        self.head_dur = nn.Linear(d, 128, bias=True)
        self.head_f0 = nn.Linear(d, 128, bias=True)
        self.head_eng = nn.Linear(d, 128, bias=True)
        #   mel = Linear(384→256) → Linear(256→80)（bias=False，verify_beyond 公式 118,784）
        self.head_mel = nn.Sequential(
            nn.Linear(d, 256, bias=False), nn.Linear(256, 80, bias=False)
        )
        # codec 轨（预留升级路径）：4 码本 × Linear(384→1024)（bias=False，4×1024×384）
        self.codec_projs = nn.ModuleList([
            nn.Linear(d, 1024, bias=False) for _ in range(4)
        ])

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def heads(self, feat: torch.Tensor):
        """feat: [B,T,384] → (mel_params, f0, dur, eng)。"""
        mel_params = self.head_mel(feat)      # [B,T,80]
        f0 = self.head_f0(feat)               # [B,T,128]
        dur = self.head_dur(feat)             # [B,T,128]
        eng = self.head_eng(feat)             # [B,T,128]
        return mel_params, f0, dur, eng

    def codec(self, feat: torch.Tensor) -> torch.Tensor:
        """feat: [B,T,384] → [B,T,4,1024]（4 码本 logits，升级路径用）。"""
        return torch.stack([p(feat) for p in self.codec_projs], dim=2)

    def forward(self, h: torch.Tensor):
        """h: [B,T,1152] → (feat, (mel_params, f0, dur, eng), codec_logits)。"""
        feat = self.cross_proj(h)             # [B,T,384]
        for blk in self.blocks:
            feat = blk(feat)
        return feat, self.heads(feat), self.codec(feat)


# =====================================================================
# §2.5 forward_b0 序列组装骨架
#   约定（调用方编码）：<BOS> <IMG_START> [图像token] <IMG_END> <AUD_START> [音频token] <AUD_END> [文本token] <EOS>
#   本函数只做三路连续表征的顺序 concat —— 模态分隔 token 已由调用方编码进文本路嵌入，不在这里处理。
# =====================================================================
def assemble_b0_inputs(text_seg, img_seg=None, aud_seg=None, trailing_text=None):
    """三路连续表征序列组装（§2.5：concat(h_text_seg, h_img, h_aud, h_text)）。

    Args:
        text_seg:      [B,T1,1152] 文本路嵌入段（含 <BOS> 与模态分隔 token 的 token_emb 输出，调用方编码）
        img_seg:       可选 [B,n_img,1152]（VisionHead 输出）
        aud_seg:       可选 [B,n_aud,1152]（AudioInHead 输出）
        trailing_text: 可选 [B,T4,1152] 分隔 token 后的正文文本段（单文本时并入 text_seg 即可）
    Returns:
        h: [B, T1+n_img+n_aud+T4, 1152]
    """
    parts = []
    if text_seg is not None:
        parts.append(text_seg)
    if img_seg is not None:
        parts.append(img_seg)
    if aud_seg is not None:
        parts.append(aud_seg)
    if trailing_text is not None:
        parts.append(trailing_text)
    assert parts, "assemble_b0_inputs 至少需要一个输入段"
    B = parts[0].shape[0]
    D = parts[0].shape[-1]
    for p in parts:
        assert p.shape[0] == B and p.shape[-1] == D, \
            f"拼装段 B/D 不一致: {p.shape} vs [{B},*,{D}]"
    return torch.cat(parts, dim=1)


# =====================================================================
# B0 主干连续表征前向（拼装接入点，§2.5 主干段）
#   B0LM.forward 只接受 token id；本函数对拼装后的连续 h 走 blocks+ln_f+lm_head，
#   即未来 forward_b0(h) 的主干接入点。lm_model.py 零改动。
# =====================================================================
def run_b0_trunk_on_embeddings(b0lm, h, t=None, causal=True, window_size=None):
    """h: [B,T,1152]（assemble_b0_inputs 输出）→ logits [B,T,V]（走 B0 主干 18 层 + lm_head）。

    b0lm: lm_model.B0LM 实例（结构验证/未来 forward_b0 复用；不修改 lm_model.py）。
    t:    可选 [B,T] 位置/时间索引（None = 0..T-1 按行展开，TMRoPE 文本口径）。
    """
    B, T, E = h.shape
    if E != b0lm.cfg["n_embd"]:
        raise ValueError(f"拼装嵌入维 {E} != B0 主干 n_embd={b0lm.cfg['n_embd']}")
    if t is None:
        t = torch.arange(T, device=h.device).unsqueeze(0).expand(B, T)
    x = b0lm.drop(h)
    for attn, ln1, ffn, ln2 in b0lm.blocks:
        a_out, _ = attn(x, t, None, None, None, use_cache=False,
                        causal=causal, window_size=window_size)
        x = ln1(x + a_out)
        x = ln2(x + ffn(x))
    return b0lm.lm_head(b0lm.ln_f(x))


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    # 自测：三头实例化 + 参数核算 + 前向冒烟（不训练）
    print("[TEST] modal_heads.py — B0 三路模态头 结构自测")
    vh = VisionHead()
    ah = AudioInHead()
    sh = SpeechOutHead()
    for name, m, target in (("VisionHead", vh, 3.44), ("AudioInHead", ah, 1.27), ("SpeechOutHead", sh, 5.04)):
        pc = m.param_count() / 1e6
        print(f"  [info] {name} 参数 = {pc:.4f}M（目标 {target}M ±0.05M）")
        assert abs(pc - target) <= 0.05, f"{name} 参数超出容差"

    torch.manual_seed(0)
    img = torch.randn(1, 3, 224, 224)
    mel = torch.randn(1, 80, 100)
    h0 = torch.randn(1, 8, 1152)
    ve = vh(img)
    ae = ah(mel)
    feat, (mp, f0, dur, eng), cc = sh(h0)
    print(f"  [info] vision (1,3,224,224) → {tuple(ve.shape)}")
    print(f"  [info] audio  (1,80,100)    → {tuple(ae.shape)}")
    print(f"  [info] speech (1,8,1152)    → feat {tuple(feat.shape)} mel {tuple(mp.shape)} "
          f"f0 {tuple(f0.shape)} dur {tuple(dur.shape)} eng {tuple(eng.shape)} codec {tuple(cc.shape)}")
    assert tuple(ve.shape) == (1, 49, 1152)
    assert tuple(ae.shape) == (1, 50, 1152)
    assert tuple(feat.shape) == (1, 8, 384)
    assert tuple(mp.shape) == (1, 8, 80)
    assert tuple(f0.shape) == (1, 8, 128)
    assert tuple(dur.shape) == (1, 8, 128)
    assert tuple(eng.shape) == (1, 8, 128)
    assert tuple(cc.shape) == (1, 8, 4, 1024)
    print("  [PASS] modal_heads 自测：参数核算 + 前向冒烟 + 形状 全过（结构代码，未训练）")