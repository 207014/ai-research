# -*- coding: utf-8 -*-
"""
speech_head.py —— 语音输出头 SpeechHead：音素 → 声学参数（mel/F0/时长/能量）。
架构：FastSpeech2-mini（完全自研）：
  phoneme_emb → 4 层 Transformer encoder → 时长/音高/能量/mel 四预测头
参数量：~2.5-3M（可加层到 4-8M；Nix-TTS 5.23M / LightSpeech 1.8M 先例佐证小参数可行）

用法：
    head = SpeechHead(phoneme_vocab_size=70)
    out = head(phoneme_ids)      # → {duration,pitch,energy,mel}
"""
import torch
import torch.nn as nn


class SpeechHead(nn.Module):
    """语音输出头：音素 → 声学参数。"""

    def __init__(self, phoneme_vocab_size: int, hidden: int = 256,
                 n_layers: int = 4, n_heads: int = 4, ffn: int = 512,
                 n_mels: int = 80, block_size: int = 512,
                 dropout: float = 0.1):
        super().__init__()
        self.n_mels = n_mels
        self.block_size = block_size
        self.phoneme_emb = nn.Embedding(phoneme_vocab_size, hidden)
        self.pos_emb = nn.Parameter(torch.zeros(1, block_size, hidden))
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([
            nn.ModuleList([
                nn.MultiheadAttention(hidden, n_heads, batch_first=True,
                                      dropout=dropout),
                nn.LayerNorm(hidden),
                nn.Sequential(nn.Linear(hidden, ffn), nn.GELU(),
                              nn.Linear(ffn, hidden)),
                nn.LayerNorm(hidden),
            ]) for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(hidden)
        self.duration_pred = nn.Sequential(
            nn.Linear(hidden, 128), nn.ReLU(), nn.Linear(128, 1))
        self.pitch_pred = nn.Sequential(
            nn.Linear(hidden, 128), nn.ReLU(), nn.Linear(128, 1))
        self.energy_pred = nn.Sequential(
            nn.Linear(hidden, 128), nn.ReLU(), nn.Linear(128, 1))
        self.mel_pred = nn.Sequential(
            nn.Linear(hidden, 256), nn.ReLU(), nn.Linear(256, n_mels))
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, phoneme_ids: torch.Tensor,
                src_mask: torch.Tensor = None) -> dict:
        """
        phoneme_ids: [B, T_ph] 音素 id（0=pad）
        src_mask: [B, T_ph] 可选（False=pad 位置，mask 掉）
        返回: {duration:[B,T_ph], pitch:[B,T_ph], energy:[B,T_ph],
              mel:[B,T_ph,n_mels]}  （时长单位为帧，预测 log 域）
        """
        B, T = phoneme_ids.shape
        assert T <= self.block_size, f"音素序列 {T} 超 block_size"
        h = self.phoneme_emb(phoneme_ids) + self.pos_emb[:, :T]
        h = self.drop(h)
        attn_mask = None
        if src_mask is not None:
            # pad 位置禁止 attend。
            # 注意：MHA(batch_first=True) 的 3D attn_mask 要求 [B*heads, T, T]，
            # 每个 head 用同一 mask → repeat heads 份。
            pad = ~src_mask                              # True 在 pad 处
            # 任一端是 pad 就禁止（[B,T,T]，bool）
            am = (pad.unsqueeze(1) | pad.unsqueeze(2))   # [B,T,T]
            n_heads = self.blocks[0][0].num_heads
            am = am.repeat_interleave(n_heads, dim=0)    # [B*heads, T, T]
            attn_mask = am.float().masked_fill(am.bool(), float("-inf"))
        for attn, ln1, ffn, ln2 in self.blocks:
            a, _ = attn(h, h, h, attn_mask=attn_mask)
            h = ln1(h + a)
            h = ln2(h + ffn(h))
        h = self.ln_f(h)
        return {
            "duration": self.duration_pred(h).squeeze(-1),   # [B,T] log 帧数
            "pitch": self.pitch_pred(h).squeeze(-1),         # [B,T] log Hz
            "energy": self.energy_pred(h).squeeze(-1),       # [B,T] log 能量
            "mel": self.mel_pred(h),                          # [B,T,80]
        }

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


def test_speech_head():
    """验收：python -m speech.speech_head"""
    head = SpeechHead(phoneme_vocab_size=70)
    ids = torch.tensor([[1, 2, 3, 4, 5, 0, 0]])
    out = head(ids)
    print(f"param_count = {head.param_count()} (~2.5-3M 期望)")
    print(f"duration {tuple(out['duration'].shape)} pitch {tuple(out['pitch'].shape)} "
          f"mel {tuple(out['mel'].shape)}")
    assert head.param_count() < 10_000_000, "参数量应 <10M"
    # 带 mask 路径也测一下（pad=0 处 False）
    mask = torch.tensor([[True, True, True, True, True, False, False]])
    out2 = head(ids, mask)
    assert out2["mel"].shape == out["mel"].shape
    print("SpeechHead 验收 PASS（含 mask 路径）")
    return True


if __name__ == "__main__":
    test_speech_head()
