# -*- coding: utf-8 -*-
import numpy as np
from gguf import GGUFReader
rd = GGUFReader(r"C:\aimodels\Qwen3.8-27B-TurboFCFusion-735-882-Here-Uncen-NEO-CODER-MAX-Q6_K.gguf", mode="r")
print("=== 全局张量 ===")
for t in rd.tensors:
    if not t.name.startswith("blk."):
        print("  %-34s ne=%s" % (t.name, list(t.shape)))
print("=== layer 0 ===")
for t in rd.tensors:
    if t.name.startswith("blk.0."):
        print("  %-34s ne=%s" % (t.name, list(t.shape)))
print("=== layer 1 ffn 部分 ===")
for t in rd.tensors:
    if t.name.startswith("blk.1.ffn"):
        print("  %-34s ne=%s" % (t.name, list(t.shape)))
print("=== 关键 metadata ===")
want = ["qwen35.block_count","qwen35.embedding_length","qwen35.feed_forward_length","qwen35.attention.head_count","qwen35.attention.head_count_kv","qwen35.attention.key_length","qwen35.attention.value_length","qwen35.context_length","qwen35.expert_count","qwen35.expert_used_count","qwen35.ssm.inner_size","qwen35.ssm.state_size","qwen35.ssm.group_count","qwen35.ssm.conv_kernel","qwen35.attention.layer_norm_rms_epsilon","qwen35.full_attention_interval"]
for f in rd.fields:
    if any(w in f for w in want):
        try:
            val = rd.fields[f].contents()
            print("  %-46s = %s" % (f, val))
        except Exception as e:
            print("  %-46s = <err %s>" % (f, e))
