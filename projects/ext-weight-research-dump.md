---
id: proj-ext-weight-research-dump
title: "D:\\权重研究_dump：35B 权重张量、激活与 life 快照原料库（200.73 GB）"
type: project
status: archived
created: 2026-12-18
updated: 2026-12-18
summary: "D:\\权重研究_dump 实测 59,115 文件 / 200.73 GB：权重张量、激活转储、native_torch 与出生快照；C 侧 5,874 技术文本已全入库。属 material_only 原料：f32 可由 GGUF 重提取、native 激活可重跑；int8 源缺、训练/活体快照不可保证重放 ⇒ partial。"
tags: [权重研究, 原料, material-only, 35b, 激活转储, 检查点, qwen4, life, 数据归档]
aliases: [权重研究_dump, weight_research_dump, 权重研究 dump]
source_paths:
  - D:/权重研究_dump
  - D:/权重研究_dump/qwen4_35b_tensors_f32
  - D:/权重研究_dump/qwen4_int8_mmap
  - D:/权重研究_dump/activations_native_20261208
  - D:/权重研究_dump/old_activations_archive
  - D:/权重研究_dump/native_torch_20261208
  - D:/权重研究_dump/birth_backup_20261208
  - D:/权重研究_dump/native_life_feedback.log
confidence: medium
unread: false
extraction:
  read_level: partial
  files_read: 11
  notes: >-
    读 dump 自带文件 11 个：BIRTH.json、weight_manifest.json（911 keys）、birth 的 native_compile.py、native_forward.py、native_full.py（仅核哈希/大小，未通读）、prompts_capture.json、run_status.jsonl、prompt_000 的 manifest.jsonl、latest/sleep_log.jsonl、两个 arm 的 ret_ckpt.json、native_life_feedback.log；另读 C 侧生成脚本（run_native_dump.py、int8_mmap_cache.py、gen_int8_refs.py、run_*_dump.py 头部、native_life.py、native_torch.py 头部）来确认 reproduce。未读：任何大张量/激活 .f32 本体（未逐张量抽检）、old_activations_archive 的 manifest 全文、native_torch 的 .pt 本体、writable_*.npz 本体；未复跑任何生成步骤。dump 根没有 README/说明文档，唯一自带说明是 BIRTH.json（188 B）。 2026-12-18 再补录：C:\权重研究 排除 gpu_env/.git 的 5,874 个文本（78.66 MB）已全部入库，清单 code/proj-ext-weight-research/_MANIFEST-sha256.tsv（5,885 行）。
material_only: true
reproduce: |
  A. 共享前置（2026-12-18 已逐条 Test-Path 核实；都在 dump 之外，别和 dump 一起删）
     - GGUF（源）：C:\aimodels\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf（20,516,282,464 B）与 …-00002-of-00002.gguf（11,520,258,240 B）。
     - gguf-py：C:\aimodels\llama.cpp\gguf-py；Python：C:\权重研究\gpu_env\Scripts\python.exe（3.10.11）；转储器：C:\aimodels\llama.cpp\build\bin\Release\llama-eval-callback.exe。
     - 外置 Engram：D:\qwen4_35b_engram\per_layer_token_embd_fp16.npy（40,960,917,632 B，160003584×128 fp16）。
     - prompt 语料：D:\语料\zh_clean\clean_c.jsonl（37,516,957,849 B）。
  B. 重建 qwen4_35b_tensors_f32（911 个 .npy / 133.72 GB）
     - 命令（在 C:\权重研究 或任意 cwd）：& C:\权重研究\gpu_env\Scripts\python.exe C:\权重研究\tools\psi_compiler_real.py real35b
     - 行为：GGUFReader 读 shard1 → 逐张量 dequantize 为 float32 → np.save 到 C:\权重研究\psi_compiler_real\qwen4_35b_tensors（现为 junction 到 D:\权重研究_dump\qwen4_35b_tensors_f32）；已存在的文件跳过（断点续传；重做须先腾空目标）。同脚本把 shard2 的 per_layer_token_embd 按行分块写 fp16 到 D:\qwen4_35b_engram\per_layer_token_embd_fp16.npy。
     - 判据：目标目录恰 911 个 .npy、无其它；键集合与 D:\权重研究_dump\birth_backup_20261208\weight_manifest.json（911 keys）一致、每个 shape 相符；例：token_embd_weight.npy / output_weight.npy 各 2,034,237,568 B，blk_*_ffn_gate_exps_weight.npy 1,073,741,952 B。
  C. qwen4_int8_mmap（1,822 文件 / 33.56 GB）——当前不能按库内材料完整重做
     - 已有脚本 tmp_psi/int8_mmap_cache.py 只做：D:\权重研究_dump\qwen4_int8\*.npz（q=int8、scale=f32）→ qwen4_int8_mmap\{name}.q.npy + {name}.scale.npy，并重读 np.array_equal 校验；运行：& C:\权重研究\gpu_env\Scripts\python.exe C:\权重研究\tmp_psi\int8_mmap_cache.py。
     - 事实：D:\权重研究_dump\qwen4_int8 已不存在（Test-Path False）；本轮在 C:\权重研究\*.py 未找到 f32→int8+scale 的量化脚本，只有 notebook 19004/19023 与 int8_mmap_cache.py 头注「主会话把源权重转 int8」。故此项不能判 ready（不要用一个自拟的量化口径冒充原路径）。
  D. 重建 activations_native_20261208（54 个 prompt 目录 / 19.22 GB）
     - prompts 缺失时：& C:\权重研究\gpu_env\Scripts\python.exe C:\权重研究\tmp_psi\native_prompts_20261208.py（读 clean_c.jsonl 的 13 窗 + 7 held-out 窗，写 prompts_capture.json 与 C:\权重研究\reverse_35b\native_heldout_20261208.json）。
     - 采集：& C:\权重研究\gpu_env\Scripts\python.exe -X utf8 C:\权重研究\tmp_psi\run_native_dump.py（读 prompts_capture.json；每 prompt 调 llama-eval-callback.exe -m <shard1> -p <text> -ngl 99 -c 768 -b 768 -n 0 -t 18 加 FILTERS 里的 --tensor-filter；env LLAMA_DUMP_DIR 指到 …\activations_native_20261208\prompt_NNN_<id>；单 prompt 300 s 超时，54 条顺序）。
     - 判据：54 个 prompt 目录（dialogue/knowledge/reasoning/code/instruction/continuation 各 9，另有 1 个 interrupted_migration 残留不属于正式 54）；每个 manifest.jsonl 764 条；run_status.jsonl 末条 prompt_053 的 returncode=0、status=captured、integrity.status=structurally_valid、counter_resets=0、size_mismatches=0；本轮只读了末 3 条（耗时 71.36 / 73.27 / 58.81 s）。
  E. 重建 old_activations_archive（14,825 文件 / 8.01 GB）——只能部分
     - 脚本：C:\权重研究\tmp_psi\run_activation_dump.py、run_attn_dump.py、run_long_dump.py、run_layers_all_dump.py、run_multitask_dump.py、run_manifold_long_dump.py；另 C:\权重研究\reverse_35b\evidence_repair_20261206\run_diverse_dump.py。
     - 这些脚本当前硬编码输出到 D:\权重研究_dump\activations_rerun_20261210\<family>（目录不存在；要改环境或目标）。原档有 9 个 family：ablation（baseline/skip_1_30/skip_6/skip_6_17，各 6 条 manifest=24 行）、activations 1982 条、activations_diverse 1608 条（p0..p7 各 402）、activations_layers_all 240、activations_long 894、activations_long3 440、activations_manifold_long 210、attn_long 372、multitask 6 类各 618。本轮没找到完整的原始 prompt 清单，不能保证原样还原。
  F. native_torch_20261208（6.07 GB）与 birth_backup_20261208（0.14 GB）——训练/生命状态产物，不保证重放
     - native_torch.py 的 SNAP 常量 = D:\权重研究_dump\native_torch_20261208，--stage gate|feedback|retention；目录 initial/seeded/latest/arm_s2e4_r8_good/arm_s2e4_r8_bad 各有 weights.pt + life_state.pt（latest 另有 2 个 sleep_log.jsonl）。arm 记录：rounds=8、lr=0.0002、sleep_steps=8、old_per_round=4、seconds=2950.7(good)/2349.4(bad)。
     - native_life.py --stage smoke|feedback|all 写 writable_initial.npz / writable_latest.npz 到 D:\权重研究_dump\birth_backup_20261208；BIRTH.json 原文：「出生状态=源npy只读+此引擎代码;可写层(快权重/值表/库)初始为空;连续思维从第一字起潜移默化,每阶段快照另存」。
     - 判据：weights.pt 约 345,317,179 B/个（51 个可写张量）；life_state.pt 从 initial 411,495,172 B 到 latest 1,237,126,872 B。没有任何固定种子/可复位声明能保证位级重放初值或训练结果 ⇒ 不判 ready。
  G. 范围说明：mmproj / engram 不在 D:\权重研究_dump（engram 在 D:\qwen4_35b_engram；mmproj 在 D:\qwen4_35b_mmproj 与 C:\权重研究\mmproj_tensors），其提取见 proj-ext-weight-research 的「怎么重新做出来」。以上 A–F 本轮均未复跑；读数的出处是 dump 自带 manifest / run_status / C 侧脚本与被复制的脚本。
deletion_readiness: partial
what_would_be_lost: |-
  技术文本已全入库（可还原）：C:\权重研究 的全部 5,874 个文本（78.66 MB）与 dump 的 11 个文本已逐字入库，逐文件 sha256 见 code/proj-ext-weight-research/_MANIFEST-sha256.tsv（5,885 行）；下面只是 dump 的 200.73 GB 二进制原料。
  若删掉 D:\权重研究_dump（59,115 文件 / 215,527,104,371 B = 200.73 GB）：
  (1) 不可凭卡重放的状态快照（最硬的损失）：native_torch_20261208 6.07 GB / 14 文件里的 5 套 weights.pt（约 345 MB/套）与 life_state.pt（0.41–1.24 GB/套）——训练/保持实验的状态；arm 单次跑了 2349–2951 s，没有种子/重放说明。birth_backup_20261208 的 writable_initial.npz 66,183,301 B 与 writable_latest.npz 85,003,524 B——连续生命循环的初始/latest 快照（本卡只拷了 BIRTH.json、weight_manifest.json 与 3 个 py）。
  (2) qwen4_int8_mmap 33.56 GB / 1,822 文件：源 D:\权重研究_dump\qwen4_int8\*.npz 已不在，C 侧全部文本里也没找到 f32→int8 的量化脚本 ⇒ 删后无法按库内说明重建。
  (3) old_activations_archive 8.01 GB / 14,825 文件：9 类旧激活家族（含 1982 条/1608 条等大量 manifest 与 gdn_compile_W.npz 等 5 个 .npz、3 个 .npy）。C 侧 run_*_dump.py 现写不存在的 activations_rerun_20261210 且只留默认 prompt，原档众多 prompt 清单不全 ⇒ 不保证原样还原。
  (4) qwen4_35b_tensors_f32 133.72 GB / 911 .npy：若 GGUF 两 shard、gguf-py 与 C:\权重研究\gpu_env 都在，可按 psi_compiler_real.py real35b 重提取（要 133.72 GB 空间；当前 D 盘只剩约 88.2 GB，得先腾再提）⇒ 只损失重新提取的时间/便利。
  (5) activations_native_20261208 19.22 GB / 41,535 文件（54 prompt×764 记录）：可由 run_native_dump.py 重跑，按末尾 3 条 58.8–73.3 s/prompt 估算约需 1 小时量级（未复跑）⇒ 可重建，但成本真实。
  综上仍判 partial：技术文本已全入库，但 (1)(2)(3) 是当前重建链断或有唯一状态的二进制原料。
references:
  - "C:/权重研究/tools/psi_compiler_real.py（real35b 分支：GGUFReader/dequantize → f32 npy → junction 目标；L127-153 起）"
  - "C:/aimodels/Qwen4-35B-A3B-GGUF/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf 与 -00002-of-00002.gguf"
  - "C:/aimodels/llama.cpp/gguf-py（GGUFReader + gguf.quants.dequantize）"
  - "C:/aimodels/llama.cpp/build/bin/Release/llama-eval-callback.exe（--tensor-filter + LLAMA_DUMP_DIR）"
  - "C:/权重研究/tmp_psi/run_native_dump.py、native_prompts_20261208.py、run_activation_dump.py、run_attn_dump.py、run_long_dump.py、run_layers_all_dump.py、run_multitask_dump.py、run_manifold_long_dump.py、int8_mmap_cache.py、native_torch.py、native_life.py、native_full.py"
  - "C:/权重研究/reverse_35b/evidence_repair_20261206/run_diverse_dump.py"
  - "D:/语料/zh_clean/clean_c.jsonl（原生采集 prompt 的真实语料窗来源）"
  - "D:/权重研究_dump/birth_backup_20261208/BIRTH.json（dump 里唯一自带的说明，188 B）"
salvaged_code:
  - path: code/proj-ext-weight-research/psi_lang_principles.md
    source_path: C:/权重研究/psi_lang_principles.md
    source_sha256: 25c60d5ef95e114600ff9861cfb972e0824b7cc3e05b1533cf0cf50a605a40cf
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/intelligence_mechanism_and_reproduction.md
    source_path: C:/权重研究/intelligence_mechanism_and_reproduction.md
    source_sha256: e0df7279756af46d359cc83d93dd940c7fc3a21667aa47b6560778ac6ba69773
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/INTELLIGENCE_SKELETON.md
    source_path: C:/权重研究/INTELLIGENCE_SKELETON.md
    source_sha256: 7b5ad08c79ed326dc0c212b9647ef36ed1cf1671dc1e6e5b2015b2f642551828
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/general_language_weight_architecture.md
    source_path: C:/权重研究/general_language_weight_architecture.md
    source_sha256: f670a3021b94792f092c7b404b9037890b213045d810b23daffed3653bb2a3d7
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/WEIGHT_SOURCE.md
    source_path: C:/权重研究/WEIGHT_SOURCE.md
    source_sha256: 50094d584afe0f87af804edc18437cbce9951f7c0fbf9252bb0a09b7fa216e18
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/35b_general_language_analysis.md
    source_path: C:/权重研究/35b_general_language_analysis.md
    source_sha256: c98d305d92bf598e123eb1e462f0f4da0eecf5c8e86b26e986aec4aa54b3a295
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/experiment_log.md
    source_path: C:/权重研究/experiment_log.md
    source_sha256: be0208f80743036e88b21b363423374ebfc4df39db2346a3a6a20fc009b50006
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/psi_lang_program_manifest.json
    source_path: C:/权重研究/psi_lang_program_manifest.json
    source_sha256: 73eae4778f8500daeb771fb7d471ca1c92a130bec5821d5400d7bdcd4e2d8630
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/task_plan_20261207.md
    source_path: C:/权重研究/task_plan_20261207.md
    source_sha256: 2a6c693a7ba022ca0ac34145deb21a9abdbe19f587ca765b8c7aee90dc61cf65
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/psi_lang_notebook.md
    source_path: C:/权重研究/psi_lang_notebook.md
    source_sha256: fcad533e1274683eb8a8f670e674b4f12a4190083a6d7b8cdc5b6a624281c580
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/psi_lang_compiler.py
    source_path: C:/权重研究/tools/psi_lang_compiler.py
    source_sha256: 88ead126fa7def678ce1f681bf1ac1821a3495bc9bcc96cdfdda8268d0250b23
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/intelligence_skeleton.py
    source_path: C:/权重研究/tools/intelligence_skeleton.py
    source_sha256: 02fea3a637c368a740b64090b8222d49ef4eb3af25313e9945de4b1b1a050982
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/psi_compiler_real.py
    source_path: C:/权重研究/tools/psi_compiler_real.py
    source_sha256: e2dcd590fd5f4054bc707284a5a78af6533943f9831af858c81b8a068466673d
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/psi_induction.py
    source_path: C:/权重研究/tools/psi_induction.py
    source_sha256: cd44fb5f246e68d248376a6e5090a9537573fcaf82ff4d215ae855ecbea58d81
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/psi_cot.py
    source_path: C:/权重研究/tools/psi_cot.py
    source_sha256: e51c8c6007b3eb5d6cb074201139a1163f666a1c72f140c7d5a73457e2e0e951
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/psi_universal_write_law.py
    source_path: C:/权重研究/tools/psi_universal_write_law.py
    source_sha256: f5290aeb3f8ddd1562568b4dcd504dcf2f38049973e4fdf3a1cf930f3015dac5
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/psi_composition_algebra.py
    source_path: C:/权重研究/tools/psi_composition_algebra.py
    source_sha256: b81133541728370ea94cd7706857ba1b80bd90151cf8ae0af8f5f11a47d8325d
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/psi_generative_primitives.py
    source_path: C:/权重研究/tools/psi_generative_primitives.py
    source_sha256: 1c3fcfae4c552336d3df7080e28b941be3440bf69a631bf41f21409e16f020d7
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/psi_lang_program.py
    source_path: C:/权重研究/tools/psi_lang_program.py
    source_sha256: f4938318b13c2621fc6000b8eea266a46781032f6b3e65ba0ee10e3de851bf90
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/psi_recurrent_capacity.py
    source_path: C:/权重研究/tools/psi_recurrent_capacity.py
    source_sha256: 54e29147de0bf8566e9b6e9b1814fdae204ebeb937358193b3167824c846e8a0
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/psi_general_lang.py
    source_path: C:/权重研究/tools/psi_general_lang.py
    source_sha256: 22c5a6c5e3cd4b15ea608af5ca9f715f505ae59fbf6ff450605ac82513368397
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/fourier_program_demo.py
    source_path: C:/权重研究/tools/fourier_program_demo.py
    source_sha256: 1a6bc766525e93d35078d7d2934f77cfd90df6fa5040b9765dfb4b44da3e5c4e
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/qwen_induction.py
    source_path: C:/权重研究/tools/qwen_induction.py
    source_sha256: 3eb5e654b6f4f3b11a002d0efb65c8530e23d0cea34d8e49cef916ff6f8dabe5
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/psi_compiler.py
    source_path: C:/权重研究/tools/psi_compiler.py
    source_sha256: 7f7ae07f9c48d22ec4b54ceb053aa8ae491bf2a03bec155f1467d20e2542d414
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/psi_ceiling.py
    source_path: C:/权重研究/tools/psi_ceiling.py
    source_sha256: 56d94c82bb5012f3b073904a68d7607e7279d3b40c5cc833b8573b1cf4cdf40c
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tmp_psi/run_native_dump.py
    source_path: C:/权重研究/tmp_psi/run_native_dump.py
    source_sha256: 2707bc97b3575e4d844e7a175e40efca5d4960815aabd62bb75e055619b2dbeb
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tmp_psi/native_prompts_20261208.py
    source_path: C:/权重研究/tmp_psi/native_prompts_20261208.py
    source_sha256: bf187dc1c0183befa0a12f63889b4bb2670d4373106cd82526f9fbf8c61c9024
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tmp_psi/int8_mmap_cache.py
    source_path: C:/权重研究/tmp_psi/int8_mmap_cache.py
    source_sha256: 5350a6f4466d248e7a277995524476ee0daecfa704d8c34233798c8866cf494c
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tmp_psi/native_full.py
    source_path: C:/权重研究/tmp_psi/native_full.py
    source_sha256: 1e5503cd0cbc6b8a364f3907f77b53a52c40d9b11c825bbc4bedf0666ede3254
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tmp_psi/native_torch.py
    source_path: C:/权重研究/tmp_psi/native_torch.py
    source_sha256: 5d939f96302b8bdeaed7001113214bbed962db0e9eca912398b0e2a7af673317
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tmp_psi/native_life.py
    source_path: C:/权重研究/tmp_psi/native_life.py
    source_sha256: d7df0968320f6058a6f933ae9243dd020cf351e675ad0602c4697727fc998681
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tmp_psi/native_forward.py
    source_path: C:/权重研究/tmp_psi/native_forward.py
    source_sha256: 5d96a27505a2c23af37c9c427648b5ed83fda2dfed539e8f20c1290d389ffd27
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tmp_psi/native_compile.py
    source_path: C:/权重研究/tmp_psi/native_compile.py
    source_sha256: 33dafc58ce9bf78627bca8a4d4a3b55fcaed0a956af433436752fd123d9fd1e2
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tmp_psi/run_activation_dump.py
    source_path: C:/权重研究/tmp_psi/run_activation_dump.py
    source_sha256: a37acd2735f348edddf5770102ac983064ed5fef875786c2b00fcfc270febf9d
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tmp_psi/run_attn_dump.py
    source_path: C:/权重研究/tmp_psi/run_attn_dump.py
    source_sha256: fd098d440f84cf104c38c2d6bf2a467d23a56dce7073434d9219d7aec2124553
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tmp_psi/run_long_dump.py
    source_path: C:/权重研究/tmp_psi/run_long_dump.py
    source_sha256: cb6686443527fa86749c30377729548cedba5fdc2fba8f3a3bf3d13a70191e2f
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tmp_psi/run_layers_all_dump.py
    source_path: C:/权重研究/tmp_psi/run_layers_all_dump.py
    source_sha256: 9894d1b9c10df895d339af612454e74a901d02aa34974258cfaa9f3e3d569c5b
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tmp_psi/run_multitask_dump.py
    source_path: C:/权重研究/tmp_psi/run_multitask_dump.py
    source_sha256: 4b7fee5ba22b8541bc88eb20b3d512b3f9f40cf60c9818fedb463c2334068c75
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tmp_psi/run_manifold_long_dump.py
    source_path: C:/权重研究/tmp_psi/run_manifold_long_dump.py
    source_sha256: 626b119f4525af5eac6dcc2feb273300edc39cc4bee09724342b66241dfe62aa
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tmp_psi/analyze_activations.py
    source_path: C:/权重研究/tmp_psi/analyze_activations.py
    source_sha256: 0ece6ea66b5a55563377472fbcdf26fa3586e0f1a0e13ba4970aac37c6d418a2
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tmp_psi/extract_mmproj.py
    source_path: C:/权重研究/tmp_psi/extract_mmproj.py
    source_sha256: 75d2f851c16e0ed9ae1377df61a8296281e11169f6d3dbf341c145a6ea368916
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tmp_psi/mech_weight_forward.py
    source_path: C:/权重研究/tmp_psi/mech_weight_forward.py
    source_sha256: 7c3c42177c0da17769d49f5c20f192de3702701056544ebcec48030eb2d4e5b0
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tmp_psi/build_weight_source.py
    source_path: C:/权重研究/tmp_psi/build_weight_source.py
    source_sha256: c893f3840ea37e239bd9f127e8fd6449f10fa91b618bb6641d2d786d7a395ca9
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tmp_psi/reconstruct_output_head.py
    source_path: C:/权重研究/tmp_psi/reconstruct_output_head.py
    source_sha256: 0bedc11e1cd501b9e326e5b1d2bf80db331586c6f7f01a3f13252940c365d8ad
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tmp_psi/verify_gdn.py
    source_path: C:/权重研究/tmp_psi/verify_gdn.py
    source_sha256: 65e6307ddf9f168d2e27ffbcd0280b3e17aabc31f29920d2068453757df93dd4
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tmp_psi/verify_attn.py
    source_path: C:/权重研究/tmp_psi/verify_attn.py
    source_sha256: a161881a509455fb3581d825c7f2890adba86dbcb754b1d6270291c7dffd8dd8
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tmp_psi/verify_hc.py
    source_path: C:/权重研究/tmp_psi/verify_hc.py
    source_sha256: e32d127c802eb364b3f91bbd7532dfaf9aa0f6dd86afb503bcfbc3da2349a755
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tmp_psi/verify_ple_combine.py
    source_path: C:/权重研究/tmp_psi/verify_ple_combine.py
    source_sha256: 9e2c5388bf46affbe6a9c6e5cb70f9f38f523e2b41709e9351a5623431d63374
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tmp_psi/verify_hc_ffn.py
    source_path: C:/权重研究/tmp_psi/verify_hc_ffn.py
    source_sha256: 6dc151117ccaa1634582b4150282489b9218e65b41a1506f783a62ad8e729435
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tmp_psi/verify_engram.py
    source_path: C:/权重研究/tmp_psi/verify_engram.py
    source_sha256: c7d8838fcb5b86cbd56f871b168b88d03b968d53ed660cc58b19e5b6b767b75f
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tmp_psi/resident_engine.py
    source_path: C:/权重研究/tmp_psi/resident_engine.py
    source_sha256: 4000a943c9e5338a3dfa251b8761919b85d15007e368bf4b8e7dd8b78cba8499
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tmp_psi/d1536_full_forward.py
    source_path: C:/权重研究/tmp_psi/d1536_full_forward.py
    source_sha256: f1b6e593427d9d096bfa13cba4a647b95aa049793c956d29ea35409bb56223c6
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tmp_psi/real_moe_full_forward.py
    source_path: C:/权重研究/tmp_psi/real_moe_full_forward.py
    source_sha256: 7316baf9144763919a3bf4b4afa5b50013fd1efc5045ed62ea4d98573a082d5d
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tmp_psi/native_torch_dml.py
    source_path: C:/权重研究/tmp_psi/native_torch_dml.py
    source_sha256: 693de7d3bdb7eb6fdb3b224406afa14441527badb423233f1608c3a3c37aa550
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/reverse_35b/intelligence_skeleton_full.json
    source_path: C:/权重研究/reverse_35b/intelligence_skeleton_full.json
    source_sha256: e6d07357425426eabfe1fb405355bd00334dcb8a46d322d5876ce006e090345d
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/reverse_35b/intelligence_skeleton_regression.json
    source_path: C:/权重研究/reverse_35b/intelligence_skeleton_regression.json
    source_sha256: bcd7f3580ca86fe013c69760e2598c3cbe717d13eff5971c63143bb6e9309243
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/reverse_35b/evidence_repair_20261206/reasoning_answer_emergence.json
    source_path: C:/权重研究/reverse_35b/evidence_repair_20261206/reasoning_answer_emergence.json
    source_sha256: 9f5fb84fc4c745eb1cbb9aa1848c74b5be75377c1c9a983abfe49b127d2459ad
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/reverse_35b/evidence_repair_20261206/reproduce_hc_modes_gpu.py
    source_path: C:/权重研究/reverse_35b/evidence_repair_20261206/reproduce_hc_modes_gpu.py
    source_sha256: 8a438bf6327c42ccd31ef343b9b84e74f79f58b210b01e97045b6681a4f45d45
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/reverse_35b/evidence_repair_20261206/run_diverse_dump.py
    source_path: C:/权重研究/reverse_35b/evidence_repair_20261206/run_diverse_dump.py
    source_sha256: e651e448630e7a1d1f6009e8ce7f4bebb3082d1d6d72a8d227818c9fa222f8a0
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/evidence/psi_compiler/result.json
    source_path: C:/权重研究/evidence/psi_compiler/result.json
    source_sha256: bdaee27d17ff6597eb1e719a95e62cb3a957973dbe8e3eb1e12c0376aa24c7b9
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/evidence/psi_ceiling/result.json
    source_path: C:/权重研究/evidence/psi_ceiling/result.json
    source_sha256: b7de46ee2cc05e46cc7e5897466b71ced41b3a8979e07afd2996bb143fd5bdde
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/from_dump/birth_backup_20261208/native_compile.py
    source_path: D:/权重研究_dump/birth_backup_20261208/native_compile.py
    source_sha256: 33dafc58ce9bf78627bca8a4d4a3b55fcaed0a956af433436752fd123d9fd1e2
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/from_dump/birth_backup_20261208/native_forward.py
    source_path: D:/权重研究_dump/birth_backup_20261208/native_forward.py
    source_sha256: 5d96a27505a2c23af37c9c427648b5ed83fda2dfed539e8f20c1290d389ffd27
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/from_dump/birth_backup_20261208/native_full.py
    source_path: D:/权重研究_dump/birth_backup_20261208/native_full.py
    source_sha256: a57461f9628f2d11eaac19bbfaa4a55c8cf9a379cec5817c63312173deec6de5
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/from_dump/birth_backup_20261208/BIRTH.json
    source_path: D:/权重研究_dump/birth_backup_20261208/BIRTH.json
    source_sha256: 39c85f6578af09df4fecf93cdeb64e5b683a4684a14c9050e4fa3dc4d1a98cff
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/from_dump/birth_backup_20261208/weight_manifest.json
    source_path: D:/权重研究_dump/birth_backup_20261208/weight_manifest.json
    source_sha256: 321616ae861487e78016d01c3796b81eccb983714daa0c232327855e0166dacc
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/from_dump/native_life_feedback.log
    source_path: D:/权重研究_dump/native_life_feedback.log
    source_sha256: 8ce373ee1a2913db47db8cf78e07831d1d253ea996b8304456c506de43a2dd92
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/from_dump/activations_native_20261208/prompts_capture.json
    source_path: D:/权重研究_dump/activations_native_20261208/prompts_capture.json
    source_sha256: 2c40ce7fc6afd4a8710dba79c54fa27e9bad57e9807e9319c18cc25fb7cc6fe7
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/from_dump/activations_native_20261208/run_console.log
    source_path: D:/权重研究_dump/activations_native_20261208/run_console.log
    source_sha256: d249a6fe07394239336fba566d1c5b47de39f27b0b243ba71e26130e882ba884
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/from_dump/native_torch_20261208/latest/sleep_log.jsonl
    source_path: D:/权重研究_dump/native_torch_20261208/latest/sleep_log.jsonl
    source_sha256: bddf317fb05f02df5555ce857e1802d45f5a01c8242a3b048fd8d818fc9b9ac3
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/from_dump/native_torch_20261208/arm_s2e4_r8_good/ret_ckpt.json
    source_path: D:/权重研究_dump/native_torch_20261208/arm_s2e4_r8_good/ret_ckpt.json
    source_sha256: be0264ebb0f280c95d888c49e3cd21ce15b90036af1197e2d3c696c421ac4882
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/from_dump/native_torch_20261208/arm_s2e4_r8_bad/ret_ckpt.json
    source_path: D:/权重研究_dump/native_torch_20261208/arm_s2e4_r8_bad/ret_ckpt.json
    source_sha256: ce64fea92e5cb13cfac119e4bb08d32f87c370921b756768049ba8561c3df3bd
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/add_markers.py
    source_path: C:/权重研究/tools/add_markers.py
    source_sha256: d8c23d9c8444e374c9d7c3c03631449f94461d16c0396b2799af1bb10f841dee
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/build_surface_map.py
    source_path: C:/权重研究/tools/build_surface_map.py
    source_sha256: 42af864a6c54aef11599fe1c4609c25d4dcb7230206b8b9e5e1d4713aa162e77
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/extract_ov_gpu.py
    source_path: C:/权重研究/tools/extract_ov_gpu.py
    source_sha256: c1cb2e06f9f288c9516c172038a4b1b5263081ead6e8931ceb41f7c2652738c1
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/fix_paths.py
    source_path: C:/权重研究/tools/fix_paths.py
    source_sha256: 751a040305e21b923b6b7e95cdb5aaaf3788e2fcc61aab3595e400368969c753
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/full_parse_35b.py
    source_path: C:/权重研究/tools/full_parse_35b.py
    source_sha256: 49001d553f8105950a334aba0db49ba249437c455c22d0d709f01e6ae660e759
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/gen_kb.py
    source_path: C:/权重研究/tools/gen_kb.py
    source_sha256: a13c8ead5d2d97f36bf68f75514e5d6be9c4b766f1811a70420125e84a396bb4
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/gen_log.py
    source_path: C:/权重研究/tools/gen_log.py
    source_sha256: 26a7befe84896ba31caf66f82b3075839520e4bf02bc91bdf642bd62fbd777d9
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/gpu_head_analysis.py
    source_path: C:/权重研究/tools/gpu_head_analysis.py
    source_sha256: 46615ca2bdd2d6428e029919e1e7b1e3dae2954bb1e4d818cc917ff1812329ed
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/grok_lang_demo.py
    source_path: C:/权重研究/tools/grok_lang_demo.py
    source_sha256: af6587dc93caffd2c0dd7373631667a813e80aef562cbbf31beb102fcb01bf18
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/grok_permodel_edit.py
    source_path: C:/权重研究/tools/grok_permodel_edit.py
    source_sha256: 7bac98ff40c8f62eaad81e61b48f91d8ff7d900157e92c74970d0c09c6f7469a
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/grok_program.py
    source_path: C:/权重研究/tools/grok_program.py
    source_sha256: 32bb4f5c89708ad61c69f52687d0b415740393d05b823cd0c903d6177eeb01ca
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/heads_9b.py
    source_path: C:/权重研究/tools/heads_9b.py
    source_sha256: 2fc6ef14e610fff5f2501e80c60130bd630b0aabbf38620b3ead7834b264e7d9
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/launch_35b_kb.py
    source_path: C:/权重研究/tools/launch_35b_kb.py
    source_sha256: 79299321fddec8de9e13da2521e4a85599ea5a6acc83609c7b42f4f6b5b8939b
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/launch_9b_detached.py
    source_path: C:/权重研究/tools/launch_9b_detached.py
    source_sha256: d55cda7e3979785ac4803596b92ce42e79f0876f65f01c6ed351e270ce7c93f8
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/launch_server_detached.py
    source_path: C:/权重研究/tools/launch_server_detached.py
    source_sha256: 581cfd8290907f7c993772143a3962ebd9163cf52fc400f235e6eb091811e24f
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/opus_parse.py
    source_path: C:/权重研究/tools/opus_parse.py
    source_sha256: 7ce5bde623a07110fe9ab52e4b6a5a18bb0a38e8c00491cec3721a08d8a26ab4
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/psi_chat_cli.py
    source_path: C:/权重研究/tools/psi_chat_cli.py
    source_sha256: 4527a1ce1172acb092831fef2b45a9c5f5b6bb146e3dd9b9a98da1dc53648731
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/psi_chat_gui.py
    source_path: C:/权重研究/tools/psi_chat_gui.py
    source_sha256: 8e35271da83cf4088a996982a8232f8dc502a30d67cfe0dcdcfb7e096c6420a1
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/psi_chat_scale.py
    source_path: C:/权重研究/tools/psi_chat_scale.py
    source_sha256: 4925d10b1972bae75a4be26bc064306f1a93f60e560b828f6e032db5a7860a27
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/psi_circuit_reverse.py
    source_path: C:/权重研究/tools/psi_circuit_reverse.py
    source_sha256: 261577a631ad5a08e45b03782f617ff46fe37fc152961f5aec12e7772d012531
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/psi_clean_write.py
    source_path: C:/权重研究/tools/psi_clean_write.py
    source_sha256: 303df764a7031c85259fcba109658a0856b803b95f4fd765217f179eefaf842b
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/psi_complete_language.py
    source_path: C:/权重研究/tools/psi_complete_language.py
    source_sha256: 6913b2324a0699794f6c161ed9f47215eaebd41d4d826792eaa9216841d18c7c
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/psi_compose.py
    source_path: C:/权重研究/tools/psi_compose.py
    source_sha256: 163fd040366abfa6a21aacf152887c1674af574c6d91805e7b14f038c993e60b
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/psi_dialogue.py
    source_path: C:/权重研究/tools/psi_dialogue.py
    source_sha256: 5f4c27b814b7862f4445e43197b80f1528e950530b977d2f9043f60389441c9c
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/psi_dialogue2.py
    source_path: C:/权重研究/tools/psi_dialogue2.py
    source_sha256: b6f62bceee36714d99b86c887602aa7ab812b54f9a0f9ecc296119c51aa9d46d
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/psi_embed_additive.py
    source_path: C:/权重研究/tools/psi_embed_additive.py
    source_sha256: 40ac25c5b3276871fb8686883d88751d5cf047cf11f5fdbb97ad5ec91e9a8037
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/psi_embed_transfer.py
    source_path: C:/权重研究/tools/psi_embed_transfer.py
    source_sha256: 4ab67bb00cf50688f403c216df3a90ac6cdb9ef776d46a4dfcae0476360d3c29
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/psi_generate.py
    source_path: C:/权重研究/tools/psi_generate.py
    source_sha256: 3993a974a74f94a0b5f1b1ac67a61217ff375a16da331587452a5ee88fc5e7c2
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/psi_generate_real.py
    source_path: C:/权重研究/tools/psi_generate_real.py
    source_sha256: 43a05250ca3213f44ab023f1d363660be083256ebaef6806fcb25be8b6b2c1f1
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/psi_halluc_proxy.py
    source_path: C:/权重研究/tools/psi_halluc_proxy.py
    source_sha256: b620d355aff3b93ee4cb4a256b69c6067605890a4f61900e85d325ce9197c43c
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/psi_halluc_watch.py
    source_path: C:/权重研究/tools/psi_halluc_watch.py
    source_sha256: 0bf33bb47259187ffd706349ae50f5a2c8a897171a776644ef6d6d136b3d5592
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/psi_init_speedup.py
    source_path: C:/权重研究/tools/psi_init_speedup.py
    source_sha256: fa131b8582f3d186ebd127239572de0a523b06cbd1ccfd6da4eaffed86d66fc2
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/psi_lang_real.py
    source_path: C:/权重研究/tools/psi_lang_real.py
    source_sha256: 204a8a73ae3099153e90b8b94940bdea211d25b0bd47da1ec9b3efd0e0ff86fa
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/psi_life_primitives.py
    source_path: C:/权重研究/tools/psi_life_primitives.py
    source_sha256: dff0555fe13a45b737e9547e70e7a49bf13dfe09201bff06e89f5030deebe9a1
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/psi_life_wholesale.py
    source_path: C:/权重研究/tools/psi_life_wholesale.py
    source_sha256: fdd63948d4911e3d95b96412befa3ac7c9d12dfc8bb289663b3ccbb2b02be918
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/psi_primitives_complete.py
    source_path: C:/权重研究/tools/psi_primitives_complete.py
    source_sha256: 03323a9d65280677e5e567185bbea94a7539fb86355b978a95390a53f06bf698
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/psi_rag.py
    source_path: C:/权重研究/tools/psi_rag.py
    source_sha256: 38a8a477be6c55f615c3b9a3d8d6746e3c0f7f023adaf71be43ad4e98709c56b
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/psi_reverse.py
    source_path: C:/权重研究/tools/psi_reverse.py
    source_sha256: 291bb8300df423c8952da53e812f380134d121f31a9e515433599db48d209762
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/psi_speak.py
    source_path: C:/权重研究/tools/psi_speak.py
    source_sha256: 5697e5bc8946a0f63392cc08c2634144881839dd29215dc38fed93fd58172b96
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/psi_speak2.py
    source_path: C:/权重研究/tools/psi_speak2.py
    source_sha256: eea7b0c289bd5e0af2dd4259c49dd895f258aa5658b5fe0906131082136a4c7b
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/psi_superposition.py
    source_path: C:/权重研究/tools/psi_superposition.py
    source_sha256: e5cfde93f1f4ab06d0650ed4510086d996d01622fb9c55ea2905d12fd4a17b4f
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/psi_thinking_proxy.py
    source_path: C:/权重研究/tools/psi_thinking_proxy.py
    source_sha256: e6270964c437be4e2f0523821a0cd61cf9fdecc6e2e5cf261876af48769fc958
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/psi_thinking_server.py
    source_path: C:/权重研究/tools/psi_thinking_server.py
    source_sha256: 674c387f6523a78c47f65f8c3e86248c720593924c1512250b9fb37e49be2511
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/psi_transfer_35b_9b.py
    source_path: C:/权重研究/tools/psi_transfer_35b_9b.py
    source_sha256: 0d4b359ae05cea92466d8186ebae7f5cc8f42932a60aa13a5c0175441966c411
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/psi_vocab.py
    source_path: C:/权重研究/tools/psi_vocab.py
    source_sha256: d9d19545c30432a1effddec2abc88aeeef3888c6863c46f087d9d9c814c58413
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/psi_vocab_lang.py
    source_path: C:/权重研究/tools/psi_vocab_lang.py
    source_sha256: fb9be94d18a1f0cdafdb95f78ea7ad28f272a07a367c63b80c590641197f1739
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/psi_write_language.py
    source_path: C:/权重研究/tools/psi_write_language.py
    source_sha256: 750ed1072cafdaec0b06e3993ebdc10f3750ef3d0d2e1084a33f5cb22a4b3ccf
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/qwen4_cot.py
    source_path: C:/权重研究/tools/qwen4_cot.py
    source_sha256: 1b8565afc80007cc9db1376984f3315e26b1ff05e3491110ae04618ac10a99d0
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/qwen4_halluc_test.py
    source_path: C:/权重研究/tools/qwen4_halluc_test.py
    source_sha256: 43f3d98bf2126b3be48aa98064c408842b699fb7088da5870b77bfa0a41dc985
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/qwen4_longctx.py
    source_path: C:/权重研究/tools/qwen4_longctx.py
    source_sha256: 788833147e4ac41f1b9c825b968f97655c7b7786cf4ceb8996b8d005bd753f50
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/qwen4_longctx_fix.py
    source_path: C:/权重研究/tools/qwen4_longctx_fix.py
    source_sha256: c986ee5192248142e7be2d6bcd49dd4554537acfb477649f7efc0f3e9428e24b
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/qwen4_multiturn.py
    source_path: C:/权重研究/tools/qwen4_multiturn.py
    source_sha256: fa21ac71ccfcf61b828141d91178ad8c4f63b089f66b395127fc8e9d59923c8c
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/qwen_causal.py
    source_path: C:/权重研究/tools/qwen_causal.py
    source_sha256: 4797fab6fefd69cf49c0d7654758dab3a46164760767d7373f15c9120462925a
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/qwen_chat_cli.py
    source_path: C:/权重研究/tools/qwen_chat_cli.py
    source_sha256: d3db695663dcacb1bb8c4e2162e3ff5f1db5d0a86e4c818e735754b962ffb1c1
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/qwen_circuits.py
    source_path: C:/权重研究/tools/qwen_circuits.py
    source_sha256: d695ab817640b6cb87cd42c58d4640a0d3585a9a5ff5394df2d08e91d8a8bed7
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/qwen_context_fix.py
    source_path: C:/权重研究/tools/qwen_context_fix.py
    source_sha256: 950dba6abfe8e8b2ae0cb4667f46adc5821a1a5aacf6a95bfa1a1f11f907674d
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/qwen_context_loss.py
    source_path: C:/权重研究/tools/qwen_context_loss.py
    source_sha256: 4426536182e0169fc1d2c17a54db64d65b3f4539c04db34309bbabd16704606c
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/qwen_fullmap.py
    source_path: C:/权重研究/tools/qwen_fullmap.py
    source_sha256: 8d1ab47b87a0ec0cbbad5b74d7ac5b3d17ed025adf5202c97f71ec35e6915796
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/qwen_halluc_internals.py
    source_path: C:/权重研究/tools/qwen_halluc_internals.py
    source_sha256: 27f8228ccde4f5151cbf0be955fd1b07ed8b347d3215f575e0fec15ce3262338
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/qwen_halluc_reduce.py
    source_path: C:/权重研究/tools/qwen_halluc_reduce.py
    source_sha256: eedecab0c975255975c878db667af17170af6c9b1cfd9f8b2d7f612e8eaf9e08
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/qwen_hallucination.py
    source_path: C:/权重研究/tools/qwen_hallucination.py
    source_sha256: 7e1038f8355a2633c7ecbdc8251f834e9abab595110ea03114eeee0de78a55d9
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/qwen_lesion.py
    source_path: C:/权重研究/tools/qwen_lesion.py
    source_sha256: 7a2900655ef3076bc18320270fc0eb9ebf5f91c103a10ddb21645d4cf15ff44d
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/qwen_longctx.py
    source_path: C:/权重研究/tools/qwen_longctx.py
    source_sha256: 220f4861a726f16e0cd52c1886394a624898d2dc31ff6779049dbbf102310e6c
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/qwen_longctx_surgery.py
    source_path: C:/权重研究/tools/qwen_longctx_surgery.py
    source_sha256: 208807c9290a78d2ad77900ac259d6329bf9bf351ef3cb7ab8e88b9aa9be2db1
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/qwen_macro_stats.py
    source_path: C:/权重研究/tools/qwen_macro_stats.py
    source_sha256: 6bf8e17e8cd8aa535c8bb0a566060afaa70ea4342bc254132b070a83af9e3d4f
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/qwen_mlp.py
    source_path: C:/权重研究/tools/qwen_mlp.py
    source_sha256: 8c74efbde192840db1a8b0bdcf1fbc576136e0caee6bb36f3c740da1b63317fd
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/qwen_mlp_map.py
    source_path: C:/权重研究/tools/qwen_mlp_map.py
    source_sha256: 5cec4f806cea7d5a88e1d80b23ac3dafdf1e980fd199dc6b150a36176ee40982
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/qwen_rag_fix.py
    source_path: C:/权重研究/tools/qwen_rag_fix.py
    source_sha256: 5faed74f445ed57094d6b6d948249cb74d66275dad6a252a431f08557ee7414c
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/qwen_reasoning.py
    source_path: C:/权重研究/tools/qwen_reasoning.py
    source_sha256: 3b8090c40ec81a5ae4839297fa9458229f0cb304f29892ddd42b85627569ae73
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/qwen_surgery.py
    source_path: C:/权重研究/tools/qwen_surgery.py
    source_sha256: 9401ad63c0b5b2d8f8031762b98852f12681ce34065b7df3d9b64795c259b598
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/qwen_univ_vocab.py
    source_path: C:/权重研究/tools/qwen_univ_vocab.py
    source_sha256: 6a113aaae2b502296c7e334b80da1468a153f8ad6cd46899c1c5c4ef2049a1f2
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/qwen_wordseg.py
    source_path: C:/权重研究/tools/qwen_wordseg.py
    source_sha256: af12cc1100a0fc469e9c372a07e963116a5a420c24a9d0b156b6545382647b1c
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/reverse_35b_weights.py
    source_path: C:/权重研究/tools/reverse_35b_weights.py
    source_sha256: e6614606fdf31da25b76458819f15fa61cabea3e1ec86542ca30c7920f130424
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/start_model_512k.py
    source_path: C:/权重研究/tools/start_model_512k.py
    source_sha256: b64e064412099edcf7cd9ab78ce286ee205498eefaa415ea623bf2dfddf23159
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/validate_token_contract.py
    source_path: C:/权重研究/tools/validate_token_contract.py
    source_sha256: 6b6ad82f01498e18f748ce29eab35170860526249b88db4e451ed54759041894
    copied_at: 2026-12-18
  - path: code/proj-ext-weight-research/tools/write_transfer_gguf.py
    source_path: C:/权重研究/tools/write_transfer_gguf.py
    source_sha256: 71b00450019030616da0b5fe4980ca00ea518c4079c1a3e3409418c9fc84ed00
    copied_at: 2026-12-18
  - code/proj-ext-weight-research/_MANIFEST-sha256.tsv
---

# D:\权重研究_dump —— 权重张量 / 激活 / life 快照原料库

> **2026-12-18 全量文本补录**：`C:\权重研究` 全部 5,874 个技术文本（78.66 MB）已逐字入库 `code/proj-ext-weight-research/`（保持相对层级，全量 sha256 见 `_MANIFEST-sha256.tsv`，5,885 行）；本卡 `salvaged_code` 列 148 个关键 + manifest。dump 里的 11 个文本也已在库（`from_dump/`）。

## 是什么

`D:\权重研究_dump` 是已停的权重研究分支留下的**原料库**（`material_only: true`：过程/口径在 `proj-ext-weight-research`，这里只放原料的体量、来源、重建与损失边界）。它不是源码仓库：dump 根只有 6 个子目录 + 1 个 442 B 的 `native_life_feedback.log`，**没有 README**；唯一自带说明是 `birth_backup_20261208/BIRTH.json` 的 188 B。说明文档、生成脚本与结论都在 `C:\权重研究`。

实测（2026-12-18，PowerShell 递归 `Get-ChildItem -File | Measure-Object Length -Sum`；GB 为二进制单位）：

| 子目录 | 文件数 | GB | 字节数 | 是什么 |
|---|---:|---:|---:|---|
| `qwen4_35b_tensors_f32/` | 911 | 133.72 | 143,585,043,840 | 35B 主干 911 张量的 f32 反量化 .npy（IQ4_XS → f32） |
| `qwen4_int8_mmap/` | 1,822 | 33.56 | 36,034,129,856 | 911 张量的 int8 `.q.npy` + f32 `.scale.npy`（mmap 友好） |
| `activations_native_20261208/` | 41,535 | 19.22 | 20,641,470,926 | 54 个 prompt 的原生前向激活（.f32）+ manifest/run_status |
| `old_activations_archive/` | 14,825 | 8.01 | 8,600,903,699 | 9 类旧激活 dump（激活、长序列、多任务、消融…） |
| `native_torch_20261208/` | 14 | 6.07 | 6,514,242,040 | native_torch 的 weights.pt + life_state.pt 快照（5 套） |
| `birth_backup_20261208/` | 7 | 0.14 | 151,313,568 | 出生快照：writable_initial/latest.npz + 引擎代码 + manifest + BIRTH.json |
| `native_life_feedback.log` | 1 | 0.00 | 442 | 反馈三臂探针 log |
| **合计** | **59,115** | **200.73** | **215,527,104,371** | |

父目录实测 200.73 GiB 与任务给定 200.73 GB 一致。`qwen4_int8_mmap` 实测 33.56 GB（36.03 GB 十进制），而 notebook 19004 自述「int8+scale 911 个=29.3GB」——**口径/时点差异未核，本卡一律以实测 33.56 GB 为准**。

`C:\权重研究\psi_compiler_real\qwen4_35b_tensors` 是指向本 dump `qwen4_35b_tensors_f32` 的 **junction**；删 D 的 f32 会让 C 侧那个路径失效。`C:\权重研究\transfer_35b_9b` 与 `C:\权重研究\tmp_psi\verify_large_skeleton.pt` 等**不在** dump（在 C 侧项目，另一卡）。

## ★ 原理（它为什么这么做 / 机制是什么）

这是原料型对象，本身不含「原理」，但要读明白每个目录是什么、为什么这么存：

1. **f32 张量目录 = 可直接用 numpy/torch 做的权重对账底本。** 由 `tools/psi_compiler_real.py` 的 `real35b` 分支把 IQ4_XS GGUF 逐张量 `dequantize` 成 float32 并 `np.save`。911 个 .npy 与 `birth_backup_20261208/weight_manifest.json` 的 911 个键一致；无 `.npz` 或索引。它不是源模型的「无损原版」（源是量化），对拍时的量化地板约 1–2% rel L2（`WEIGHT_SOURCE.md` 对账）。
2. **int8 mmap = 为内存/磁盘压缩的按需读副本。** `qwen4_int8_mmap/{name}.q.npy`（int8）+ `{name}.scale.npy`（f32）；使用方 `native_torch.py` / `resident_engine.py` 以 `mmap_mode='r'` 打开，按需 `q.astype(np.float32) * scale`。stored as 1822 = 911×2，与 911 张量一一对应。
3. **原生激活 dump = 用 llama.cpp 的 `llama-eval-callback.exe` 在 35B 前向中按名字过滤落盘的原始张量**（.f32 裸小端、无头）。`activations_native_20261208` 是 2026-12-08 用 54 个 prompt 采的「原生编译」验收/诊断数据：6 类各 9 条——dialogue / knowledge / reasoning / code / instruction / continuation（后两类含真实语料窗；prompt 集来自 `native_prompts_20261208.py`，读 `clean_c.jsonl`）。`prompts_capture.json` 有 54 条 prompt 全文。
   - 每条 prompt 一个目录 `prompt_NNN_<id>/`，内含 `manifest.jsonl`（每行 `{idx,name,ne,file}`，本轮读的 prompt_000 有 **764** 行）、`request.json`、`*.f32`、日志、`status.json`。`run_status.jsonl` 逐 prompt 记录 `returncode`、`integrity`（`manifest_sha256`, `records`, `unique_binary_files`, `counter_resets`, `size_mismatches`, `status`）与 `spot_check`。
   - **读法（关键）**：磁盘行主序的数组形状是 `reversed(ne)`。例 prompt_000 第一行 `model.input_embed` `ne=[2048,6,1,1]` → 实际 `np.fromfile(...).reshape((6,2048))`；`hc_mixed-0` 的 `ne=[2048,T,1,1]` → 实际 `[T,2048]`（`native_forward.py` 的 `get()` 就写 `reshape(tuple(reversed(r["ne"]))).squeeze()`）。
   - FILTERS（`run_native_dump.py` L31–52 附近）含：`model.input_embed$`, `hc_init$`, `hc_inject`, `hc_mixed-\d+$`, `l_last-\d+$`, `ffn_out-\d+$`, `ffn_moe_out-\d+$`, `ffn_moe_topk`, `ffn_moe_weights_norm`, `linear_attn_out`, `attn_output-\d+$`, GDN 的 `q_conv_predelta/k_conv_predelta/v_conv_predelta/beta_sigmoid/a_softplus/gate/z-\d+$/final_output`, `result_norm$`, `result_output$`。CTX=768；`-ngl 99`；30 GB 磁盘预算；300 s/prompt 超时（脚本常数）。
4. **old_activations_archive = 2026-12-05～12-06 各阶段机制反演用的旧转储**，用同一 `llama-eval-callback.exe` + `--tensor-filter`，环境变量 `LLAMA_DUMP_DIR` 指定落盘目录。9 个 family：`ablation`(baseline,skip_1_30,skip_6,skip_6_17 各 6 条)、`activations`(1982 条)、`activations_diverse`(1608，p0..p7 各 402)、`activations_layers_all`(240)、`activations_long`(894)、`activations_long3`(440)、`activations_manifold_long`(210)、`attn_long`(372)、`multitask`(code/dialogue/fact/math/reason/translate 6 类各 618)；另有 5 个 .npz（含 `gdn_compile_W.npz` 41,944,010 B、`gdn_full_W.npz` 126,094,460 B、`hc_coupling_L0.npz` 33,884,198 B 等）、3 个 .npy、`multitask/comparison.json` 和 25 个 manifest.jsonl。这些是当时被移到 D 的旧转储（notebook 49 号相关行：`旧转储已移D`）。
5. **native_torch_20261208 = 48 号 torch 训练身体的状态快照。** 5 个目录：`initial`(2 files) `seeded`(2) `latest`(4，多 2 个 sleep_log.jsonl) `arm_s2e4_r8_good`(3) `arm_s2e4_r8_bad`(3)。`weights.pt` 是 51 个可写张量（最后 4 层 + 输出 HC，86.3M 参数，f32 0.32 GiB）；`life_state.pt` 含 GDN S/conv、attn KV、PLE 历史、位置 ids、library、优化器态。两个 arm 的 `ret_ckpt.json` 记 rounds=8、lr=0.0002、sleep_steps=8、sleep_every=2、old_per_round=4、n_old=140、seconds=2950.7(good)/2349.4(bad)，并列出 8 个 L0 读数。
6. **birth_backup_20261208 = `native_life.py` 连续生命循环的出生/滚动快照。** `BIRTH.json`: 「出生状态=源npy只读+此引擎代码;可写层(快权重/值表/库)初始为空;连续思维从第一字起潜移默化,每阶段快照另存」。`writable_initial.npz` 66,183,301 B、`writable_latest.npz` 85,003,524 B（`native_life.py` 头注释：快照含全部可写层 S/conv/KV/PLE 历史/位置/ids/nll 账 + 库 + tick 计数 + rng；911 只读权重不入快照）。`weight_manifest.json` 91,844 B 含 911 个张量的 shape/dtype；3 个 .py 是出生时的引擎/编译/前向快照，其中 `native_full.py` **26,968 B, sha256 a57461…，与 `C:\权重研究\tmp_psi\native_full.py`（28,493 B, sha256 1e5503…）不同**——不是同一版本，溯源时这一点很关键（另两个 native_compile.py、native_forward.py 的哈希与 C 侧一致）。

## ★ 怎么实现（方法、命令、参数、阈值）

原料的生成路径（完整可执行版在 frontmatter 的 `reproduce`，这里给要点）：

- **f32**：`& C:\权重研究\gpu_env\Scripts\python.exe C:\权重研究\tools\psi_compiler_real.py real35b` → `GGUFReader` → `dequantize(t.data, t.tensor_type).astype('float32')` → `np.save` 到 `psi_compiler_real/qwen4_35b_tensors`（junction 到本 dump 的 `qwen4_35b_tensors_f32`）；已有跳过。判据：911 个 .npy、911 个 manifest 键一一对应；shard2 的 160M×128 Engram 在同一脚本中按行分块写 fp16 到 `D:\qwen4_35b_engram\per_layer_token_embd_fp16.npy`（不在本 dump）。
- **int8 mmap**：缺失的一环是 D:\权重研究_dump\qwen4_int8\*.npz（**已不存在**）。`tmp_psi/int8_mmap_cache.py` 只把该 npz 的 `q`/`scale` 写成 `.q.npy`/`.scale.npy` 并重读 `np.array_equal` 断言；本轮搜遍 C:\权重研究 的 .py 没找到「f32→int8+scale」的脚本。所以本 dump 的 int8 部分**不能按库内材料完整复原**。
- **native 激活**：`prompts_capture.json`（54 条）→ `tmp_psi/run_native_dump.py` → 对每条 prompt 调 `llama-eval-callback.exe -m <shard1> -p <text> -ngl 99 -c 768 -b 768 -n 0 -t 18 --tensor-filter ...`，`env LLAMA_DUMP_DIR=<...>/prompt_NNN_id`；300 s 超时；单实例顺序、每个 prompt 完成后进程退出。`run_status.jsonl` 写 integrity 检查。54 个正式目录 + 1 个 `prompt_007_dialogue_07_interrupted_migration` 迁移残留。
- **旧激活**：`tmp_psi/run_activation_dump.py`（默认 prompt「中国的首都是」/filters 里含 `Qcur/Kcur/Vcur/attn_*/state_predelta/…`）、`run_attn_dump.py`、`run_long_dump.py`、`run_layers_all_dump.py`（40 层 `l_last-{layer}$`，`-c 4096`）、`run_multitask_dump.py`（6 任务）、`run_manifold_long_dump.py`（layers 0/9/19/29/38，`-c 8192`）、`reverse_35b/evidence_repair_20261206/run_diverse_dump.py`。**脚本现在都把输出写到 `D:\权重研究_dump\activations_rerun_20261210`（不存在）**，且只带默认 prompt；原档的真实 prompt 全集不在库内 ⇒ 只能部分重做。
- **native_torch 快照**：`tmp_psi/native_torch.py` 的 `SNAP = D:\权重研究_dump\native_torch_20261208`；`--stage gate|feedback|retention`；weights.pt≈345 MB / life_state.pt 411 MB（initial）→1.237 GB（latest）；`NT_WEIGHT_SRC=int8` 时用 `qwen4_int8_mmap` 作为源（`native_torch.py` 头 140–150 行）。`sleep_log.jsonl` 记录 episodes/d_new/d_old/pr_before/pr_after 等。
- **birth 快照**：`tmp_psi/native_life.py --stage smoke|feedback|all` 的 `BIRTH` 常量 = `D:\权重研究_dump\birth_backup_20261208`；初始可写层为空，`writable_initial.npz` 是出生快照、`writable_latest.npz` 是滚动快照。
- **mmproj / Engram 不在 dump**：Engram 在 `D:\qwen4_35b_engram\per_layer_token_embd_fp16.npy`（40,960,917,632 B，存在）；mmproj 是 `mmproj_tensors/` 与 `psi_compiler_real/qwen3vl_mmproj_tensors`（C 侧项目内）。

## ★ 参考了什么（对应 frontmatter 的 references）

- 生成/消费脚本：`C:\权重研究\tools\psi_compiler_real.py`；`tmp_psi\run_native_dump.py`、`native_prompts_20261208.py`、`run_*.py`、`int8_mmap_cache.py`、`native_torch.py`、`native_life.py`、`native_full.py`；`reverse_35b\evidence_repair_20261206\run_diverse_dump.py`。
- GGUF 源：`C:\aimodels\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\…-00001-of-00002.gguf` + `…-00002-of-00002.gguf`；读取库 `C:\aimodels\llama.cpp\gguf-py`。
- 转储工具：`C:\aimodels\llama.cpp\build\bin\Release\llama-eval-callback.exe`（`--tensor-filter` / `LLAMA_DUMP_DIR`）。
- prompt 语料：`D:\语料\zh_clean\clean_c.jsonl`（37,516,957,849 B）。
- dump 内唯一自带说明：`D:\权重研究_dump\birth_backup_20261208\BIRTH.json`。
- 无 README；没有外网下载或论文引用记录（本轮未找到）。

## ★ 完成了什么（状态 + 可复算读数）

本轮**读**到的（不是重跑得到的）：

- 目录实测：6 子目录 + 1 log，**59,115 文件 / 200.73 GB**；逐子目录见上表（字节数精确到 1 B）。
- `qwen4_35b_tensors_f32` 911 个 .npy（extension 统计：.npy=911）；`qwen4_int8_mmap` 1822 个 .npy（.q + .scale 成对）；`weight_manifest.json` 911 个 key。
- `activations_native_20261208`：54 个正式 prompt 目录（6 类各 9）；54 个 manifest.jsonl；prompt_000 的 manifest 764 行；`run_status.jsonl` 末条 `prompt_053_continuation_08`：returncode 0、tokens 162、elapsed_s 58.81、integrity.records 764、status `structurally_valid`、counter_resets 0、size_mismatches 0、spot_check of `result_output` 列 248,320 个 logits 全 finite。extension：.f32=41,256、.json=112、.log=111、.jsonl=55、.tail_only_asfound=1（残留，未读）。
- `old_activations_archive`：9 个 family、25 个 manifest.jsonl、14,791 个 .f32、5 个 .npz、3 个 .npy、1 个 .json；manifest 条数见「原理」第 4 点。
- `native_torch_20261208`：5 套快照，10 个 .pt（5 weights.pt + 5 life_state.pt）、2 个 .jsonl、2 个 .json；arm_s2e4_r8_good/bad 的 ret_ckpt 已读（2950.7 s / 2349.4 s）。
- `birth_backup_20261208`：7 文件 = 3 .py + 2 .npz + 2 .json（BIRTH.json 188 B、weight_manifest 91,844 B、writable_initial 66,183,301 B、writable_latest 85,003,524 B）。
- `native_life_feedback.log`：3 行反馈臂 `[feedback good]`/`[feedback bad]`/`[feedback none]` 的 ratio（原文例：`good ratio 我去商店:11.758, 我饿了:0.059, 天冷了:0.098 (1320.4s)`），末行 `DONE -> C:\权重研究\reverse_35b\native_life_smoke.json`。本轮未读该 json。
- 未做：未逐张量验证 911 个 .npy 的数值、未读 .pt/.npz 内容、未复跑任何生成、未逐条读 54 个 manifest。

## 到哪一步（事实层）

- 子目录 mtime：`activations_native_20261208` 2026-12-08 18:06、`old_activations_archive` 2026-12-08 20:25、`birth_backup_20261208` 2026-12-08 21:31、`native_life_feedback.log` 2026-12-08 21:33、`qwen4_int8_mmap` 2026-12-08 22:23、`qwen4_35b_tensors_f32` 2026-12-09 00:40、`native_torch_20261208` 2026-12-09 16:56（顶层 mtime，来自 `Get-ChildItem`）。
- C 侧相关文档口径：notebook 19040 记 f32 143 GB 移 D:\权重研究_dump\qwen4_35b_tensors_f32、C junction 回指（C free 179GB 当时）；19004 记 int8 完成；《49 号》记旧转储已移 D。`psi_compiler_real/qwen4_35b_tensors` junction target = `D:\权重研究_dump\qwen4_35b_tensors_f32`（本轮读到）。
- 磁盘余量（本轮 `Get-PSDrive`）：C 178.30 GB free、D 88.20 GB free —— **要重提取 133.72 GB 的 f32，D 目前剩余不够，需先腾空间**。
- 已拷入库：C 侧全部 5,874 个技术文本（78.66 MB）+ dump 的 11 个小文本（`code/proj-ext-weight-research/from_dump/`，路径按 dump 相对层级：`birth_backup_20261208/…`、`activations_native_20261208/…`、`native_torch_20261208/…`、`native_life_feedback.log`）；`_MANIFEST-sha256.tsv` 共 5,885 行，`salvaged_code` 列 148 个关键 + manifest。未拷任何大张量/激活/状态本体。

## 怎么重新做出来 / 怎么重新拿回来（SCHEMA §8.1「可还原」）

1. 先读 `proj-ext-weight-research` 卡的「怎么重新做出来」与 `code/proj-ext-weight-research/` 的文档脚本；从 `code/proj-ext-weight-research/from_dump/birth_backup_20261208/BIRTH.json` 与 `weight_manifest.json` 看快照约定。dump 自己无说明。
2. 要重建 `qwen4_35b_tensors_f32`：按上页 B 段（`python tools\psi_compiler_real.py real35b`）；核对 911 个 npy 与 `weight_manifest.json` 的 911 键和 shape/字节数。先腾出 133.72 GB。
3. 要重建 `activations_native_20261208`：按上页 D 段（`native_prompts_20261208.py` → `run_native_dump.py`，54 prompt×768 ctx）；核对 54 目录 × 764 条 + run_status 的 integrity。注意 `prompts_capture.json` 若在 dump 里可原样复用（已拷到 `from_dump/activations_native_20261208/prompts_capture.json`）。
4. 要重建 `old_activations_archive`：按 E 段改 `run_*_dump.py` 的输出目录（现指向不存在的 activations_rerun_20261210），补原 prompt；只能部分重做。
5. 重建 `native_torch_20261208` / `birth_backup_20261208`：按 F 段跑 `native_torch.py` / `native_life.py`；无种子/重放保证，**不要宣称它们可精确重建**。
6. `qwen4_int8_mmap`：需要先补 f32→int8 的量化口径（脚本未找到，D:\权重研究_dump\qwen4_int8 不存在），再跑 `int8_mmap_cache.py`；当前不能重建。

## 关键代码（自足性要求，SCHEMA §8）

读激活 manifest 的正确姿势（与 `tmp_psi/native_forward.py::get` 一致）：

```python
import json, numpy as np
from pathlib import Path
d = Path(r"D:\权重研究_dump\activations_native_20261208\prompt_001_dialogue_01")
rows = [json.loads(l) for l in (d / "manifest.jsonl").open(encoding="utf-8")]
r = next(x for x in rows if x["name"] == "hc_mixed-0")       # ne=[2048,T,1,1]
a = np.fromfile(d / r["file"], dtype=np.float32).reshape(tuple(reversed(r["ne"]))).squeeze()  # → [T,2048]
```

int8 mmap 的解码（`native_torch.py` 同式）：

```python
q = np.load(r"D:\权重研究_dump\qwen4_int8_mmap\blk_0_ffn_gate_exps_weight.q.npy", mmap_mode="r")   # int8
s = np.load(r"D:\权重研究_dump\qwen4_int8_mmap\blk_0_ffn_gate_exps_weight.scale.npy", mmap_mode="r") # f32
w = q.astype(np.float32) * s
```

`run_native_dump.py` 的核心（FILTERS 与参数来自脚本本身）：

```python
# EXE = C:\aimodels\llama.cpp\build\bin\Release\llama-eval-callback.exe
# MODEL = ...\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
cmd = [str(EXE), "-m", str(MODEL), "-p", prompt, "-ngl", "99",
       "-c", "768", "-b", "768", "-n", "0", "-t", "18"]
for name in FILTERS: cmd += ["--tensor-filter", name]
# env LLAMA_DUMP_DIR = D:\权重研究_dump\activations_native_20261208\prompt_NNN_<id>
```

`psi_compiler_real.py::real35b` 的要点（重提取 911 f32 的入口）：

```python
from gguf import GGUFReader
from gguf.quants import dequantize
r = GGUFReader(r"C:\aimodels\...\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
for t in r.tensors:
    fp = f"{wdir}/{t.name.replace('.', '_')}.npy"
    if os.path.exists(fp): continue
    w = dequantize(t.data, t.tensor_type).astype("float32")
    np.save(fp, w)
```

## 坑与教训

1. **没有 README，说明全在 C 侧**：dump 根唯一说明是 188 B 的 `BIRTH.json`。不读 `C:\权重研究\tmp_psi\run_native_dump.py` 等就会以为 `native_torch`/`birth_backup` 是「普通数据」，不知它们是训练/生命状态。
2. **manifest.ne 反了**：`ne=[2048,6,1,1]` → 实际数组 `[6,2048]`；必须 `reshape(reversed(ne))` 再 `.squeeze()`。用错可获得「范数近似正确但方向全错」的假读数（`WEIGHT_SOURCE.md` 记 GDN 曾因此 rel≈1.0：范数 107.901 vs 107.897，两个几乎一样）。
3. **int8 的源链断了**：`qwen4_int8_mmap` 的源 `D:\权重研究_dump\qwen4_int8` 已不存在；本轮没找到 f32→int8 的量化脚本。`int8_mmap_cache.py` 只是 npz→裸 npy 的缓存器，不足以从 f32 重建。**不要以为有 f32 就自动可重造 int8**。
4. **数字不一致要报**：notebook 说 int8+scale 29.3 GB，本轮实测 33.56 GB（36,034,129,856 B）；口径/时点未核，按实测。
5. **旧激活脚本的输出路径已过时**：`run_activation_dump.py` 等现在硬编码 `D:\权重研究_dump\activations_rerun_20261210\...`（目录不存在），原 `old_activations_archive` 的 prompt 全集也没全留；只能部分重做。不要按脚本直接重跑就以为会覆盖旧目录（不会，它写新目录）。
6. **`birth_backup/native_full.py` 不是当前 `tmp_psi/native_full.py`**：26,968 B / a574… vs 28,493 B / 1e55…；引用「引擎代」时要指定版本。
7. **`native_torch_20261208/latest/sleep_log.jsonl` 尾部含 NaN**（本轮读前 5 行中第 4/5 行：`d_new: NaN`、`d_old: null`、`pr_before: NaN`、`pr_after: NaN`，但 `gate: true`）——原因未查，记录在案，不要默默忽略。
8. **`activations_native_20261208` 有 1 个 `prompt_007_dialogue_07_interrupted_migration` 残留目录** 与 `.tail_only_asfound` 文件；统计「54 个 prompt 目录」时要排除残留（正式 54 个 = 6×9）。
9. **D 盘余量**：本轮 88.2 GB free，重提 133.72 GB f32 需要先腾空间；不要原地删 f32 后再发现放不下（应删前就确认来源与剩余空间）。
10. **大文件不能全读进内存**：Engram 表 41 GB fp16、f32 权重 133.72 GB 必须 mmap；notebook 记 Engram 整块 fp32 反量化 82 GB OOM，按行分块才成功（`psi_compiler_real.py` 的 chunk）。
11. **不要只看大小判断成功**：取向量/对拍前对齐 shape/转置；f32 与 int8 的反量化各自口径不可混（`native_torch` int8 模式与 f32 模式分别跑）。

## 待办 / 可清理项

- **2026-12-18 全量文本入库后**：C 侧 5,874 个技术文本（78.66 MB）已全部入库并 sha256 对账（`_MANIFEST-sha256.tsv` 5,885 行）；dump 的 11 个说明文本已入 `code/proj-ext-weight-research/from_dump/`。除这些文本外，200.73 GB 仍全是二进制原料；本卡 `deletion_readiness` 仍 **partial**（原因见 `what_would_be_lost` (1)(2)(3)：int8 源链断、旧激活 prompt 不全、训练/活体快照不可精确重放）。
- 整体 `deletion_readiness: partial`，**不建议整目录删**。若要分批处置（仅建议，本卡不执行）：
  1. **可先考虑删 `qwen4_35b_tensors_f32`（133.72 GB，最大头）**：有 911 个 manifest、GGUF 源 + `psi_compiler_real.py real35b` 可重提；代价 ≈ 133.72 GB 重新提取时间与磁盘。前提：先确认 `C:\aimodels\...\UD-IQ4_XS` 两 shard 与 `gpu_env` 仍在（本轮确认在）。删前注意 int8 无法从 f32 按库内脚本重造（C 段）——若还要 int8 就先别删。
  2. **可考虑删 `activations_native_20261208`（19.22 GB）**：54 条 prompt 有 `prompts_capture.json`（已入库副本）+ `run_native_dump.py` 可重跑（约小时级，需 llama-eval-callback + GGUF）；本轮未复跑。
  3. **保留 / 先别删**：`native_torch_20261208` 6.07 GB、`birth_backup_20261208` 0.14 GB（唯一训练/生命状态）、`qwen4_int8_mmap` 33.56 GB（源链已断）、`old_activations_archive` 8.01 GB（prompt 不全、只能部分重做）。
  4. 若要提升到 `ready`：补齐 int8 量化脚本（或说明阈值/scale 口径）、读完并入库 `old_activations_archive` 的 prompt 全表 / 快照的种子复现说明；或干脆把 `native_torch_20261208` 与 `birth_backup` 明确判「保留」并单列。
- 不要把这个 dump 当「知识」删了还指望 `proj-ext-weight-research` 能完整重做所有实验——过程记录与原料是两笔账。
