---
id: proj-ext-weight-research
title: "C:\\权重研究：Ψ-lang 权重逆向与 35B→life 编译（已停分支）"
type: project
status: archived
created: 2026-12-18
updated: 2026-12-18
summary: "已停研究分支（2026-12-04～12-11）：把 Qwen4-35B 权重当高维程序读，逆向 911 张量/40 层主干，提出 Ψ-lang 原语、组合代数与零训练电路；完整联合编译未闭合。全部技术文本 5,874 文件/78.66 MB 已入库；gpu_env 在用，19.8 GB 二进制 checkpoint/原料仍只在原处 ⇒ partial。"
tags: [权重研究, psi-lang, 权重编程, 逆向工程, qwen4, 35b, life, 模型压缩, 证据归档]
aliases: [Ψ-lang, 权重研究, 权重编程研究]
source_paths:
  - C:/权重研究
  - C:/权重研究/reverse_35b
  - C:/权重研究/transfer_35b_9b
  - C:/权重研究/mmproj_tensors
  - C:/权重研究/psi_compiler_real
  - C:/权重研究/tmp_psi
  - C:/权重研究/tools
  - C:/权重研究/gpu_env
  - C:/权重研究/evidence
  - C:/权重研究/_archive_20261210_c_tmp
  - C:/权重研究/psi_lang_principles.md
  - C:/权重研究/intelligence_mechanism_and_reproduction.md
  - C:/权重研究/INTELLIGENCE_SKELETON.md
  - C:/权重研究/general_language_weight_architecture.md
  - C:/权重研究/WEIGHT_SOURCE.md
  - C:/权重研究/35b_general_language_analysis.md
  - C:/权重研究/experiment_log.md
  - C:/权重研究/psi_lang_notebook.md
  - C:/权重研究/psi_lang_program_manifest.json
  - C:/权重研究/task_plan_20261207.md
confidence: medium
unread: false
extraction:
  read_level: partial
  files_read: 60
  notes: >-
    整读 8 篇顶层文档（intelligence_mechanism_and_reproduction、INTELLIGENCE_SKELETON、WEIGHT_SOURCE、35b_general_language_analysis、general_language_weight_architecture、psi_lang_principles、experiment_log、psi_lang_program_manifest）；psi_lang_notebook.md（2.26MB，19525 行）只读顶部现行索引、选段与标题，task_plan_20261207.md 只读标题；读 19 个 tools 脚本的头/full_parse/psi_compiler_real 主体、13 个 tmp_psi 关键脚本（生成/验证/引擎）与 11 个 dump 文件（BIRTH/weight_manifest/出生 script/manifest 样本/run_status 尾/sleep_log 尾等）、5 个证据 JSON。未读：notebook 全文、task_plan 正文、绝大多数证据 JSON（reverse_35b 204 个 JSON 只读 3 个）、transfer_35b_9b 与 tmp_psi 的 checkpoint 权重、mmproj 张量、gpu_env 环境本体、_archive_20261210_c_tmp 整目录。 2026-12-18 再补录：C:\权重研究 排除 gpu_env/.git 的 5,874 个 *.py/*.md/*.json/*.txt/*.ps1/*.jsonl（82,481,380 B / 78.66 MB）已全部逐字入库；全量 path/sha256 见 _MANIFEST-sha256.tsv（5,885 行）。
deletion_readiness: partial
what_would_be_lost: |-
  技术文本已全部入库（可还原）：C:\权重研究（排除 gpu_env\、.git\）的全部 *.py/*.md/*.json/*.txt/*.ps1/*.jsonl 共 5,874 文件 / 82,481,380 B（78.66 MB）已逐字复制到 code/proj-ext-weight-research/ 保持相对层级，逐文件 source_sha256 见 _MANIFEST-sha256.tsv（5,885 行，含 11 个 from_dump 文本）。方法、代码、文本读数不会因删原目录丢失。
  若现在删掉 C:\权重研究（实测 38,375 文件 / 24.71 GB），仍会失去/必须保留：
  (1) gpu_env/ 28,686 文件 / 1.47 GB（Python 3.10.11）——训练在用，保留不删，不是可弃缓存；
  (2) 19.80 GB 二进制产物（3,689 文件，不含 gpu_env/.git）：transfer_35b_9b 45 个非文本 11.35 GB（.pt 检查点 8.5 GB 级：life_gen_massive1024.pt 2.30 GB、life_d1536_coexist_native.pt 1.13 GB、d1536_real_geometry.pt 1.12 GB、life_d1536_induction_native.pt 0.74 GB、intelligence_skeleton.pt 550 MB 等；.npy 嵌入 emb_vl_5120.npy 3.11 GB 等）；tmp_psi 151 个 2.80 GB（verify_large_skeleton.pt 2.30 GB 等）；psi_compiler_real 352 个 2.22 GB（qwen3vl_mmproj_tensors，可由 extract_mmproj.py 从 D:\aimodels\Qwen3-VL-32B-mmproj\mmproj-Qwen3VL-32B-Instruct-F16.gguf 重提）；mmproj_tensors 334 个 1.66 GB（可由 D:\qwen4_35b_mmproj\mmproj-BF16.gguf 重提）；reverse_35b 2,476 个 1.63 GB（.f32 激活/.npy/.bin 等）；primitives_complete 2 个 0.08 GB 等。
  这些是权重/激活/检查点实物：生成脚本与文档已全在库，部分可按脚本从 35B 源权重重提取/重跑（psi_compiler_real.py real35b、extract_mmproj.py 等）；但训练/实验 checkpoint 的位级复现未验证，删后原样重跑不保证同值。
  (3) .git/ 126 文件 / 3.37 GB：只到 2026-12-05 的版本历史，删掉只是丢历史，不是知识缺口。
  注：2026-12-18 全量补录后，此前的「未入库 76 tools / 506 tmp_psi .py / 204 JSON 多数未入库」已不成立。
references:
  - "C:/aimodels/llama.cpp/src/models/qwen4exp.cpp（35B 计算图；WEIGHT_SOURCE.md 引用其 416-483、636-647、1078-1153、1155-1285、1287-1341 行号段）"
  - "C:/aimodels/llama.cpp/gguf-py（GGUFReader / gguf.quants.dequantize）"
  - "C:/aimodels/Qwen4-35B-A3B-GGUF/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf（20,516,282,464 B）与 -00002-of-00002.gguf（11,520,258,240 B）"
  - "D:/qwen4_35b_engram/per_layer_token_embd_fp16.npy（40,960,917,632 B，160003584×128 fp16）"
  - "D:/qwen4_35b_mmproj/mmproj-BF16.gguf（902,822,144 B；notebook 记从 hf-mirror 下载）"
  - "C:/aimodels/Qwen3.5-9B-tokenizer/tokenizer.json（native_life/native_torch 分词器）"
  - "C:/aimodels/Qwen2.5-0.5B-Instruct（tools/qwen_induction.py 真实归纳头探针的模型）"
  - "C:/权重研究/_archive_20261210_c_tmp/qwen4/Weight-Space-Programming-main/README.md（外部复现 repo；引 https://rikiyat.github.io/blog/weight-space-programming/ 与 https://github.com/RikiyaT/lm_understand-logs）"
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
relations:
  - type: led_to
    target: proj-ext-weight-research-dump
    evidence: "dump 的 f32 张量由 C:/权重研究/tools/psi_compiler_real.py 的 real35b 分支逐张量反量化写出（脚本 L127-153），psi_lang_notebook.md 19038-19040 记 f32 移至 D:/权重研究_dump/qwen4_35b_tensors_f32 并让 C:/权重研究/psi_compiler_real/qwen4_35b_tensors junction 回指；tmp_psi/native_*.py 直接读写该 dump。"
  - type: led_to
    target: know-ext-psi-lang-composition-algebra
    evidence: "该知识卡从本项目的 psi_lang_principles.md §一–六 与 general_language_weight_architecture.md §组合代数 抽取；原文全部经 salvaged_code 入库。"
  - type: led_to
    target: ach-ext-psi-lang-zero-training-circuits
    evidence: "该成果卡的可复算读数来自本项目的 tools/psi_compiler.py、fourier_program_demo.py、intelligence_skeleton.py 与 evidence/psi_compiler/result.json、evidence/psi_ceiling/result.json、reverse_35b/intelligence_skeleton_full.json。"
---

# 权重研究（C:\权重研究）—— Ψ-lang 权重编程与 35B 逆向

> **2026-12-18 全量文本补录**：`C:\权重研究`（排除 `gpu_env\`、`.git\`）的全部 `*.py/*.md/*.json/*.txt/*.ps1/*.jsonl` 共 **5,874 文件 / 82,481,380 B（78.66 MB）** 已逐字复制到 `code/proj-ext-weight-research/` 保持相对层级；加 11 个 `from_dump/` 文本，`_MANIFEST-sha256.tsv` 现 **5,885 行**（path/source_path/source_sha256/bytes/copied_at，逐文件源哈希复算一致）。本卡 `salvaged_code` 列 **148 个关键 + manifest 自身**；**全量清单见 `code/proj-ext-weight-research/_MANIFEST-sha256.tsv`**。唯一枚举缺口：`_archive_20261210_c_tmp\gates-tmp\` 被 ACL 拒绝（Access denied），未计入 5,874、未复制、内容未知。

## 是什么

`C:\权重研究` 是 2026-12-04～2026-12-11 的 **Ψ-lang 权重研究分支**主目录，已停（`git log -1` 停在 2026-12-05 `1f349227…`，之后的记录在文件 mtime 与 notebook 中）。目标：把模型权重当**高维代码**来读——理解 35B 的权重原语 → 用 Ψ-lang 写等价或更优权重 → 尝试把手写电路与 35B 的能力编译进自研 life 模型。它研究的不是模型架构（层数/头数），也不是 forward 代码架构，而是**权重编码了什么函数、原语怎么组合成能力**（`psi_lang_principles.md` §一、§四；`general_language_weight_architecture.md` 开头）。

核心公理：**权重 = 函数 = 程序；能力 = 原语函数的复合**（`psi_lang_principles.md` §一、§三）。

**状态一句话**：2026-12-06 的源码纠错**撤回了**此前「完整能力已复刻、机制全证、剩工程放大」一类说法；截至归档，**完整的 35B→life 联合编译没有闭合**（`psi_lang_principles.md` §十：「当前尚未构造出闭合的 Φ 与可执行 θ」）。

### 目录实测（2026-12-18，PowerShell 递归统计，表内 MB/GB 为二进制单位）

| 路径 | 文件数 | 体量 | 内容 |
|---|---:|---:|---|
| `transfer_35b_9b/` | 48 | 11.35 GB | 迁移/编译 checkpoint 与嵌入：`life_d1536_coexist_native.pt`、`life_gen_massive1024.pt`、`intelligence_skeleton.pt`、`emb_vl_5120.npy` 等 |
| `.git/` | 126 | 3.37 GB | git 历史 |
| `tmp_psi/` | 725 | 2.81 GB | 引擎脚本 + 大 checkpoint（`verify_large_skeleton.pt` 2.30 GB）+ 中间数据 |
| `psi_compiler_real/` | 352 | 2.22 GB | 编译产物/视觉张量 + junction `qwen4_35b_tensors → D:\权重研究_dump\qwen4_35b_tensors_f32` |
| `mmproj_tensors/` | 334 | 1.66 GB | 视觉编码器 334 张量（Qwen3VL mmproj） |
| `reverse_35b/` | 2,723 | 1.64 GB | 逆向证据 JSON（204）+ 23 个 .py + 大 trace |
| `gpu_env/` | 28,686 | 1.47 GB | Python 3.10.11 venv，**训练在用，保留不删** |
| `_archive_20261210_c_tmp/` | 5,213 | 81.03 MB | 归档（含 178 py、1191 json、1738 md，含外部 repo 存档） |
| `primitives_complete/` | 3 | 80.00 MB | 手写原语权重 `psi_compiled_weights.npz` 等 |
| `halluc_watch/`、`universal_vocab/`（未随本仓发布）、`wordseg/` | 4 / 3 / 1 | 12.71 / 12.25 / 1.17 MB | 其它探针；前两者为原料/日志，留在私有库 |
| `psi_lang_notebook.md` | 1 | 2.16 MiB (2,263,216 B) | 总笔记本（19,525 行，正文有重复） |
| `tools/` | 92（91 .py） | 0.40 MB | 全部实验脚本 |
| **全树合计** | **38,375** | **24.71 GB** | 实测，不含 junction 目标 |

另有一批 1 KB–66 KB 的顶层文档与几十个单文件子目录（`causal/`、`context_fix/`、`hallucination/` …，多数只有一个 JSON）；逐目录明细见测量日志与各卡正文。`psi_compiler_real/qwen4_35b_tensors` 是 junction，指向 `D:\权重研究_dump\qwen4_35b_tensors_f32`；`C:\权重研究` 只统计了链接本身，没有重复计 133.72 GB。

### 主要文档与它们的关系

- `intelligence_mechanism_and_reproduction.md` —— 2026-12-07 汇总的「整套机制与复现路径」，五面中最全的入口。
- `psi_lang_principles.md` —— Ψ-lang 原理（§一–九）+ **§十 2026-12-06 之后的真实缺口**（必读；旧 d512 等只算历史构造）。
- `WEIGHT_SOURCE.md` —— 35B 的 **911/911 张量原文归位**，逐原语函数/权重/怎么写/出处，另有 25 条前向对账表。
- `35b_general_language_analysis.md` —— 35B 架构与通用语言七层映射（2026-12-06 核对版）。
- `general_language_weight_architecture.md` —— 权重架构（能力=原语组合）视角。
- `INTELLIGENCE_SKELETON.md` —— 手写「智能骨架」的 17/17 + 30/30×6 读数与三条设计原则。
- `task_plan_20261207.md` —— 66 KB 的「内容与用法联合编译」条件与执行计划（本轮只读标题）。
- `experiment_log.md` —— 2026-12-04～12-05 的实验表（很多行含 `(parse err)`，只作索引）。
- `psi_lang_notebook.md` —— 2.26 MB 总笔记本。**顶部现行索引自述**：正文曾重复 8 份＋嵌套尾部增量，全文 19,525 行、唯一内容约 4,507 行；大量 12-05/12-06 里程碑已被后续撤回，**不能按日期新就当有效**。本轮只读了顶部索引、标题与选段。

## ★ 原理（它为什么这么做 / 机制是什么）

### 1. Ψ-lang：原语 + 组合代数

`psi_lang_principles.md` §一–§三：把每个权重张量视为一个函数，模型是函数的复合。原语表（同文件 §二）：

| 原语 | 函数语义 | 权重形式 | 35B 实例 |
|---|---|---|---|
| Linear | `y=Wx` | 矩阵 | 所有投影 |
| GDN_Delta | `S=S·decay+β(v−Sk)kᵀ` | 状态矩阵+decay | 30 层 |
| AttnHead | `softmax(QKᵀ)V` | Q/K/V/O | 16 q 头 / GQA8 / 2 kv 头；主干 10 层 |
| MoE_Expert | SwiGLU(x) | w1/w2/w3 | 每层 256 选 8 + 共享专家 |
| MoE_Router | topk(Wx) | gate | 选 8 |
| Engram | `table[hash(ngram)]` | 嵌入表 | 160,003,584×128（16×10M） |
| HyperConnect | 多分支门控混合 | up/down/norm | 4 条 2048 维残差流 |
| TrigProduct | 角加法 cos(a+b) | 双线性 | 傅里叶电路 |
| FourierReadout | 频率→类别投影 | 傅里叶基 | mod-add |

组合代数（§三）：**串联** `f>>g`、**并联** `f|g`、**路由** `route(f,[g1..gn])`、**递归** `recur(f,state)`、**检索** `lookup(table,key)`。文档记载的已证组合：`FourierEmbed(a) ⊗ TrigProduct ⊗ FourierReadout` = mod-add（100%，1012 权重）；`PrevTokenHead >> InductionHead` = 上下文模式补全（100%）；`add1 >> add2 + 验证链` = CoT（100%）。适用边界：这些是**指定电路/有限输入**的构造，不等于完整通用能力（`psi_lang_principles.md` §八–十；`general_language_weight_architecture.md`「联合编译的验收范围」）。

### 2. 35B 的前向结构（读 `qwen4exp.cpp` 与权重）

`WEIGHT_SOURCE.md`「一个 token 的完整旅程」与 `35b_general_language_analysis.md`「逐组件机制」给出：

```
token → token_embd(248320×2048) → 4 份相同嵌入（4 条残差流 R[4,2048]）
 40 层主干，每层：
  1) PLE/Engram 在指定层注入：n-gram 哈希查 160M 表得 128 维 → key/query 门控 → 卷积 → 写回
  2) hc_mix(attn)：四流各自 RMSNorm → 内容门控 → 混成单流
  3) GDN（30 层）或全注意力（层 3,7,11,…,39 共 10 层）
  4) hc_combine(attn)：R += 2·sigmoid(inject)·block_out
  5) hc_mix(ffn) → MoE：router 256 选 8 + 共享专家
  6) hc_combine(ffn) → 写回四流
 → 末端：分流 RMS → 门控 → 四流均值 → unembed(output.weight) → logits
```

- **GDN（30 层）**：线性 RNN，delta 规则更新状态 `S`（32 v 头 / 16 k 头，head_dim 128，conv 核 4）。`WEIGHT_SOURCE.md` 写出的函数：`S ← S·exp(g) + k⊗β(v−Sᵀk); out = Sᵀq/√128; final=RMSNorm(out)·γ·sigmoid(z); y=ssm_out@final`。
- **全注意力（10 层）**：GQA 16 q 头 / 2 kv 头；**答案来自前缀 K/V，不是当拍残差**；partial RoPE：非旋转维保内容匹配，旋转维给位置偏置（`WEIGHT_SOURCE.md`「Attn」）。
- **MoE**：`scores = W_r x; top8 of 256; weights=softmax(top8); y=down@(SiLU(gate@x)*(up@x))`；每输入只 firing ~100–200 通道，单输入低秩，静态截断会丢切换（0.694）（`WEIGHT_SOURCE.md`「MoE_Expert」）。
- **超连接**：`xn=RMSNorm(R_c)·γ; lo=SiLU(down@xn/4); gate=up@lo; mixed=mean_c(xn·sigmoid(gate))`；写回 `R' = R + 2·sigmoid(inject)·block_out`（实测 2σ 均值 0.024，块贡献仅 2.4%）（`WEIGHT_SOURCE.md`「HC_Mix」「HC_Combine」）。
- **Engram/PLE**：n-gram 哈希查 160M×128 表 → key/value → `gate=sigmoid(sign(s)√|s|)` → 卷积注入；短事实查询时门近全关（0.00–0.11），与 MoE 事实知识互补（`WEIGHT_SOURCE.md`「Engram_PLE」；`35b_general_language_analysis.md`）。
- **结构**：`blk.40` 是 MTP（额外预测下下个 token），不算主干；Indexer top_k=2048 的现有探针长度 487<2048，选择策略**未验**（`WEIGHT_SOURCE.md`「还没读透的」）。

### 3. 动态组合三规律（`intelligence_mechanism_and_reproduction.md` §二）

1. **动态路由**：每层对 256 专家打分选 8，取决于当前残差流状态，不是固定接线（例：L39 对「北京」选 `[244,235,148,222,141,17,229,98]`；转储路由集合 352/352 一致）。
2. **枢纽复用**：同一专家跨层被反复选（128 格式 6 层、176 5 层、235 国家 4 层、222 功能词 4 层）。注意 notebook `2026-12-06 枢纽复用澄清`：这是**选择频率**，不是权重共享。
3. **逐层结晶**：「北京」的答案排名 L0 138,000 → L31 1,365 → L33 39 → L35 16 → 最终 1。`reasoning_answer_emergence.json` 里算术题 17+28 首次 top1 在 **L33**、9+8 在 **L32**、逻辑猫题在 **L39**、首都题在 **L32**（本轮读 JSON 核实）。推论「幻觉=末层没结晶」是文档中的假设表述，不是已证定理。

### 4. 手写归纳头的原理（`INTELLIGENCE_SKELETON.md`；`tools/psi_induction.py` 头注释）

核心 = 复制上下文里见过的模式：Layer0 前词头写 prev-token 缓冲 B，下一层用当前词 A 匹配缓冲里上一次出现的同一个词，attend 过去并把后词写进 O 区。35B 的实测归纳头最强是 **L9 H13**（score 0.520，16.8× 基线），其次 L11 H12（10.5×）、L11 H10（9.9×）、L16 H2（7.9×），损毁归纳头掉 6 分（`intelligence_mechanism_and_reproduction.md` §4.1）。

## ★ 怎么实现（方法、命令、参数、阈值）

### 1. 从 GGUF 提取 35B 张量

`tools/psi_compiler_real.py`（`real35b` 分支，L127–153 起）：`GGUFReader(shard1)` 逐张量 `dequantize(t.data, t.tensor_type).astype("float32")` → `np.save(wdir/{t.name 点换下划线}.npy)`；已有文件存在则 `continue`（断点续传）。输出目录 `C:\权重研究\psi_compiler_real\qwen4_35b_tensors`（现为 junction → D dump 的 f32）。**911/911 张量**落盘 125 GiB 级。shard2 的 `per_layer_token_embd`（160,003,584×128，IQ4_NL）整块反量化会 OOM，按行分块写到 `D:\qwen4_35b_engram\per_layer_token_embd_fp16.npy`（40,960,917,632 B）；本轮核对该文件存在。`mmproj` 由 `tmp_psi/extract_mmproj.py` 从 `D:\qwen4_35b_mmproj\mmproj-BF16.gguf` 提取 334 张量（notebook `35B ViT视觉编码器提取+解析`；本轮只读脚本头部）。

### 2. 通用写律（用于“写权重”）

- 单条：`W+ = W + (v − W·k) ⊗ k / (k·k)`，使 `W+·k = v`。
- 多条联合：`W = V·K⁺`（`K⁺` 伪逆；顺序秩一有干涉，联合最优）。
- 容量规律：事实 ≲ 维度，超容量靠稀疏路由（MoE）。

证据：`tools/psi_universal_write_law.py`（真实 35B 的 FFN down、注意力 wo 等多处验写后误差 <1e-3）、`psi_lang_program.py` 的 `write_assoc/write_assoc_multi`；`psi_lang_principles.md` §八补。

### 3. 手写 Fourier mod-add 电路（零训练，100%）

`tools/fourier_program_demo.py` / `psi_compiler.py`（`FourierEmbed`、`TrigProduct`、`FourierReadout`、`ModAddCircuit`）：

```
emb[a] = [cos(2πka/p), sin(2πka/p)]_{k=1..K}
cos(k(a+b)) = cos(ka)cos(kb) − sin(ka)sin(kb)
sin(k(a+b)) = sin(ka)cos(kb) + cos(ka)sin(kb)
logits[c] = Σ_k cos(k(a+b−c))  →  argmax_c = (a+b) mod p
```

结果（`evidence/psi_compiler/result.json`，本轮读原文件）：`ModAdd(p=23,K=11)` acc=1.0, params=1012；`(p=17,K=8)` 1.0/544；`(p=13,K=6)` 1.0/312；`(p=7,K=3)` 1.0/84。`evidence/psi_ceiling/result.json`：clean 1012 权重 acc 1.0，对照 trained 52608 权重 acc 0.687（52× 省 + 更强）。

### 4. 智能骨架（`tools/intelligence_skeleton.py`，读全文头注释 + `INTELLIGENCE_SKELETON.md`）

用法：

```python
import sys; sys.path.insert(0, r"C:\权重研究\tools")
from intelligence_skeleton import Skeleton

sk = Skeleton()                  # 归纳 + 多步推理
sk.install_knowledge(pairs)      # 再装知识（PKM，K 区）
sk.read_O(ids); sk.read_K(ids)   # 读归纳/推理输出 / 知识
gen, ids = sk.chain(words, steps)
sk.save(path)
```

d=512 分区：`A[0:128]` 当前词（查询身份）、`B[128:256]` prev-token 缓冲、`O[256:384]` 归纳/推理输出、`K[384:512]` 知识（PKM 值投影）。三条设计原则都是「根治」：

1. **分区不竞争**：答案写独立 O 区，读出只读 O；查询词在 A 区不与答案幅度争胜。知识写 K 区，并设 `n1[K]=0` 使归纳头看不见知识区。
2. **近因数学确定**：`score(d)−score(d+1)=Σ_i a_i²·2sin((2d+1)θ_i/2)sin(θ_i/2)`；每项非负 ⟺ `θ_i < π/(2d+1)`；取 `d_max=30` ⇒ `θ < π/61` ⇒ `i ≥ 83`。把 A7 的 wq/wk 里 i<83 的旋转对置零，近的位置**数学上必胜**（`rope_cut: 83` 在 `reverse_35b/intelligence_skeleton_full.json` 核实）。
3. **写读错开**（状态类）：GDN delta 律当拍写当拍读会自喂答案；用 conv 逐通道 tap 让 q/k 读前一拍、v 读当前拍。实测空状态输出范数 0.0、经历后 cos 0.835、同输入两状态输出 cos 0.0（`INTELLIGENCE_SKELETON.md` 第 3 条；`tmp_psi/intelligence_state_law.py`，本轮未读该脚本）。

实测（`reverse_35b/intelligence_skeleton_full.json` 本轮读）：knowledge_K 17/17；induction_O 30/30；transitive_1..5 各 30/30。`intelligence_skeleton_regression.json`：induction_copy 30/30、transitive_1..5step 各 30/30。边界：词表 bpe_32k 单 token 概念、知识仅 17 对、未接自由生成/指代律/多模态；全部零训练手写权重（`INTELLIGENCE_SKELETON.md`「边界」）。

### 5. Ψ-lang 编译器（`tools/psi_lang_compiler.py`）

- `canonicalize_swiglu(gate, up, down)`：二进制尺度规范化（up 行除 s、down 列乘 s，gate 不动，**完整专家函数不变**，路由/HC 接口无需改；GPU 小批误差 0）。
- `compile_expert_channel_tiles`：SwiGLU 非线性通道边界切 64 通道一块，成对保留 gate/up 读行，把下游 `output_read` 并进 down 发射权重，各块求和恒等于完整专家输出再投影（40 层 352 位点 GPU 对拍 rel L2 中位 6.9e-7）。
- `compile_hc_control_modes`（四流 → 均值+三差分坐标）、`compile_pkm_hc_scatter`、`compile_pkm_hc_read`、`compile_expert_input_basis` 等：`psi_lang_principles.md` §十 与 notebook `2026-12-06 四流联合改写与读出` 有公式。**这些构造的验证仍从源转储取数，未构成可自行接力的完整 life 权重**（§十）。

### 6. 编译进 life 的原生链与训练

`tmp_psi/` 内（本轮读头注释与关键段）：

- `native_forward.py`：原生 GDN 层实现 + 对拍（32 v 头/16 k 头，`h%16`；conv 核 4；`S←S·exp(g)+k⊗β(v−Sᵀk)`；q/k 逐头 L2 归一、`q*=1/√128`；RMSNorm+sigmoid(z)·ssm_out）。
- `native_compile.py`：d2048×40 层×源词表 编译骨架：逐层写律/逆拟合（`wb·x=logit(β)`、`wa·x+dt=softplus⁻¹(g/(−e^{A_log}))`、`fit_linear(X,Y)=V·K⁺`）。emb 直拷、output 直拷（**不 tied**）。
- `native_full.py`：整链原生 numpy 前向（`USE_Q8=0, FAST=1`，f32 自洽）；`native_torch.py`：torch 可微整链 × life 学习循环，51 个可写张量（最后 4 层 + output HC）86.3M 参数 f32=0.32 GiB，AdamW×2=0.64 GiB；冻结专家 int8 mmap；`native_life.py`：连续生命循环运行时（快照只两份：`writable_initial.npz` / `writable_latest.npz`；`--stage smoke|feedback|all`）；`resident_engine.py`：整步驻留 GPU（notebook 19065：逐 token 163 ms vs CPU 7.6 s = 46×，对拍 8.25e-7，28 测过——未复核）。
- 硬编码路径：`C:\权重研究\tmp_psi`、`C:\权重研究\psi_compiler_real\qwen4_35b_tensors`、`D:\权重研究_dump\...`、`D:\研究\life`、`C:\aimodels\...`。跨机迁移必须先改这些路径。

### 7. 判据口径

- 源转储是 IQ4_XS 量化，**量化地板**约 1–2%（rel L2）⇒ 层对拍判据 `rel < 0.02`；`WEIGHT_SOURCE.md` 的 25/25 全通过（Attn 10 层、GDN 5 层、HC_Mix 5 层、MoE_Expert 5 层，rel 0.0036–0.0200）。
- 路由集合一致 352/352（`35b_general_language_analysis.md` 覆盖范围表）。
- **坑**：dump manifest 的 `ne` 是反的；`np.fromfile(...).reshape(tuple(reversed(r["ne"]))).squeeze()` 才对。GDN 曾因张量取向错 rel≈1.0（`WEIGHT_SOURCE.md`「全部通过」）。
- 本轮没有复跑任何脚本，以下复现步骤的读数均来自文档与原 JSON，不是本卡的实测。

## ★ 参考了什么（对应 frontmatter 的 references）

- **计算图**：本地 llama.cpp 的 `C:/aimodels/llama.cpp/src/models/qwen4exp.cpp`；`WEIGHT_SOURCE.md` 每个原语都标了它的行号段（416–483、636–647、1078–1153、1155–1285、1287–1341 等）。
- **GGUF 读取**：`C:/aimodels/llama.cpp/gguf-py`（`GGUFReader`、`gguf.quants.dequantize`）。
- **上游模型**：`C:/aimodels/Qwen4-35B-A3B-GGUF/UD-IQ4_XS/…gguf`（UD-IQ4_XS，两 shard，合计 32.04 GB）；`D:/qwen4_35b_engram/per_layer_token_embd_fp16.npy`（Engram 表，41 GB）；`D:/qwen4_35b_mmproj/mmproj-BF16.gguf`（视觉编码器，902.8 MB，notebook 记 hf-mirror 下载）；`C:/aimodels/Qwen3.5-9B-tokenizer/tokenizer.json`、`C:/aimodels/Qwen2.5-0.5B-Instruct`（真实归纳头探针）。
- **外部复现 repo（存档）**：`C:/权重研究/_archive_20261210_c_tmp/qwen4/Weight-Space-Programming-main/README.md` 引用博客 `https://rikiyat.github.io/blog/weight-space-programming/` 与日志仓库 `https://github.com/RikiyaT/lm_understand-logs`；本项目把该 repo 归档在 `_archive_20261210_c_tmp`（本轮未深读）。
- **自引**：`psi_lang_principles.md`、`intelligence_mechanism_and_reproduction.md`、`WEIGHT_SOURCE.md` 等 10 篇顶层文档全部已入库 `code/proj-ext-weight-research/`。
- **未记录**：没有查到正式论文引用记录；不补造。

## ★ 完成了什么（状态 + 可复算读数）

已落地且本轮核过原文件的读数：

| 成果 | 读数 | 证据（库内副本） |
|---|---|---|
| 35B 权重原文归位 | 911/911 张量；40 层；10240 路由专家 | `WEIGHT_SOURCE.md` 开头、`35b_general_language_analysis.md` §解析覆盖范围 |
| 主干四类原语对拍 | 25/25 通过，rel 0.0036–0.0200 | `WEIGHT_SOURCE.md`「对账」表 |
| Fourier mod-add | p=23 K=11：acc 1.0 / **1012** 参数（p=17/13/7 也 1.0） | `code/proj-ext-weight-research/evidence/psi_compiler/result.json` |
| clean vs trained | 1012 权重 100% vs 52608 权重 68.7% | `code/proj-ext-weight-research/evidence/psi_ceiling/result.json` |
| 智能骨架（单前向多能力） | 知识 17/17；归纳 30/30；1–5 步传递各 30/30 | `code/proj-ext-weight-research/reverse_35b/intelligence_skeleton_full.json` |
| 推理答案逐层涌现 | 17+28→L33 首次 top1；9+8→L32；逻辑猫题→L39；首都题→L32 | `code/proj-ext-weight-research/reverse_35b/evidence_repair_20261206/reasoning_answer_emergence.json` |
| 两跳跨域知识组合 | 65/65=100%（文档汇总，本轮未读原始 JSON） | `intelligence_mechanism_and_reproduction.md` §4.2、§五 |
| CoT 骨架 | 100% 可手写（`psi_cot`） | 同上 §4.2 |
| 知识写入 PKM 取回 | 92.6%（8192 条真实关联） | 同上 §五 |
| GDN 程序律转移 held-out | 0.934 | 同上 §五 |

- 2026-12-08 之后主线转入 **native 编译/torch 训练/连续生命循环**：notebook 顶部的「现行结论索引」记「47号原生编译（d2048×40层×源词表）held-out top1 0.5039 / 生成 10/10 通顺」；顶部又引 49 号整理（`D:/研究/49-项目整理-否定链与现行结论-v0.1.md`，**不在本目录，未读**）。
- **最后一条（2026-12-11，notebook 末行）**：60 号活着验收——「经历改变后果过；持续变强未兑现=三条件 simultaneous 不满足非机制否定」。
- 文档自列的**四个硬缺口**（`intelligence_mechanism_and_reproduction.md` §六，2026-12-07 口径）：①知识规模（10240 专家、32,212,254,720 个路由专家系数 vs PKM 已证 8192 条/92.6%）；②动态施加选中专家的函数（PKM 仿射砖搬矩阵超预算 88–289 倍，此路关闭）；③全状态对应 Φ 闭合；④偏好提取。更晚的 `psi_lang_principles.md` §十（2026-12-06 之后追加）已把这些列为未解决并撤回旧「已完整复刻」结论。
- 没做什么/没证什么：未构造闭合的 Φ 与可执行 θ；未交付可装载的完整 life 权重；多模态真实编码器行为、长上下文 Indexer 策略、MTP 未验；没有正式论文；本轮未复跑任何生成脚本。

## 到哪一步（事实层）

- 2026-12-04 起；最后修改文件 mtime 2026-12-11；`.git` HEAD `1f349227b5b706c09c4671bd97e7280f8f4354a8`（2026-12-05 05:09:42 +0800，`Enram/PLE完整计算机制：…`）；之后不在 git。
- 主笔记本 19,525 行 / 2,263,216 B，top 索引自述「正文曾重复 8 份＋嵌套尾部增量，唯一内容 4,507 行」，并声明 `D:/研究/49-…` 为现行整理入口（未见）。
- 目录总量见上表；`gpu_env` 28,686 文件 1.47 GB，Python 3.10.11（`home = C:\Users\<user>\AppData\Local\Programs\Python\Python310`，`include-system-site-packages = false`）——**训练在用，保留不删**。
- 已入库（2026-12-18 全量文本）：C 侧 5,874 个技术文本（82,481,380 B / 78.66 MB）按相对层级逐字复制到 `code/proj-ext-weight-research/`；另 11 个 from_dump 文本；共 5,885 条（path/source_path/source_sha256/bytes/copied_at）在 `_MANIFEST-sha256.tsv`。`salvaged_code` 列 148 个关键 + manifest 自身；**全量清单见 `code/proj-ext-weight-research/_MANIFEST-sha256.tsv`**。

## 怎么重新做出来 / 怎么重新拿回来（SCHEMA §8.1「可还原」）

> 前置事实：本机原路径都还在，本轮逐条 `Test-Path` 确认：`C:\aimodels\...\UD-IQ4_XS` 两个 GGUF、`C:\aimodels\llama.cpp\gguf-py`、`C:\aimodels\llama.cpp\src\models\qwen4exp.cpp`、`llama-eval-callback.exe`、`D:\qwen4_35b_engram\per_layer_token_embd_fp16.npy`、`D:\qwen4_35b_mmproj\mmproj-BF16.gguf`、`C:\aimodels\Qwen3.5-9B-tokenizer\tokenizer.json`、`C:\aimodels\Qwen2.5-0.5B-Instruct`、`D:\研究\life`、`C:\权重研究\gpu_env\Scripts\python.exe`。

1. **读（1–2 小时，先读这 5 份）**：`intelligence_mechanism_and_reproduction.md` 全文 → `psi_lang_principles.md`（§一–六 + **§十**）→ `WEIGHT_SOURCE.md` → `35b_general_language_analysis.md` → `INTELLIGENCE_SKELETON.md`。之后才看 `task_plan_20261207.md` §9–10 与 `psi_lang_notebook.md` 顶部「现行结论索引」。notebook 里 12-05/12-06 的旧「里程碑」多已撤回，引用前先找后面的「源码纠错/更正/撤回」。
2. **权重原料**（不重做：D 盘 dump 仍在；若 dump 也没了才需重做）：见 `proj-ext-weight-research-dump` 的 `reproduce`。
   - f32 重提取：`& C:\权重研究\gpu_env\Scripts\python.exe C:\权重研究\tools\psi_compiler_real.py real35b`（cwd 任意；脚本硬编码 OUT）。输出应 911 个 `.npy`；用 `D:\权重研究_dump\birth_backup_20261208\weight_manifest.json`（911 键）核对逐个 shape；`token_embd_weight.npy` 应为 2,034,237,568 B、`output_weight.npy` 同大小。
   - Engram：同一 `real35b` 分支从 shard2 逐行反量化写 fp16 到 `D:\qwen4_35b_engram\per_layer_token_embd_fp16.npy`（40,960,917,632 B，160003584×128）。整块 fp32 会 OOM（82 GB），必须按行分块。
   - mmproj：`C:\权重研究\gpu_env\Scripts\python.exe C:\权重研究\tmp_psi\extract_mmproj.py`（读 `D:\qwen4_35b_mmproj\mmproj-BF16.gguf` → 334 张量）。本轮未复跑。
3. **最小可验证电路**：`C:\权重研究\gpu_env\Scripts\python.exe C:\权重研究\tools\psi_compiler.py`（寄存器里 `FourierEmbed/TrigProduct/FourierReadout/ModAddCircuit` → `evidence/psi_compiler/result.json`，判据 p=23,K=11 acc=1.0, params=1012）；`fourier_program_demo.py`、`psi_compiler.py`、`psi_ceiling.py` 同类。
4. **智能骨架**：在 `C:\权重研究\tools` 里 `from intelligence_skeleton import Skeleton`；按 `INTELLIGENCE_SKELETON.md` 用法建实例 → `install_knowledge(pairs)` → `read_O/read_K/chain` → `save`。期望 `reverse_35b/intelligence_skeleton_full.json` 的 17/17、30/30×6。**现成 `transfer_35b_9b/intelligence_skeleton.pt`（550 MB）在库里没有**，要重建需有 `pairs` 与 `emb` 原料（本轮未追 pairs 源；这是不判 `ready` 的原因之一）。
5. **验证 35B 原语**：读 `tmp_psi/verify_gdn.py`、`verify_attn.py`、`verify_hc.py`、`verify_hc_ffn.py`、`verify_ple_combine.py`、`verify_engram.py` 的 `main`，它们按 manifest 的 reversed(ne) 读 dump 的 `hc_mixed-*`/`l_last-*` 等，与按权重重算的结果对 rel，判据 ≤0.02。`tmp_psi/mech_weight_forward.py` 是更全的 0 步前向验证。
6. **原生编译/life**（只读过脚本头，未复跑）：按顺序跑 `BIRTH` 侧的 `native_compile.py` → `native_forward.py` → `native_full.py` → `native_torch.py --stage gate` → `--stage feedback/retention` → `native_life.py --stage smoke|feedback|all`；需要原绝对路径、`D:\研究\life` 与 dump；结果回执应在 `C:\权重研究\reverse_35b\`（如 `native_behavior_verify.json`、`native_torch_feedback.json`、`native_life_smoke.json`）。本轮未读/未验这些回执。
7. **判据与边界**：`WEIGHT_SOURCE.md` 的 25/25 对拍表（rel<0.05 判定通过，实际 0.0036–0.0200）；路由 top8 与转储 352/352 一致；`INTELLIGENCE_SKELETON.md` 的 17/17、30/30×6。**不要**把某一局部电路的 100% 说成完整通用能力——`psi_lang_principles.md` §十明确撤回过这种写法。

## 关键代码（自足性要求，SCHEMA §8）

### 写律（内联自 `tools/psi_lang_program.py`；与 `psi_universal_write_law.py`、`psi_lang_principles.md` §八补一致）

```python
import numpy as np

def write_assoc(Wmat, k, v):
    """单条：W@k = v"""
    return Wmat + np.outer(v - Wmat @ k, k) / (k @ k)

def write_assoc_multi(K, V):
    """多条联合：W = V·K⁺，最优叠加"""
    return V.T @ np.linalg.pinv(K.T)
```

### 35B 关键前向（读 `WEIGHT_SOURCE.md` 原语清单；原始行号见该文件）

```
GDN:  g = ssm_a * softplus(wa@x + dt); beta = sigmoid(wb@x)
      q,k = L2norm(...); q *= 1/sqrt(128); S ← S*exp(g) + k⊗(beta*(v − Sᵀk))
      out = Sᵀq; final = RMSNorm(out,γ)*sigmoid(z); y = final @ ssm_out.T
Attn: q,g = wq@cur（交错）; q = RMSNorm(q)*γq; IMRoPE 前64维(base 1e7)
      a = softmax(q kᵀ / sqrt(256)); out = wo@(a·v) * sigmoid(g)
MoE:  scores = W_r @ x; top8 of 256; weights = softmax(top8)
      y = down @ (SiLU(gate@x) * (up@x))
HC:   mixed = mean_c(RMSNorm(R_c)·γ_c ⊙ sigmoid(gate_c)); R' = R + 2*sigmoid(inject)*block_out
```

### mod-add 的 Fourier 构造（内联自 `tools/fourier_program_demo.py` / `psi_compiler.py` 头注释）

```
for k = 1..K: emb[a][2k−2]=cos(2πka/p); emb[a][2k−1]=sin(2πka/p)
TrigProduct 用 cos/sin 加法律做双线性（手设、无训练）
Readout: logits[c] = Σ_k [cos(k(a+b))cos(kc) + sin(k(a+b))sin(kc)]
                   = Σ_k cos(k(a+b−c))  → 最大值在 c=(a+b) mod p
p=23,K=11: 1012 params, acc=1.0（p=17/13/7 同样 1.0）
```

### 智能骨架分区 + 近因阈值（`tools/intelligence_skeleton.py` 头注释；`INTELLIGENCE_SKELETON.md`）

```
d=512:  A=[0:128] 当前词身份 | B=[128:256] prev-token 缓冲 | O=[256:384] 归纳/推理输出 | K=[384:512] 知识
近因:   θ_i = base^(−i/half); 要求每项非负 ⇒ θ_i < π/(2·d_max+1); d_max=30 ⇒ i ≥ 83 ⇒ 置零 i<83 的 wq/wk 旋转对
写读错开: GDN conv tap：q/k 读前一拍；v 读当前拍（否则空状态靠自喂也答对，是假能力）
```

完整脚本在 `code/proj-ext-weight-research/`：tools 91 个 .py 全在库；另有关键 tmp_psi 29 个、reverse/evidence 7 个、from_dump 11 个文本（全量 5,874 个 C 侧文本见 `_MANIFEST-sha256.tsv`）。

## 坑与教训

1. **“能力已复刻”被成批撤回**：2026-12-06 07:42「源码纠错与主入口修复」撤回了此前「完整能力已复刻/机制全证/剩工程放大」等说法；`psi_lang_principles.md` §十 白纸黑字：「前文…撤回」。引用任何 12-05/12-06 里程碑前先查更晚的更正（notebook 顶部索引说 128 条否定链）。
2. **down 矩阵分解重构只证明该线性矩阵重构**，不等于整个专家函数/完整通用能力（§十）。旧 d512、逐源层递归调度、「≤80 维足够」只是历史构造，被后续 d1536/允许有损/有限 RAM/原生连续状态口径取代（§十；task_plan §9.1）。
3. **输出 unembed 用 `output.weight`，不是 `token_embd`**（不绑定）。用错全是噪声假象（`WEIGHT_SOURCE.md`「Unembed」；notebook 13430）。
4. **张量取向陷阱**：dump 的 `ne` 与磁盘行主序相反；`np.fromfile(...).reshape(reversed(ne))` 才对。GDN 曾因用了转置 rel≈1.0；两者范数几乎相同（107.901 vs 107.897），**范数对不代表方向对**（`WEIGHT_SOURCE.md`「全部通过」）。
5. **专家是输入动态切换，静态截断/静态 512 基不行**：全局满秩 512 但每输入只 firing ~100–200 通道；静态截断 acc 0.694；每输入重构 cos 1.0（`WEIGHT_SOURCE.md`「MoE_Expert」）。`task_plan` §9 又把「把专家内容与用法当固定静态投影」列为错误。
6. **MoE router 行并不近正交**（行间 cos 均值 0.464/max 0.992），近正交的是专家 gate 行（0.004）——别混（`WEIGHT_SOURCE.md`「MoE_Router」）。
7. **“枢纽复用”是选择频率，不是权重共享**（notebook `2026-12-06 枢纽复用澄清`）。
8. **存储教训**：把 29.8 GB 的 IQ4_XS GGUF 解成 f32 变 143.6 GB（npy）；后来压成 int8 = 29.3 GB（notebook 自述；本轮实测 mmap 目录 33.56 GB）→ 教训：**提取时应保留量化格式**，不该全展开 f32 常驻磁盘（notebook 18969、19004、19038-19040）。
9. **GPU 写张量要向量化**：连续逐行给 GPU 视图赋值会丢行（读回非零行 5/4/0/4；向量化后 5/5/5/5，选齐有效格 50%→100%）（notebook `2026-12-06 四流读门接入原生 PKM 写回`）。
10. **不要拿静态的东西对齐动态的模型**（owner 多次纠正）；权重是高维代码，动态路由/动态读写都要联立（`intelligence_mechanism_and_reproduction.md` §八；`psi_lang_principles.md` §十）。
11. **notebook 有 8 份重复且混入撤回结论**，不能把它当逐日真值；好的入口是顶部 2026-12-08 索引与 `psi_lang_principles.md` §十。
12. `experiment_log.md` 多行 `(parse err)`（早期日志解析失败），不要把它当完整结果表。

## 待办 / 可清理项

- **2026-12-18 全量文本入库后：仍判 `deletion_readiness: partial`。** 技术文本（5,874 文件 / 78.66 MB）已全部逐字入库并逐文件 sha256 对账，方法/代码/文本读数可还原；未入库的是 19.80 GB 二进制、在用 `gpu_env`（1.47 GB）与 `.git`（3.37 GB）。
- 要整目录删 `C:\权重研究` 还差：① `gpu_env/` 训练在用——须先停用/迁走或明确单列保留（原文要求「保留，不删」）；② 19.80 GB 二进制里，`transfer_35b_9b` 11.35 GB 的 checkpoint/嵌入（如 `intelligence_skeleton.pt` 550 MB、`life_gen_massive1024.pt` 2.30 GB、`emb_vl_5120.npy` 3.11 GB）与 `tmp_psi` 2.80 GB（`verify_large_skeleton.pt` 2.30 GB）是否可弃需 owner 拍板：库内有全部生成脚本/文档，但训练/实验 checkpoint 的精确复现未验证；`psi_compiler_real/qwen3vl_mmproj_tensors`（2.22 GB）与 `mmproj_tensors`（1.66 GB）可按 `extract_mmproj.py` 等从源 mmproj GGUF 重提。③ `.git` 3.37 GB 只是版本历史。
- 若 owner 接受「文本已全入库、二进制 checkpoint 属可重跑原料、`gpu_env` 单列保留」，则除 `gpu_env` 外的 19.80 GB 二进制可清；否则维持 partial。按当前事实，本卡不设 `cleanup_candidate: true`。
- 若要临时腾空间：优先只在 **dump** 侧（见 `proj-ext-weight-research-dump`「待办 / 可清理项」）；不要动 `gpu_env`。
