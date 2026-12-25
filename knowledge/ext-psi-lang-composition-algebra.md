---
id: know-ext-psi-lang-composition-algebra
title: "Ψ-lang 权重原语与组合代数：把权重当函数的读写语法"
type: knowledge
status: active
created: 2026-12-18
updated: 2026-12-18
summary: "Ψ-lang 把权重当函数：原语表 + 组合代数（串联>>、并联|、route、recur、lookup）。通用写律 W+=(v−Wk)⊗k/(k·k)、多键 W=V·K⁺。范围限有限电路与局部原语；完整 35B→life 联合编译未闭合，2026-12-06 后旧「已复刻」说法已撤回。"
tags: [psi-lang, 权重编程, 组合代数, 写律, 原语, 零训练, 知识]
source_paths:
  - C:/权重研究/psi_lang_principles.md
  - C:/权重研究/general_language_weight_architecture.md
  - C:/权重研究/psi_lang_program_manifest.json
  - C:/权重研究/tools/psi_composition_algebra.py
  - C:/权重研究/tools/psi_universal_write_law.py
  - C:/权重研究/tools/psi_lang_program.py
  - C:/权重研究/tools/psi_lang_compiler.py
  - C:/权重研究/tools/psi_generative_primitives.py
  - C:/权重研究/tools/psi_compiler.py
  - C:/权重研究/tools/fourier_program_demo.py
  - C:/权重研究/tools/intelligence_skeleton.py
confidence: medium
unread: false
extraction:
  read_level: full
  files_read: 7
  notes: >-
    读 psi_lang_principles.md 全文（含 §八证据范围与 §十 2026-12-06 之后的缺口）、general_language_weight_architecture.md 全文、psi_lang_program_manifest.json 全文、tools/psi_composition_algebra.py（函数段 + 演示段）、psi_universal_write_law.py 头部、psi_lang_program.py 头部、psi_lang_compiler.py 头部注释与 canonicalize_swiglu 开头；未复跑。§十、task_plan_20261207.md §9 的更正优先于旧里程碑。 2026-12-18：C 侧 5,874 文本（78.66 MB）已全量入库，全量清单见 code/proj-ext-weight-research/_MANIFEST-sha256.tsv。
deletion_readiness: partial
what_would_be_lost: "2026-12-18 全量文本入库后：C 侧 5,874 个技术文本（78.66 MB）与本卡引用的源文件/脚本全部在 code/proj-ext-weight-research/，逐文件 sha 见 _MANIFEST-sha256.tsv（5,885 行），本卡自足。仍未入库的是 C 侧 19.80 GB 二进制 checkpoint/权重（gpu_env 1.47 GB 在用）与 D 侧 200.73 GB 原料，项目级判档见 proj-ext-weight-research 的 partial。"
references:
  - "C:/权重研究/psi_lang_principles.md §一–六、§八、§十"
  - "C:/权重研究/general_language_weight_architecture.md"
  - "C:/权重研究/tools/psi_composition_algebra.py"
  - "C:/权重研究/tools/psi_universal_write_law.py"
  - "C:/权重研究/tools/psi_lang_compiler.py（canonicalize_swiglu / compile_expert_channel_tiles）"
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

# Ψ-lang：权重原语与组合代数

## 核心公理（一句话）

**权重 = 函数 = 程序。** 每个权重张量编码一个函数（线性变换 / 非线性 / 检索 / 递归），整个模型是函数的复合；读模型 = 反编译成函数表达式，写模型 = 编译函数成权重（`psi_lang_principles.md` §一）。它区分：不是模型架构（层数/头数/维度），不是代码架构（forward 函数/类调用），是**权重层的功能语义结构**（`general_language_weight_architecture.md`「与模型架构/代码架构的区别」）。

## 原语表

`psi_lang_principles.md` §二 / `general_language_weight_architecture.md` 的原语俯视图：

| 原语 | 函数语义 | 权重形式 | 35B 实例 |
|---|---|---|---|
| Linear | `y=Wx` | 矩阵 W | 所有投影 |
| GDN_Delta | `S=S·decay+β(v−Sk)kᵀ` | 状态矩阵 + decay | 30 层 |
| AttnHead | `softmax(QKᵀ)V` | Q/K/V/O | 16 q 头 GQA8，主干 10 层 |
| MoE_Expert | SwiGLU(x) | w1/w2/w3 | 每层 256 选 8 路由专家 + 共享专家 |
| MoE_Router | topk(Wx) | gate | 选 8 |
| Engram | `table[hash(ngram)]` | 嵌入表 | 160,003,584×128（16×10M） |
| HyperConnect | 多分支门控混合 | up/down/norm | 4 条 2048 维残差流 |
| TrigProduct | 角加法 | 双线性 | 傅里叶电路 |
| FourierReadout | 频率→类别投影 | 傅里叶基 | mod-add |

「懂这个原语」= 知道它的**输入→输出语义**：GDN = token 序列 → 带记忆的表示；Attn = 表示 → 关联加权表示；MoE_Expert = 表示 → 知识加工表示；Engram = n-gram → 模式向量（`psi_lang_principles.md` §四）。

## 组合代数（可执行语法）

定义在 `tools/psi_composition_algebra.py`（`psi_lang_principles.md` §三）：

| 算子 | 语义 | 代码要点 |
|---|---|---|
| 串联 `f>>g` | f 的输出喂 g（信息流/推理链） | `lambda x: g(f(x))` |
| 并联 `f\|g` | 同输入，输出相加/拼接（多专家/多分支） | `lambda x: f(x)+g(x)` |
| 路由 `route(router, branches)` | 按输入选分支（MoE 式加权） | `out += w[i]*branches[i](x)` |
| 递归 `recur(f, state0, decay)` | 带状态循环（GDN/记忆） | `s = s*decay + f(x,s)` |
| 检索 `lookup(table, keyfn)` | 查表（Engram） | `lambda x: table[keyfn(x)]` |

`psi_lang_principles.md` §三 / `psi_lang_program_manifest.json` 的 `composition` 字段概括 35B 的组合：`routing: 动态选8专家`、`hub_reuse: 枢纽专家跨层复用`、`crystallization: 逐层结晶`、`recurrence: G层递归补容量`。**注意**：这些是研究纲领式概括；「递归补容量」旧构造在 §十 被列为历史，且 2026-12-06 的 owner 口径是「life 是连续思维，不是递归循环」。

已证（文档口径，非本卡复跑）：
- `FourierEmbed(a) ⊗ TrigProduct ⊗ FourierReadout` = **mod-add**，100%，1012 权重（p=23, K=11；`evidence/psi_compiler/result.json` 实测 acc=1.0、params=1012）。
- `PrevTokenHead >> InductionHead` = **上下文模式补全**，100%（`tools/psi_induction.py`）。
- `add1 >> add2 + 验证链` = **CoT**，100%（`tools/psi_cot.py`，文档 `psi_lang_principles.md` §三）。
- 范围是**指定电路、有限输入域**；不是完整通用能力（§八、§十；`general_language_weight_architecture.md`「联合编译的验收范围」）。

## 通用写律（「写权重」的最小配方）

来自 `tools/psi_universal_write_law.py`、`tools/psi_lang_program.py`、`psi_lang_principles.md` §八补：

```
单条： W+ = W + (v − W@k) ⊗ k / (k·k)       使 W+@k = v
多条： W  = V·K⁺                            （联合伪逆，顺序秩一有干涉）
```

- **容量规律**：事实 ≲ 维度，超容量靠稀疏路由（MoE）。
- `psi_universal_write_law.py` 用真实 35B 权重（FFN 专家 down、注意力 wo 等多处）验写后 `W@k==v` 误差 <1e-3。
- 局限：写律只解决「给定键值对的线性写入」；完整模型还含非线性、门、范数、递归状态与路由（`psi_lang_principles.md` §十；`task_plan_20261207.md` §9）。
- `psi_lang_compiler.py::canonicalize_swiglu` 是同一思想的「**不改变函数**的等价重写」：up 行除 s、down 列乘 s、gate 不动（SwiGLU 通道尺度自由）；不降维、不缩深度。

## 35B 的「动态组合」结论（别把组合画成静态图）

- 两次静态分析（token 标签匹配、几何方向匹配）都是 **0 边**；组合关系不在静态权重里，在真实输入下的激活流里（`intelligence_mechanism_and_reproduction.md` 开头；notebook「动态组合规律=权重架构核心」）。
- 三条观察规律：「动态路由（层内选 8）」「枢纽跨层复用」「逐层结晶到答案」；其中枢纽复用是**选择频率**，不是权重共享（notebook 2026-12-06 澄清）。
- `WEIGHT_SOURCE.md` 把 911/911 张量归到 13 个原语函数下；`psi_lang_program_manifest.json` 把 35B 的结构写成 `embedding / experts(10240) / engram / attention(layers 3..39) / gdn / output`。这些是**读权重得到的结构清单**，不是「能力已经完整复刻」的证据。

## 边界：这份知识什么时候能用，什么时候不能用

**能用**：解释「权重是函数」；用 5 个组合算子写小电路；用秩一/伪逆写律在少量键值对上做零训练写入；把 35B 的模块按函数语义对照（GDN/Attn/MoE/HC/Engram）。

**不能用**（已被后续证据限制，引用时必须带）：
- 不能说「完整能力已复刻 / 机制全证 / 剩工程放大」——`psi_lang_principles.md` §十 明确撤回。
- 不能把「down 矩阵分解重构 rel 1.4e-6」当完整专家函数保真——它只证明该线性矩阵的重构（§十）。
- 不能用**静态投影/单一 512 维基**去对齐动态模型（owner 口径；§十「动态组合」）。
- 旧 d512、逐源层递归调度、「≤80 维足够」只算历史构造（§十），当前是 d1536 / 允许有损 / 有限 RAM·VRAM / 原生连续状态。
- 不许把「Fourier mod-add 100% / 归纳头 100% / 两跳 65/65」外推成开放通用能力；这些各有自己的构造范围（§八、§十）。

## 出处

- 原始全文：`code/proj-ext-weight-research/psi_lang_principles.md`（§一–六、§八–十）、`code/proj-ext-weight-research/general_language_weight_architecture.md`、`code/proj-ext-weight-research/psi_lang_program_manifest.json`。
- 可运行片段：`code/proj-ext-weight-research/tools/psi_composition_algebra.py`、`psi_universal_write_law.py`、`psi_lang_program.py`、`psi_lang_compiler.py`、`psi_generative_primitives.py`。
- 读数见成果卡：`ach-ext-psi-lang-zero-training-circuits`。

> 2026-12-18 全量文本补录：C 侧 5,874 个技术文本（78.66 MB）已逐字入库 `code/proj-ext-weight-research/`，全量 path/sha256 见 `code/proj-ext-weight-research/_MANIFEST-sha256.tsv`（5,885 行）；本卡 `salvaged_code` 列 148 个关键 + manifest 自身。
