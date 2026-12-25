| 时间 | 脚本 | 证据 | 关键结果 |
|---|---|---|---|
| 12-04 20:59 | grok_program.py | grok_program/program.json | [{'neuron': 0, 'freq': 8, 'coeff': 0.020274577662348747, 'ph |
| 12-04 20:59 | grok_program.py | grok_program/result.json | base_acc=0.498113214969635, strong_neurons=0, freq_dist={} |
| 12-04 21:07 | grok_lang_demo.py | grok_lang/program.json | [{'neuron': 0, 'freq': 8, 'coeff': 0.6537694931030273, 'phas |
| 12-04 21:07 | grok_lang_demo.py | grok_lang/result.json | base_acc=0.6301887035369873, strong=130, freq_dist={'8': 85, '7': 38, ' |
| 12-04 21:34 | grok_permodel_edit.py | grok_permodel/result.json | base=0.498113214969635, rule_freqs=[2, 7, 11], weak_count=84 |
| 12-04 21:52 | psi_compiler.py | psi_compiler/result.json | ModAdd(p=23,K=11)={'acc': 1.0, 'params, ModAdd(p=17,K=8)={'acc': 1.0, 'params, ModAdd(p=13 |
| 12-04 22:11 | opus_parse.py | opus_circuit/circuit_meta.json | (parse err) |
| 12-04 22:37 | psi_superposition.py | psi_superposition/result.json | recovered=18 |
| 12-04 22:41 | psi_circuit_reverse.py | psi_circuit/result.json | N=40, d=16, single=5 |
| 12-04 22:44 | psi_clean_write.py | psi_clean_write/result.json | recovered=40 |
| 12-04 22:51 | psi_ceiling.py | psi_ceiling/result.json | acc={'mod23': 1.0, 'mod17': 1.0, 'induction': 1.0} |
| 12-04 23:02 | psi_general_lang.py | psi_general_lang/result.json | pattern_continuation=1.0, fewshot=True, semantic_gen=1.0 |
| 12-04 23:04 | qwen_induction.py | qwen_induction/induction_heads.json | n_induction=4 |
| 12-04 23:06 | qwen_induction.py | qwen_induction/lesion.json | intact=0.34, lesioned=0.28, drop=0.06 |
| 12-04 23:08 | qwen_circuits.py | qwen_circuits/circuit_census.json | prev=[{'layer': 8, 'head', dup=[{'layer': 7, 'head', ind=[{'layer': 9, 'head' |
| 12-04 23:15 | qwen_fullmap.py | qwen_fullmap/fullmap.json | (parse err) |
| 12-04 23:15 | qwen_mlp.py | qwen_mlp/mlp_neurons.json | (parse err) |
| 12-04 23:20 | qwen_univ_vocab.py | universal_vocab/clusters.json | 0={'size': 168, 'domin, 1={'size': 112, 'domin, 2={'size': 930, 'domin |
| 12-04 23:20 | qwen_univ_vocab.py | universal_vocab/stats.json | n_content=57387 |
| 12-04 23:20 | qwen_univ_vocab.py | universal_vocab/universal_vocab.json | accuracy={'id': 32729, 'surface': 'english_alpha', 'script': 'latin', 'cluster': 29}, acc= |
| 12-04 23:31 | qwen_macro_stats.py | macro_stats/macro_stats.json | summary={'q_proj': {'shape':, recon_demo={'10': {'rel_error': |
| 12-04 23:32 | psi_vocab_lang.py | vocab_lang/category_rules.json | (parse err) |
| 12-04 23:35 | psi_speak.py | speak/speak.json | (parse err) |
| 12-04 23:37 | psi_speak2.py | speak2/speak2.json | (parse err) |
| 12-04 23:40 | psi_generate.py | generate/generated.json | (parse err) |
| 12-04 23:43 | psi_generate_real.py | generate_real/generate_real.json | lex_sizes={'animal': 14, 'food, total_lex=58, sentences=['鸟吃葡萄。', '上海是美丽的城市。 |
| 12-04 23:45 | psi_dialogue.py | dialogue/dialogue.json | [{'user': '你好', 'intent': 'greeting', 'response': '你好！很高兴和你聊 |
| 12-04 23:48 | qwen_wordseg.py | wordseg/wordseg.json | n_whole=77767, n_content=44649 |
| 12-04 23:49 | psi_dialogue2.py | dialogue2/dialogue2.json | [{'context': ['问', '北京', '答', '城市', '问', '上海', '答', '城市', '问 |
| 12-05 00:10 | qwen_hallucination.py | hallucination/hallucination.json | rows=[{'country': '中国', ', hyp_entropy=True, hyp_top1=True |
| 12-05 00:14 | qwen_surgery.py | surgery/surgery.json | success=True |
| 12-05 00:16 | qwen_reasoning.py | reasoning/reasoning.json | [{'prompt': '3+5=', 'answer': '8', 'kind': 'arithmetic', 'em |
| 12-05 00:17 | qwen_mlp_map.py | mlp_map/mlp_map.json | layer_cat_count={'0': {'animal': 330, totals={'animal': 8609, 'co |
| 12-05 00:20 | ? | causal/causal.json | mlp_rest={'0': 0.529, '1': -0, attn_rest={'0': -0.025, '1': -, mlp_top=[[0, 0.529], [16, 0 |
| 12-05 00:21 | qwen_context_loss.py | context_loss/context_loss.json | cases=[{'context': '小明最喜欢吃, aggregate=[{'mask_frac': 0.0,  |
| 12-05 00:23 | qwen_context_fix.py | context_fix/context_fix.json | overall_base=0.5416666666666666, overall_fixed=0.25 |
| 12-05 00:25 | qwen_longctx.py | longctx/longctx.json | results=[{'length': 50, 'pos, by_length=[{'length': 50, 'cor |
| 12-05 00:27 | qwen_longctx_fix.py | longctx_fix/longctx_fix.json | base_halluc=0.25 |
| 12-05 00:28 | qwen_longctx_surgery.py | longctx_surgery/longctx_surgery.json | [{'factor': 1.0, 'cases': [{'length': 500, 'answer': '42', ' |
| 12-05 00:29 | qwen_halluc_reduce.py | halluc_reduce/halluc_reduce.json | greedy=0.333, temp0.3=0.333, self_consist5=0.333 |
| 12-05 00:29 | qwen_rag_fix.py | rag_fix/rag_fix.json | no_rag=0.125, with_rag=0.875 |
| 12-05 00:33 | qwen4_halluc_test.py | qwen4_halluc/qwen4_halluc.json | rows=[{'q': '中国的首都是哪里？只回答, summary={'fact_known': 1.0,  |
| 12-05 00:36 | qwen4_longctx.py | qwen4_longctx/qwen4_longctx.json | [{'chars': 300, 'position': 'middle', 'answer': '', 'correct |
| 12-05 00:39 | qwen4_longctx_fix.py | qwen4_longctx_fix/qwen4_longctx_fix.json | base_halluc=0.0, fixed_halluc=0.0 |
| 12-05 00:58 | qwen4_multiturn.py | qwen4_multiturn/qwen4_multiturn.json | [{'n_filler': 0, 'adherence': 1.0, 'final_ok': True, 'final' |
| 12-05 01:37 | qwen4_cot.py | cot_compare/big_cot.json | [{'q': '一个房间3只猫，每只猫看到2只猫，房间共几只猫？', 'truth': '3', 'answer': ' |
