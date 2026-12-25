# -*- coding: utf-8 -*-
"""汇总三份验证结果 → C:\权重研究\reverse_35b\verify_runtime_large.json"""
import sys, json, os
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
BASE = r"C:\权重研究\reverse_35b"
load = json.load(open(os.path.join(BASE, "verify_runtime_large_load.json"), encoding="utf-8"))
smoke = json.load(open(os.path.join(BASE, "verify_runtime_large_smoke.json"), encoding="utf-8"))
recipe = json.load(open(os.path.join(BASE, "verify_runtime_large_recipe.json"), encoding="utf-8"))

out = {
 "date": "2026-12-08",
 "env": {"python": r"C:\权重研究\gpu_env\Scripts\python.exe (3.10.11)", "torch": "2.4.1+cpu",
         "device": "cpu", "threads": 4, "repo_readonly": r"D:\研究\life"},
 "model": {"ckpt": r"C:\权重研究\transfer_35b_9b\life_gen_massive1024.pt",
           "load_procedure": "按 life_gen_massive1024_gpu.py 构造：blocks[0,1,2,4,6].mix.wb.bias→Parameter(-10)；blocks[3].mix.wq/wk→带bias Linear；blocks[5].ffn.w1→带bias Linear；然后 strict=True 加载（165键全配）",
           "strict_load_ok": load["ok"], "n_state_keys": load["n_state_keys"],
           "naive_strict_false_probe": {"unexpected_dropped": ["blocks.3.mix.wq.bias", "blocks.3.mix.wk.bias", "blocks.5.ffn.w1.bias"],
                                        "behavior_wrong": "naive 加载 top1='。'(9.41)，正确加载 top1='今天'(1.33)——3个bias承载编译函数，丢了行为就错"},
           "cfg": load["cfg"]},
 "smoke": smoke["checks"],
 "smoke_findings": smoke["findings"],
 "recipe": {k: recipe[k] for k in ("recipe", "before", "after", "mechanics", "capability", "seconds_total")},
 "env_findings": [
   {"id": "E1", "severity": "blocker(已在本验证内绕过)",
    "what": "torch 2.4.1+cpu Windows：默认 zip 序列化写 ≥2GiB 单张量产出损坏文件（mem_values 1024²×512 fp32 恰 2GiB；实测 2GiB-4B 正常、2GiB 损坏、legacy 格式正常）。Life.save 与 save_weights 都用默认 zip ⇒ 大配置第一次 sleep 尾部 save 即崩。",
    "crash": "RuntimeError: PytorchStreamReader failed reading zip archive: invalid header or archive is corrupted",
    "sites": ["D:\\研究\\life\\life\\run\\life.py:99 (torch.save(payload, tmp))",
              "D:\\研究\\life\\life\\run\\sleep.py:282 (torch.save({\"model\": ...}, tmp))"],
    "fix": "两处 torch.save 加 _use_new_zipfile_serialization=False（构建脚本147行正是这么交付的）；或升级 torch 到修复版。本验证脚本在进程内 monkey-patch torch.save 默认 legacy 后整套跑通，未改动仓库任何文件。",
    "side_note": "life.py:102-105 校验失败路径不清理 .tmp（崩后留下 6.7GB life_state.pt.tmp）；建议 chk 读取包 try/except 后 os.remove(tmp)"}],
 "changes_needed_for_large_full_runtime": [
   {"n": 1, "file_line": "life/run/life.py:99 与 life/run/sleep.py:282",
    "change": "torch.save(..., _use_new_zipfile_serialization=False)（或升级torch）。不改则大配置永远存不了盘：sleep() 最后一步 save 必崩。",
    "verified": "legacy 格式下 save/load 全量往返一致（模型/库/GDN/KV/rng/sleeper/下一拍输出逐项相等）"},
   {"n": 2, "file_line": "life/run/life.py:56-57 与 life/run/life.py:134-136（_load_full_state）",
    "change": "grow_memory 后存档的 mem_values/usage/bg_presence/k1/k2 形状变大，而 Life.__init__ 先按调用方骨架 strict load weights.pt ⇒ 形状不符 RuntimeError。存档（weights.pt 只有 model 键；life_state.pt 无 cfg）不带结构信息。修法：save() payload 里加 cfg（或至少 pkm_sub/ffn），__init__ 装载前按存档形状先 m.grow_memory/grow_ffn 再 load；短期可约定调用方按存档尺寸构造骨架（本验证用后者跑通）。",
    "verified": "1024→1025 生长后：直接重建 Life 崩 size mismatch；先 grow_memory(1025) 再建 Life 则全量一致"},
   {"n": 3, "file_line": "life/run/life.py:102-105",
    "change": "（次要）写盘校验失败时清理 tmp 文件，避免损坏残留占盘。",
    "verified": "E1 崩溃后 .tmp 残留实测 6.7GB"}],
 "assumptions_checked": {
   "upper_params_pkm5_nlo2": "正确：121参数（120上层+值表），emb/fnorm/ret_norm/wc_ret/wq_ret/blocks.0-1 全冻结，blocks.5.ffn 的 wq/qn/k1/k2/w1(含bias)/w2/wg 全部可学；make_opt CPU 返回 AdamW(118+2)+SparseAdam(值表, lr_mult4)",
   "grow_memory_remap_sub1024": "工作：旧格值/半键/usage 原样搬址；优化器矩（本torch版SparseAdam矩是稠密张量）按 (i1*1025+i2) 逐行核对搬移正确、新增行为0；生长后前向/学习/save/load(先按新尺寸构造)全通",
   "rep_len256_gt_window128": "无问题：默认 Sleeper(rep_len=256,steps=24) 在 window_max=128 上 consolidate 跑通（28.9s）；learn_replay 单次前向256token，注意力按窗128截断，RoPE相对位置正常",
   "card_dim512_lib": "一致：TorchLibrary(512)，卡范数≈sqrt(512)=22.627（量化误差<0.01）",
   "loss_w": "shape=32284 与词表一致，12个低权token正确；buffer persistent=False 随建随算，不受checkpoint影响",
   "MODE_IDS_pick": "可用：13个模式id(8..21)均在词表内，temp=0 argmax 正确",
   "scan_unit_cap_min_gap_chunk8": "兼容：97token长句切成64+33（unit_cap=64生效）；min_gap按token数与chunk无关；GDN chunk8 与逐步递推逐位一致（输出差1.7e-10，状态差9.1e-12）",
   "pick_replay_candidate_cap": "life.py:383 每觉抽 min(N,256) 随机候选再按年龄分层——均匀采样仍覆盖全库（99条库200次抽取覆盖35条），大库下是稀疏采样但非只取新料；非bug，容量参数",
   "tick_autonomous_sleep": "tick 抽中<睡>时内部调 sleep() 全链路跑通（含save，legacy下）"},
 "mechanics_verdict": {
   "ok": True,
   "evidence": "在线128步、库1006条、两次睡眠 d_new=+0.130/+0.177；值表276行被改且全部∈被读572行（0行越界更新）；121上层参数114个动了；dream 生成6+8条原型；save/load 往返一致",
   "note": "以上是在 legacy-save 替身下测得；不改源码时大配置在第一次 sleep 的 save 处崩（见 changes_needed #1）"},
 "capability_verdict": {
   "learned_facts_nll_drop": recipe["capability"]["fact_nll_delta"],
   "greedy_recall": "教后贪心续写仍不出教的数字（8848/6300/6371 均未生成，输出复读『300/天气』等）——NLL降但生成召回未成形",
   "unexplained_probe_changes": recipe["capability"]["probe_nll_delta_unexplained"],
   "old_witness_regression": "第二次睡眠 d_old=-0.740（旧见证变差），第一次配方睡眠无旧见证；smoke 里也见 d_old 负值",
   "note": "编译模型20轮小配方学不动召回≠mechanics失败，分开记账；未教探针NLL有+2.59/-2.95的无法解释变化，如实保留"},
 "scripts": [r"C:\权重研究\tmp_psi\verify_runtime_load.py",
             r"C:\权重研究\tmp_psi\verify_runtime_smoke.py",
             r"C:\权重研究\tmp_psi\verify_runtime_recipe.py",
             r"C:\权重研究\tmp_psi\verify_runtime_summary.py"],
 "raw_results": [os.path.join(BASE, f) for f in
                 ("verify_runtime_large_load.json", "verify_runtime_large_smoke.json", "verify_runtime_large_recipe.json")],
}
p = os.path.join(BASE, "verify_runtime_large.json")
with open(p, "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1, default=str)
print("written", p, os.path.getsize(p), "bytes")