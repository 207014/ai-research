# Generate experiment log from evidence json timestamps + key results + repro commands.
import os, json, glob, datetime
ROOT = r"C:\权重研究"
# evidence dir -> script mapping
MAP = {
    "grok_lang": "grok_lang_demo.py", "grok_permodel": "grok_permodel_edit.py",
    "grok_program": "grok_program.py", "opus_circuit": "opus_parse.py",
    "psi_ceiling": "psi_ceiling.py", "psi_circuit": "psi_circuit_reverse.py",
    "psi_clean_write": "psi_clean_write.py", "psi_compiler": "psi_compiler.py",
    "psi_general_lang": "psi_general_lang.py", "psi_superposition": "psi_superposition.py",
    "psi_reverse": "psi_reverse.py", "qwen_circuits": "qwen_circuits.py",
    "qwen_fullmap": "qwen_fullmap.py", "qwen_induction": "qwen_induction.py",
    "qwen_mlp": "qwen_mlp.py", "qwen_causal": "qwen_causal.py",
    "dialogue": "psi_dialogue.py", "dialogue2": "psi_dialogue2.py",
    "speak": "psi_speak.py", "speak2": "psi_speak2.py", "generate": "psi_generate.py",
    "generate_real": "psi_generate_real.py", "vocab_lang": "psi_vocab_lang.py",
    "hallucination": "qwen_hallucination.py", "context_loss": "qwen_context_loss.py",
    "context_fix": "qwen_context_fix.py", "longctx": "qwen_longctx.py",
    "longctx_fix": "qwen_longctx_fix.py", "longctx_surgery": "qwen_longctx_surgery.py",
    "halluc_reduce": "qwen_halluc_reduce.py", "rag_fix": "qwen_rag_fix.py",
    "qwen4_halluc": "qwen4_halluc_test.py", "qwen4_longctx": "qwen4_longctx.py",
    "qwen4_longctx_fix": "qwen4_longctx_fix.py", "qwen4_multiturn": "qwen4_multiturn.py",
    "cot_compare": "qwen4_cot.py", "mlp_map": "qwen_mlp_map.py",
    "macro_stats": "qwen_macro_stats.py", "universal_vocab": "qwen_univ_vocab.py",
    "wordseg": "qwen_wordseg.py", "reasoning": "qwen_reasoning.py",
    "surgery": "qwen_surgery.py",
}

def key_result(d):
    if not isinstance(d, dict):
        return str(d)[:60]
    keys = ["accuracy", "acc", "correct", "recovered", "n_induction", "success",
            "overall", "overall_base", "overall_fixed", "base_halluc", "fixed_halluc",
            "eval_relRMSE", "n_whole", "n_content", "total_covered", "hypothesis_supported"]
    parts = []
    for k in keys:
        if k in d:
            parts.append(f"{k}={d[k]}")
    if not parts:
        parts = [f"{k}={str(v)[:20]}" for k, v in list(d.items())[:3]]
    return ", ".join(parts)[:90]

rows = []
seen = set()
for base in [os.path.join(ROOT, "evidence"), ROOT]:
    for jp in glob.glob(os.path.join(base, "*", "*.json")):
        dirname = os.path.basename(os.path.dirname(jp))
        if dirname in ("tools", "evidence", "halluc_watch", "universal_vocab") and base == ROOT:
            if dirname != "universal_vocab":
                continue
        script = MAP.get(dirname, "?")
        mt = datetime.datetime.fromtimestamp(os.path.getmtime(jp)).strftime("%m-%d %H:%M")
        try:
            d = json.load(open(jp, encoding="utf-8"))
            kr = key_result(d)
        except Exception:
            kr = "(parse err)"
        sig = (dirname, os.path.basename(jp))
        if sig in seen:
            continue
        seen.add(sig)
        rows.append((mt, script, dirname + "/" + os.path.basename(jp), kr))
rows.sort()
lines = ["| 时间 | 脚本 | 证据 | 关键结果 |", "|---|---|---|---|"]
for mt, script, ev, kr in rows:
    lines.append(f"| {mt} | {script} | {ev} | {kr} |")
log = "\n".join(lines)
open(os.path.join(ROOT, "experiment_log.md"), "w", encoding="utf-8").write(log + "\n")
print(f"generated {len(rows)} log entries -> experiment_log.md")
print(log[:1500])