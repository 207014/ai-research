"""Teacher-forced 逐层 rel 表：每层用转储 l_last-(L-1) 作输入，隔离链漂移，只量原语本身。"""
import json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, r"C:\权重研究\tmp_psi")
import native_full as nf

def tf_verify(pd, ids):
    d = nf.DUMP / pd
    pe = nf.ple_emb(ids)
    rows = []
    for L in range(40):
        prev = nf.get(d, "hc_init").reshape(-1,4,2048) if L==0 else nf.get(d, f"l_last-{L-1}").reshape(-1,4,2048)
        if L in nf.PLE_LAYERS:
            prev = nf.ple_forward(prev, pe, L)
        m, inj = nf.hc_mix(prev, L, "attn")
        o = nf.gdn_forward(L, m) if L in nf.GDN else nf.attn_forward(L, m)
        R1 = nf.hc_combine(prev, o, inj)
        if L == 39:
            R1 = R1[-1:]
        m2, inj2 = nf.hc_mix(R1, L, "ffn")
        mo, idx = nf.moe(m2, L)
        R2 = nf.hc_combine(R1, mo, inj2)
        lref = nf.get(d, f"l_last-{L}").reshape(-1,4,2048)
        tk = nf.get(d, f"ffn_moe_topk-{L}").astype(int).reshape(-1,8)
        match = float((np.sort(idx,1)==np.sort(tk,1)).all(1).mean())
        rows.append({"layer": L, "l_last_rel": nf.rel(R2, lref), "topk_match": match})
    return rows

if __name__ == "__main__":
    out = {}
    for pd in ["prompt_001_dialogue_01", "prompt_002_dialogue_02"]:
        ids = nf.token_ids_from_log(nf.DUMP / pd)
        t0=time.time()
        rows = tf_verify(pd, ids)
        out[pd] = rows
        mx = max(r["l_last_rel"] for r in rows)
        print(f"{pd}: TF max l_last rel {mx:.5f} ({time.time()-t0:.0f}s)")
        for r in rows:
            print(f"  L{r['layer']:2d} {r['l_last_rel']:.5f} topk {r['topk_match']:.3f}")
    json.dump(out, open(r"C:\权重研究\tmp_psi\_tf_table.json","w"), ensure_ascii=False, indent=1)