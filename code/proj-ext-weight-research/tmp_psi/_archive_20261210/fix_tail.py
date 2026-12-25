import pathlib

p = pathlib.Path("C:/权重研究/tmp_psi/life_native_logits_compose.py")
s = p.read_text(encoding="utf-8")
marker = "import json as _j"
head = s.split(marker)[0]
tail = '''import json as _j
import pathlib as _pl
_out = _pl.Path("C:/权重研究/reverse_35b/evidence_repair_20261206/native_logits_scale_scan.json")
_out.write_text(_j.dumps({"question": "Best accuracy achievable with life's tied native head",
                          "scale_scan": [{"mult": m, "correct": o, "total": len(chains)} for m, o in results]},
                         ensure_ascii=False, indent=2), encoding="utf-8")
'''
p.write_text(head + tail, encoding="utf-8")
print("fixed tail")
