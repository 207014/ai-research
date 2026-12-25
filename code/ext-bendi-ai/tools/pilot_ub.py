import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "engine"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tune
cfgs = [
  {"ngl": 24, "threads": 4, "ctx": 8192, "ub": 512},
  {"ngl": 24, "threads": 4, "ctx": 8192, "ub": 2048},
]
rep = tune.run_sweep(cfgs, prompt="Explain quicksort in one sentence", repeats=2,
                     out=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "reports", "sweep-ub-pilot.json"))
for r in rep["rows"]:
    print("%s decode %.2f prefill %.2f" % (r["cfg"], r["decode_tps_p50"], r["prefill_tps_p50"]))
print("pilot done")
