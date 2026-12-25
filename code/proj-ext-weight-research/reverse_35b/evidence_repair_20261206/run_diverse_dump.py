# 批量多样残差dump饱和流形:长prompt覆盖多域,抓l_last残差+MoE路由,供局部路由泛化
import os, subprocess, sys, json
DUMP = r"C:\权重研究\reverse_35b\activations_diverse2"
os.makedirs(DUMP, exist_ok=True)
mf = os.path.join(DUMP, "manifest.jsonl")
if os.path.exists(mf): os.remove(mf)
env = dict(os.environ, LLAMA_DUMP_DIR=DUMP)
exe = r"C:\aimodels\llama.cpp\build\bin\Release\llama-eval-callback.exe"
model = r"C:\aimodels\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
# 多样长prompt覆盖广域(每prompt多句,抓多位置残差)
prompts = [
 "宇宙起源于大爆炸。恒星通过核聚变发光。黑洞的引力极强。光速是每秒三十万公里。量子力学描述微观粒子。进化论解释物种起源。相对论改变了时空观。原子由质子中子电子组成。",
 "看书能增长知识。阅读文字理解符号。语言承载思维。意识感知时间。历史记录文明。竹简是古代的书。文化传承民族。哲学追问存在。数学是科学的语言。逻辑推理得出结论。",
 "中国的首都是北京。法国的首都是巴黎。日本的樱花很美。熊猫吃竹子。老虎是肉食动物。春天花开秋天叶落。太阳东升西落。月亮有阴晴圆缺。大海波涛汹涌。高山巍峨耸立。",
 "医生治病救人。教师传授知识。工程师建造桥梁。农民种植粮食。程序员编写代码。律师维护正义。厨师烹饪美食。画家描绘世界。音乐家创作旋律。科学家探索真理。",
 "苹果是红色的水果。红旗迎风飘扬。火焰带来温暖。鲜血是红色的。玫瑰象征爱情。樱桃小巧甜美。辣椒刺激味蕾。夕阳染红天际。红宝石珍贵稀有。灯笼喜庆吉祥。",
 "def add(a,b): return a+b。for i in range(10): print(i)。if x>0: y=x else: y=-x。import numpy as np。class Node: pass。while True: break。try: f() except: pass。return result。",
 "The capital of France is Paris. Water boils at 100 degrees. Plants need sunlight to grow. The earth orbits the sun. Books contain knowledge. Time flows endlessly. Music expresses emotion.",
 "如果下雨就带伞。因为努力所以成功。虽然困难但是坚持。不仅聪明而且勤奋。只要功夫深铁杵磨成针。塞翁失马焉知非福。千里之行始于足下。学而不思则罔思而不学则殆。",
]
filters = ["l_last", "ffn_moe_topk", "ffn_moe_weights", "hc_mixed"]
total = 0
for pi, prompt in enumerate(prompts):
    args = [exe, "-m", model, "-p", prompt, "-ngl", "99", "-c", "512", "-n", "0"]
    for f in filters: args += ["--tensor-filter", f]
    print(f"[{pi+1}/{len(prompts)}] dump: {prompt[:30]}...", flush=True)
    r = subprocess.run(args, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if os.path.exists(mf):
        lines = open(mf, encoding="utf-8").read().strip().split("\n")
        total = len(lines)
    print(f"  returncode {r.returncode} 累计{total}张量", flush=True)
print(f"[多样残差dump完成] {total}张量 -> {DUMP}", flush=True)