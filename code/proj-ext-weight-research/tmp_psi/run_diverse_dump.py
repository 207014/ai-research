import argparse
import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from analyze_activations import Snapshot

DUMP = Path(r"C:\权重研究\reverse_35b\activations_diverse2")
EXE = Path(r"C:\aimodels\llama.cpp\build\bin\Release\llama-eval-callback.exe")
MODEL = Path(r"C:\aimodels\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
PROMPTS = [
 "宇宙起源于大爆炸。恒星通过核聚变发光。黑洞的引力极强。光速是每秒三十万公里。量子力学描述微观粒子。进化论解释物种起源。相对论改变了时空观。原子由质子中子电子组成。",
 "看书能增长知识。阅读文字理解符号。语言承载思维。意识感知时间。历史记录文明。竹简是古代的书。文化传承民族。哲学追问存在。数学是科学的语言。逻辑推理得出结论。",
 "中国的首都是北京。法国的首都是巴黎。日本的樱花很美。熊猫吃竹子。老虎是肉食动物。春天花开秋天叶落。太阳东升西落。月亮有阴晴圆缺。大海波涛汹涌。高山巍峨耸立。",
 "医生治病救人。教师传授知识。工程师建造桥梁。农民种植粮食。程序员编写代码。律师维护正义。厨师烹饪美食。画家描绘世界。音乐家创作旋律。科学家探索真理。",
 "苹果是红色的水果。红旗迎风飘扬。火焰带来温暖。鲜血是红色的。玫瑰象征爱情。樱桃小巧甜美。辣椒刺激味蕾。夕阳染红天际。红宝石珍贵稀有。灯笼喜庆吉祥。",
 "def add(a,b): return a+b。for i in range(10): print(i)。if x>0: y=x else: y=-x。import numpy as np。class Node: pass。while True: break。try: f() except: pass。return result。",
 "The capital of France is Paris. Water boils at 100 degrees. Plants need sunlight to grow. The earth orbits the sun. Books contain knowledge. Time flows endlessly. Music expresses emotion.",
 "如果下雨就带伞。因为努力所以成功。虽然困难但是坚持。不仅聪明而且勤奋。只要功夫深铁杵磨成针。塞翁失马焉知非福。千里之行始于足下。学而不思则罔思而不学则殆。",
]
FILTERS = [
    "model.input_embed", "hc_init", "hc_mixed", "hc_inject", "hc_combine",
    "l_last", "ffn_moe_topk", "ffn_moe_weights_norm", "ffn_moe_out",
    "ffn_out", "linear_attn_out", "attn_output", "result_norm", "result_output",
]


def write_json(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def command_for(prompt):
    command = [str(EXE), "-m", str(MODEL), "-p", prompt, "-ngl", "99", "-c", "512", "-n", "0"]
    for name in FILTERS:
        command.extend(["--tensor-filter", name])
    return command


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--limit", type=int, default=1)
    parser.add_argument("--output-root", type=Path, default=DUMP)
    options = parser.parse_args()
    if not 1 <= options.limit <= len(PROMPTS):
        parser.error(f"limit must be between 1 and {len(PROMPTS)}")
    prompts = PROMPTS[:options.limit]
    if not options.execute:
        print(json.dumps({"mode": "dry_run", "prompts": len(prompts), "filters": FILTERS,
                          "output_root": str(options.output_root),
                          "layout": "unique_run/prompt_000/manifest.jsonl",
                          "existing_dumps_modified": False}, ensure_ascii=False, indent=2))
        return 0
    if not EXE.is_file() or not MODEL.is_file():
        raise FileNotFoundError("Source executable or GGUF is missing")
    check = subprocess.run(
        ["powershell.exe", "-NoProfile", "-Command",
         "@(Get-Process -Name 'llama-server','llama-eval-callback' -ErrorAction SilentlyContinue).Count"],
        capture_output=True, text=True, check=True,
    )
    if int(check.stdout.strip()):
        raise RuntimeError("A source model is already running; concurrent loading is disabled")
    options.output_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    run = options.output_root / (stamp + "_" + str(os.getpid()))
    run.mkdir(exist_ok=False)
    executable_hash = hashlib.sha256(EXE.read_bytes()).hexdigest()
    statuses = []
    for index, prompt in enumerate(prompts):
        directory = run / f"prompt_{index:03d}"
        directory.mkdir(exist_ok=False)
        command = command_for(prompt)
        write_json(directory / "request.json", {
            "prompt_index": index, "prompt": prompt,
            "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            "command": command, "executable_sha256": executable_hash,
            "model_path": str(MODEL), "model_size": MODEL.stat().st_size,
            "model_mtime_ns": MODEL.stat().st_mtime_ns,
            "scope": "source model activation evidence, not a life capability test",
        })
        print(f"[{index + 1}/{len(prompts)}] {directory}", flush=True)
        environment = dict(os.environ, LLAMA_DUMP_DIR=str(directory))
        try:
            with (directory / "stdout.log").open("wb") as stdout, (directory / "stderr.log").open("wb") as stderr:
                result = subprocess.run(command, env=environment, stdout=stdout, stderr=stderr,
                                        timeout=900, check=False)
            status = {"returncode": result.returncode, "directory": str(directory)}
            if result.returncode != 0:
                raise RuntimeError(f"Source process failed with exit code {result.returncode}")
            snapshot = Snapshot(directory)
            status["integrity"] = snapshot.report()
            snapshot.require_valid()
            for layer in range(40):
                snapshot.ffn_input(layer)
            status["status"] = "captured"
        except Exception as error:
            status = {"directory": str(directory), "status": "failed", "error": str(error)}
            write_json(directory / "status.json", status)
            write_json(run / "status.json", {"status": "failed", "prompts": statuses + [status]})
            raise
        write_json(directory / "status.json", status)
        statuses.append(status)
    write_json(run / "status.json", {"status": "captured", "prompts": statuses})
    print(f"Captured {len(statuses)} independent prompt snapshots: {run}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())