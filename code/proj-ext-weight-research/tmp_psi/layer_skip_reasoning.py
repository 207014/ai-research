"""跳层是否毁掉推理:用有标准答案的题做生成测试(温度0),按配置统计正确率。
每个配置启动一次 llama-server(设 LLAMA_SKIP_LAYERS),逐题请求,完了关掉,避免两个实例抢显存。"""
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

STARTED = time.time()
ROOT = Path(r"C:\权重研究\reverse_35b")
SERVER = Path(r"C:\aimodels\llama.cpp\build\bin\Release\llama-server.exe")
MODEL = Path(r"C:\aimodels\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
PORT = 8097

QUESTIONS = [
    ("算术", "17 + 28 = ", "45"),
    ("算术", "9 × 8 = ", "72"),
    ("算术", "100 - 37 = ", "63"),
    ("算术", "144 ÷ 12 = ", "12"),
    ("逻辑", "如果所有的猫都是动物，咪咪是一只猫，那么咪咪是", "动物"),
    ("事实", "中国的首都是", "北京"),
    ("事实", "水的化学式是", "H2O"),
    ("代码", "def add(a, b):\n    return a + b\n\nprint(add(3, 4))  # 输出", "7"),
    ("翻译", "把「你好」翻译成英文：", "Hello"),
    ("推理", "小明有5个苹果，吃了2个，又买了3个，现在他有", "6"),
]

CONFIGS = {
    "baseline": "",
    "skip_6_17": ",".join(str(layer) for layer in range(6, 18)),
    "skip_1_30": ",".join(str(layer) for layer in range(1, 31)),
}


def wait_ready(deadline):
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as response:
                if response.status == 200:
                    return True
        except Exception:
            time.sleep(2)
    return False


def ask(prompt):
    payload = json.dumps({"prompt": prompt, "n_predict": 8, "temperature": 0.0, "stop": ["\n"]}).encode()
    request = urllib.request.Request(f"http://127.0.0.1:{PORT}/completion", data=payload,
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.loads(response.read().decode())["content"]


def run_config(name, skip):
    env = dict(os.environ)
    env.pop("LLAMA_SKIP_LAYERS", None)
    if skip:
        env["LLAMA_SKIP_LAYERS"] = skip
    process = subprocess.Popen(
        [str(SERVER), "-m", str(MODEL), "-ngl", "99", "-c", "1024", "--port", str(PORT), "--host", "127.0.0.1"],
        env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        if not wait_ready(time.time() + 600):
            raise RuntimeError(f"{name}: server did not become ready")
        rows = []
        for kind, prompt, expected in QUESTIONS:
            answer = ask(prompt).strip()
            rows.append({"kind": kind, "prompt": prompt, "expected": expected, "answer": answer,
                         "correct": expected.lower() in answer.lower()})
        return rows
    finally:
        process.terminate()
        try:
            process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            process.kill()


summary = {
    "question": "Does skipping layers destroy reasoning, even when the output distribution barely moves?",
    "method": "Greedy generation on questions with known answers, one server per skip configuration.",
    "configs": {},
}
for name, skip in CONFIGS.items():
    rows = run_config(name, skip)
    correct = sum(row["correct"] for row in rows)
    summary["configs"][name] = {
        "skipped_layers": skip.count(",") + 1 if skip else 0,
        "correct": correct,
        "total": len(rows),
        "accuracy": correct / len(rows),
        "by_kind": {kind: f"{sum(r['correct'] for r in rows if r['kind'] == kind)}/"
                          f"{sum(1 for r in rows if r['kind'] == kind)}"
                    for kind in sorted({row["kind"] for row in rows})},
        "answers": rows,
    }
    print(f"{name}: {correct}/{len(rows)}", flush=True)

out_path = ROOT / "evidence_repair_20261206" / "layer_skip_reasoning.json"
with out_path.open("x", encoding="utf-8") as stream:
    json.dump(summary, stream, ensure_ascii=False, indent=2)
print(json.dumps({name: {k: v for k, v in row.items() if k != "answers"}
                  for name, row in summary["configs"].items()}, ensure_ascii=False, indent=2), flush=True)
print(f"artifact {out_path} {time.time() - STARTED:.0f}s", flush=True)
