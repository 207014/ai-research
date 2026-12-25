import argparse
import json
import sys
import time
import urllib.request


parser = argparse.ArgumentParser()
parser.add_argument("--tokens", type=int, default=1024)
parser.add_argument("--max-tokens", type=int, default=64)
parser.add_argument("--url", default="http://127.0.0.1:8083/v1/chat/completions")
parser.add_argument("--model", default="nex-n2.5-mini")
parser.add_argument("--tag", default="")
parser.add_argument("--salt", default="")
parser.add_argument("--salt-prefix", action="store_true",
                    help="put salt before the repeated prompt so prompt-cache reuse is defeated")
args = parser.parse_args()

# Repetitive ASCII gives a stable, controlled prompt. The server log records
# the exact token count for each request.
unit = "benchmark prompt token "
prefix = (args.salt + " ") if args.salt_prefix and args.salt else ""
suffix = (" " + args.salt) if args.salt and not args.salt_prefix else ""
user = prefix + (unit * max(1, args.tokens // 4)) + " Reply with exactly one short sentence. " + suffix
body = {
    "model": args.model,
    "messages": [{"role": "user", "content": user}],
    "max_tokens": args.max_tokens,
    "temperature": 0,
    "stream": True,
}
req = urllib.request.Request(
    args.url,
    data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
    headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
    method="POST",
)
started = time.perf_counter()
first = None
last = None
chunks = []
try:
    with urllib.request.urlopen(req, timeout=900) as resp:
        for raw in resp:
            now = time.perf_counter()
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                continue
            try:
                obj = json.loads(payload)
            except json.JSONDecodeError:
                continue
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                text = delta.get("content") or delta.get("reasoning_content") or ""
                if text:
                    if first is None:
                        first = now
                    last = now
                    chunks.append(text)
except Exception as exc:
    print(json.dumps({"ok": False, "error": repr(exc), "elapsed_s": round(time.perf_counter() - started, 3)}, ensure_ascii=False))
    sys.exit(2)
finished = time.perf_counter()
out = "".join(chunks)
print(json.dumps({
    "ok": True,
    "tag": args.tag,
    "requested_prompt_tokens": args.tokens,
    "max_tokens": args.max_tokens,
    "ttft_s": round((first or finished) - started, 3),
    "total_s": round(finished - started, 3),
    "decode_window_s": round((last - first) if first and last else 0, 3),
    "received_chars": len(out),
    "preview": out[:120],
}, ensure_ascii=False))
