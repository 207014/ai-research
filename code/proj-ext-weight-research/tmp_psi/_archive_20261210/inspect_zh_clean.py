"""看 zh_clean 的记录格式:字段名、文本字段、样例长度。"""
import json
from pathlib import Path

path = Path(r"D:\语料\zh_clean\clean_c.jsonl")
with path.open("r", encoding="utf-8", errors="replace") as stream:
    for index, line in enumerate(stream):
        if index >= 3:
            break
        record = json.loads(line)
        print(f"--- record {index}: keys={list(record.keys())}", flush=True)
        for key, value in record.items():
            if isinstance(value, str):
                print(f"  {key}: str len={len(value)} sample={value[:120]!r}", flush=True)
            else:
                print(f"  {key}: {type(value).__name__} {str(value)[:120]}", flush=True)
