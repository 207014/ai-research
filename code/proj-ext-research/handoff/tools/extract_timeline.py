"""Build a two-sided timeline from a Claude Code transcript: what the owner asked and what I answered,
interleaved in time. Owner messages: full text. My replies: the first ~700 chars of the visible prose
(thinking blocks and tool calls are dropped). Tool results are dropped.
Usage: python -I extract_timeline.py <transcript.jsonl> <out.txt>"""
import json, sys, datetime

src, dst = sys.argv[1], sys.argv[2]
REPLY_CAP = 700
out, n_user, n_asst = [], 0, 0
with open(src, encoding="utf-8", errors="replace") as f:
    for line in f:
        try:
            o = json.loads(line)
        except Exception:
            continue
        if o.get("isSidechain"):
            continue
        ts = o.get("timestamp")
        try:
            when = datetime.datetime.fromisoformat(ts.replace("Z", "+00:00")).astimezone().strftime("%m-%d %H:%M")
        except Exception:
            when = "?"
        msg = o.get("message", {})
        c = msg.get("content")
        if o.get("type") == "user" and not o.get("isMeta"):
            texts = []
            if isinstance(c, str):
                texts.append(c)
            elif isinstance(c, list):
                for part in c:
                    if isinstance(part, dict) and part.get("type") == "text":
                        texts.append(part.get("text", ""))
            t = "\n".join(x for x in texts if x).strip()
            if not t:
                continue
            head = t.lstrip()
            if head.startswith("<system-reminder>") or head.startswith("<task-notification") or head.startswith("<local-command") \
               or head.startswith("Caveat:") or head.startswith("[Request interrupted"):
                continue
            if head.startswith("This session is being continued"):
                t = "[压缩摘要，略；要点见交接文档 §附录]"
            out.append(f"\n===== 负责人 [{when}] =====\n{t}")
            n_user += 1
        elif o.get("type") == "assistant":
            texts = []
            if isinstance(c, list):
                for part in c:
                    if isinstance(part, dict) and part.get("type") == "text":
                        texts.append(part.get("text", ""))
            t = "\n".join(x for x in texts if x).strip()
            if not t:
                continue                                   # tool-only turn: no visible reply
            if len(t) > REPLY_CAP:
                t = t[:REPLY_CAP] + f" …[回复共 {len(t)} 字，截断]"
            out.append(f"----- 我的回答 [{when}] -----\n{t}")
            n_asst += 1
with open(dst, "w", encoding="utf-8") as g:
    g.write("\n".join(out))
print(f"owner msgs {n_user}, my replies {n_asst}, chars {sum(len(x) for x in out)} -> {dst}")
