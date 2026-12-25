"""Pull ONLY what the project owner said out of a Claude Code transcript (.jsonl), in order.
Tool output and my own replies are skipped: they are huge and not the skeleton of the story.
Each line: local time | first 200 chars of the user's message.
Usage: python -I extract_owner_turns.py <transcript.jsonl> <out.txt>"""
import json, sys, datetime

src, dst = sys.argv[1], sys.argv[2]
n_in = n_out = 0
out = []
with open(src, encoding="utf-8", errors="replace") as f:
    for line in f:
        n_in += 1
        try:
            o = json.loads(line)
        except Exception:
            continue
        if o.get("type") != "user" or o.get("isMeta") or o.get("isSidechain"):
            continue
        msg = o.get("message", {})
        c = msg.get("content")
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
        # skip pure system/automation wrappers and tool-result echoes
        head = t.lstrip()
        if head.startswith("<system-reminder>") or head.startswith("<task-notification") or head.startswith("<local-command") \
           or head.startswith("Caveat:") or head.startswith("[Request interrupted"):
            continue
        ts = o.get("timestamp")
        try:
            when = datetime.datetime.fromisoformat(ts.replace("Z", "+00:00")).astimezone().strftime("%m-%d %H:%M")
        except Exception:
            when = "?"
        out.append(f"[{when}] {t}")
        n_out += 1
with open(dst, "w", encoding="utf-8") as g:
    g.write("\n\n".join(out))
print(f"lines read {n_in}, owner messages kept {n_out}, chars {sum(len(x) for x in out)} -> {dst}")
