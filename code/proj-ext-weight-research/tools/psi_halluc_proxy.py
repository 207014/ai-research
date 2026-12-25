# Psi-lang hallucination-catching proxy: Agent -> :8100 -> llama-server :8099.
# Logs every conversation + token logprobs to JSONL for hallucination analysis.
# Point your Agent at base_url=http://localhost:8100/v1, model=qwen4-pq.
import json, time, os, urllib.request, urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

UPSTREAM = "http://localhost:1234"
LOG = r"C:\权重研究\halluc_watch\conversations.jsonl"
os.makedirs(os.path.dirname(LOG), exist_ok=True)
PORT = 8100
# logit_bias boosting hedging tokens (algorithm-level honesty: model expresses uncertainty in its own words)
HEDGE_BIAS = {'105249': 3, '96539': 3, '100061': 3, '101688': 3, '104000': 3, '98309': 3, '100045': 3, '96349': 3, '113123': 3, '96070': 3, '100558': 3}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length)
        try:
            req = json.loads(body)
        except Exception:
            req = {}
        # logprobs not supported with tools+stream; only add when compatible
        if req.get("tools") and req.get("stream"):
            req.pop("logprobs", None); req.pop("top_logprobs", None)
        else:
            req["logprobs"] = True
            req["top_logprobs"] = 5
        # Qwen4 chat template only supports low/high/xhigh; map unsupported (e.g. medium)
        req["reasoning_effort"] = "none"  # disable over-thinking
        # RAG: retrieve from external knowledge base, inject before forwarding (small model grounds on big model's knowledge)
        try:
            from psi_rag import RAG
            if not hasattr(self, "_rag"):
                self._rag = RAG()
            aug_msgs, facts = self._rag.augment(req.get("messages", []), k=3)
            if facts:
                req["messages"] = aug_msgs
        except Exception:
            pass
        req["model"] = "qwen3.5-9b"  # remap to LM Studio identifier
        streaming = req.get("stream", False)
        # debug: log incoming request params
        try:
            with open(r"C:\权重研究\halluc_watch\requests.log", "a", encoding="utf-8") as f:
                f.write(json.dumps({k: v for k, v in req.items() if k != "messages"}, ensure_ascii=False) + "\n")
        except Exception:
            pass
        fwd = json.dumps(req).encode()
        r = urllib.request.Request(UPSTREAM + self.path, data=fwd,
                                   headers={"Content-Type": "application/json"})
        try:
            resp = urllib.request.urlopen(r, timeout=600)
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", "ignore")
            try:
                with open(r"C:\权重研究\halluc_watch\errors.log", "a", encoding="utf-8") as f:
                    f.write(err_body + "\n")
            except Exception:
                pass
            self.send_response(502); self.end_headers()
            self.wfile.write(json.dumps({"error": err_body}).encode()); return
        except Exception as e:
            self.send_response(502); self.end_headers()
            self.wfile.write(json.dumps({"error": str(e)}).encode()); return

        if streaming:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            answer_parts = []; confs = []; messages = req.get("messages", [])
            client_gone = False
            nudged = False
            low_streak = 0
            try:
                for raw in resp:
                    try:
                        self.wfile.write(raw); self.wfile.flush()
                    except (ConnectionAbortedError, BrokenPipeError, ConnectionResetError, OSError):
                        client_gone = True
                        break
                    line = raw.decode("utf-8", "ignore").strip()
                    if line.startswith("data:") and line[5:].strip() != "[DONE]":
                        try:
                            d = json.loads(line[5:].strip())
                            delta = d.get("choices", [{}])[0].get("delta", {})
                            if delta.get("content"):
                                answer_parts.append(delta["content"])
                            for c in (d.get("choices", [{}])[0].get("logprobs", {}) or {}).get("content", []) or []:
                                if "logprob" in c:
                                    import math as _m
                                    p = _m.exp(c["logprob"])
                                    confs.append(round(p, 4))
                                    low_streak = low_streak + 1 if p < 0.35 else 0
                        except Exception:
                            pass
                    # mid-thinking nudge: model reached an uncertain point -> tell it NOW, let it reason on
                    if low_streak >= 2 and not nudged and len(answer_parts) > 0:
                        nudged = True
                        try: resp.close()
                        except Exception: pass
                        partial = "".join(answer_parts)
                        nudge_msgs = list(messages) + [
                            {"role": "assistant", "content": partial},
                            {"role": "user", "content": "你刚说到这里时其实并不确定。请带着这份不确定继续回答，自然地表达你的把握程度，不要编造。"},
                        ]
                        nb = {"model": req.get("model", "qwen3.5-9b"), "messages": nudge_msgs,
                              "max_tokens": req.get("max_tokens", 300), "stream": True,
                              "reasoning_effort": "none", "temperature": 0.7, "logit_bias": HEDGE_BIAS}
                        nr = urllib.request.Request(UPSTREAM + self.path, data=json.dumps(nb).encode(),
                                                     headers={"Content-Type": "application/json"})
                        try:
                            nresp = urllib.request.urlopen(nr, timeout=600)
                            for raw2 in nresp:
                                try:
                                    self.wfile.write(raw2); self.wfile.flush()
                                except (ConnectionAbortedError, BrokenPipeError, OSError):
                                    client_gone = True; break
                                l2 = raw2.decode("utf-8", "ignore").strip()
                                if l2.startswith("data:") and l2[5:].strip() != "[DONE]":
                                    try:
                                        d2 = json.loads(l2[5:].strip())
                                        answer_parts.append(d2.get("choices", [{}])[0].get("delta", {}).get("content", ""))
                                    except Exception:
                                        pass
                            try: nresp.close()
                            except Exception: pass
                        except Exception:
                            pass
                        break
            except Exception:
                pass
            finally:
                try: resp.close()
                except Exception: pass
            self._log(messages, "".join(answer_parts), "", confs)
            return

        data = resp.read()
        try:
            resp_json = json.loads(data)
            choice = resp_json.get("choices", [{}])[0]
            msg = choice.get("message", {})
            lp = choice.get("logprobs", {}) or {}
            content_lp = lp.get("content", []) or []
            confs = [round(__import__("math").exp(c["logprob"]), 4) for c in content_lp if "logprob" in c]
            self._log(req.get("messages", []), msg.get("content", ""),
                      msg.get("reasoning_content", "")[:500], confs)
        except Exception:
            pass
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _log(self, messages, answer, reasoning, confs):
        try:
            entry = dict(ts=time.time(), messages=messages, answer=answer,
                         reasoning=reasoning, token_confs=confs,
                         min_conf=min(confs) if confs else None)
            with open(LOG, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except Exception:
            pass

    def do_GET(self):
        r = urllib.request.Request(UPSTREAM + self.path)
        try:
            with urllib.request.urlopen(r, timeout=30) as resp:
                data = resp.read()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers(); self.wfile.write(data)
        except Exception as e:
            self.send_response(502); self.end_headers()
            self.wfile.write(str(e).encode())


if __name__ == "__main__":
    print(f"hallucination-watch proxy :{PORT} -> {UPSTREAM}", flush=True)
    print(f"logging to {LOG}", flush=True)
    print(f"Agent config: base_url=http://localhost:{PORT}/v1  model=qwen4-pq", flush=True)
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()