# -*- coding: utf-8 -*-
"""llama-server OpenAI 兼容实现（D9 当前唯一实现）。
覆盖：普通生成 / 流式 / 工具调用解析 / 中断（关连接）/ 存活探测。
"""
import json
import time
import urllib.request
import urllib.error

from brain import Brain, BrainUnavailableError, GenerationResult

_OPENAI_PARAMS = ("temperature", "top_p", "top_k", "min_p", "max_tokens",
                  "repeat_penalty", "stop", "seed", "presence_penalty",
                  "frequency_penalty")


def _base_of(endpoint):
    ep = (endpoint or "").rstrip("/")
    if ep.endswith("/v1"):
        return ep
    return ep + "/v1"


def parse_output(message, structured=True):
    """D9 §3 输出解析。非结构化 Brain（V6-4）只信文本，tool_calls 丢弃。"""
    if not isinstance(message, dict):
        return "", None, None
    text = message.get("content") or ""
    reasoning = message.get("reasoning_content")
    if not structured:
        return text, None, reasoning
    tc = message.get("tool_calls")
    calls = None
    if tc:
        calls = []
        for c in tc:
            fn = (c.get("function") or {}) if isinstance(c, dict) else {}
            calls.append({"id": c.get("id") if isinstance(c, dict) else None,
                          "name": fn.get("name"),
                          "arguments": fn.get("arguments")})
    return text, calls, reasoning


class LlamaCppBrain(Brain):
    def __init__(self, manifest, timeout=300):
        super().__init__(manifest)
        self.timeout = timeout
        self._active = None

    def _headers(self):
        key = ""
        try:
            key = (self.manifest.extra or {}).get("api_key", "")
        except Exception:
            key = ""
        return {"Content-Type": "application/json",
                "Authorization": "Bearer " + (key or "sk-local")}

    def _payload(self, request, stream):
        extra = {}
        try:
            extra = self.manifest.extra or {}
        except Exception:
            pass
        sampling = extra.get("sampling_recommended") or {}
        body = {"model": self.manifest.name,
                "messages": request.messages,
                "stream": bool(stream)}
        for k in _OPENAI_PARAMS:
            if k in request.params:
                body[k] = request.params[k]
            elif k in sampling:
                body[k] = sampling[k]
        if request.tools:
            body["tools"] = request.tools
        tmpl = dict(request.params.get("chat_template_kwargs") or {})
        if "enable_thinking" not in tmpl and "enable_thinking" in sampling:
            tmpl["enable_thinking"] = sampling["enable_thinking"]
        if tmpl:
            body["chat_template_kwargs"] = tmpl
        return body

    def _post(self, path, payload, stream=False):
        url = _base_of(self.manifest.endpoint) + path
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers=self._headers())
        t0 = time.time()
        try:
            resp = urllib.request.urlopen(req, timeout=self.timeout)
        except urllib.error.HTTPError as e:
            raise BrainUnavailableError("HTTP %s" % e.code)
        except Exception as e:
            raise BrainUnavailableError("连接失败: %s" % str(e)[:200])
        ms = (time.time() - t0) * 1000.0
        if stream:
            self._active = resp
            return resp, ms
        try:
            with resp:
                self._active = None
                body = json.loads(resp.read().decode("utf-8", errors="ignore"))
            return body, ms
        except Exception as e:
            raise BrainUnavailableError("响应解析失败: %s" % str(e)[:200])

    def generate(self, request):
        if self._cancelled:
            raise BrainUnavailableError("已取消")
        self._cancelled = False
        body, ms = self._post("/chat/completions", self._payload(request, False))
        try:
            ch = (body.get("choices") or [{}])[0]
            msg = ch.get("message") or {}
            text, calls, reasoning = parse_output(msg, self.manifest.structured_output)
            return GenerationResult(
                text=text, finish_reason=ch.get("finish_reason"),
                usage_tokens=body.get("usage"), latency_ms=ms,
                tool_calls=calls, reasoning=reasoning)
        except BrainUnavailableError:
            raise
        except Exception as e:
            raise BrainUnavailableError("结果组装失败: %s" % str(e)[:200])

    def generate_stream(self, request):
        if self._cancelled:
            raise BrainUnavailableError("已取消")
        self._cancelled = False
        resp, _ms = self._post("/chat/completions", self._payload(request, True), stream=True)
        text_parts = []
        reasoning_parts = []
        calls = {}
        finish = None
        try:
            for raw in resp:
                if self._cancelled:
                    break
                line = raw.decode("utf-8", errors="ignore").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    o = json.loads(data)
                except Exception:
                    continue
                ch = (o.get("choices") or [{}])[0]
                if ch.get("finish_reason"):
                    finish = ch.get("finish_reason")
                d = ch.get("delta") or {}
                if d.get("content"):
                    text_parts.append(d["content"])
                    yield {"delta_text": d["content"], "done": False, "result": None}
                if d.get("reasoning_content"):
                    reasoning_parts.append(d["reasoning_content"])
                for tc in d.get("tool_calls") or []:
                    idx = tc.get("index", 0)
                    slot = calls.setdefault(idx, {"id": tc.get("id"), "name": None, "arguments": ""})
                    fn = tc.get("function") or {}
                    if fn.get("name") and not slot["name"]:
                        slot["name"] = fn["name"]
                    if fn.get("arguments"):
                        slot["arguments"] += fn["arguments"]
        finally:
            try:
                resp.close()
            except Exception:
                pass
            self._active = None
        ordered = [calls[k] for k in sorted(calls)]
        res = GenerationResult(text="".join(text_parts), finish_reason=finish,
                               reasoning="".join(reasoning_parts) or None,
                               tool_calls=ordered or None)
        yield {"delta_text": "", "done": True, "result": res}

    def interrupt(self):
        super().interrupt()
        cur, self._active = self._active, None
        if cur is not None:
            try:
                cur.close()
            except Exception:
                pass

    def alive(self):
        try:
            req = urllib.request.Request(
                _base_of(self.manifest.endpoint) + "/models",
                headers=self._headers())
            with urllib.request.urlopen(req, timeout=5) as r:
                return r.status == 200
        except Exception:
            return False
