# -*- coding: utf-8 -*-
"""API Brain（D9 第二实现）：OpenAI 兼容 POST（/chat/completions）。
 endpoint/鉴权/默认头全部走 manifest.extra（brains.yaml 明文可审）；key 只读环境变量，从不落盘。
"""
import json
import os
import time
import urllib.error
import urllib.request
import uuid

from brain import Brain, BrainUnavailableError, GenerationResult

TEACHER_MAX_TOKENS = 4096  # 输出硬顶（teach 长 prompt 下思考约 2K；真正的预算门是"仅 FAILED 调用"）


def _headers(manifest):
    h = {"Content-Type": "application/json"}
    try:
        extra = manifest.extra or {}
    except Exception:
        extra = {}
    env = extra.get("api_key_env") or ""
    key = os.environ.get(env, "") if env else ""
    if not key:
        raise BrainUnavailableError("缺 API key（环境变量 %s 为空，拒跑）" % (env or "?"))
    h["Authorization"] = "Bearer " + key
    for k, v in (extra.get("http_headers") or {}).items():
        h[str(k)] = str(v)
    if "User-Agent" not in {k.lower() for k in h} and "user-agent" not in {k.lower() for k in h}:
        h["User-Agent"] = extra.get("user_agent", "bendiAI-teach/1.0")  # 无 UA 即 403（Cloudflare 认客户端，实测）
    if "x-opencode-session" not in {k.lower() for k in h}:
        h["x-opencode-session"] = extra.get("session_id") or ("bendiAI-" + uuid.uuid4().hex[:12])
    return h


class ApiBrain(Brain):
    """唯一名字（铁律 5）。"""

    def __init__(self, manifest, timeout=180):
        super().__init__(manifest)
        self.timeout = timeout

    def _url(self):
        base = (self.manifest.endpoint or "").rstrip("/")
        return base + "/chat/completions"

    def alive(self):
        try:
            _headers(self.manifest)
        except BrainUnavailableError:
            return False
        return True

    def _body(self, request, stream):
        try:
            extra = self.manifest.extra or {}
        except Exception:
            extra = {}
        sampling = extra.get("sampling_recommended") or {}
        want = request.params.get("max_tokens", sampling.get("max_tokens", TEACHER_MAX_TOKENS))
        try:
            want = int(want)
        except Exception:
            want = TEACHER_MAX_TOKENS
        max_tokens = max(1, min(want, TEACHER_MAX_TOKENS))
        body = {"model": extra.get("api_model", self.manifest.name),
                "messages": request.messages,
                "max_tokens": max_tokens,
                "temperature": request.params.get("temperature", sampling.get("temperature", 0.0)),
                "stream": bool(stream)}
        tools = request.tools or request.params.get("tools")
        if tools:
            body["tools"] = tools
            body["tool_choice"] = request.params.get("tool_choice", "auto")
        eff = request.params.get("reasoning_effort", sampling.get("reasoning_effort"))
        if eff:
            body["reasoning"] = {"effort": eff}  # 低档思考：短任务只取答案
        return body

    def _open(self, body):
        data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(self._url(), data=data, headers=_headers(self.manifest))
        return urllib.request.urlopen(req, timeout=self.timeout)

    def generate(self, request):
        if self._cancelled:
            raise BrainUnavailableError("已取消")
        self._cancelled = False
        body = self._body(request, False)
        t0 = time.time()
        try:
            with self._open(body) as r:
                ans = json.loads(r.read().decode("utf-8", errors="ignore"))
        except urllib.error.HTTPError as e:
            raise BrainUnavailableError("HTTP %s" % e.code)
        except BrainUnavailableError:
            raise
        except Exception as e:
            raise BrainUnavailableError("连接失败: %s" % str(e)[:200])
        ms = (time.time() - t0) * 1000.0
        try:
            ch = (ans.get("choices") or [{}])[0]
            msg = ch.get("message") or {}
            return GenerationResult(
                text=msg.get("content") or "", finish_reason=ch.get("finish_reason"),
                usage_tokens=ans.get("usage"), latency_ms=ms,
                tool_calls=msg.get("tool_calls") or None,
                reasoning=msg.get("reasoning_content") or msg.get("reasoning"))
        except Exception as e:
            raise BrainUnavailableError("结果组装失败: %s" % str(e)[:200])

    def generate_stream(self, request):
        """SSE 逐字流（与 LlamaCppBrain 同形：yield {delta_text, done, result}）。"""
        if self._cancelled:
            raise BrainUnavailableError("已取消")
        self._cancelled = False
        body = self._body(request, True)
        parts = []
        usage = None
        finish = None
        try:
            resp = self._open(body)
        except urllib.error.HTTPError as e:
            raise BrainUnavailableError("HTTP %s" % e.code)
        except BrainUnavailableError:
            raise
        except Exception as e:
            raise BrainUnavailableError("连接失败: %s" % str(e)[:200])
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
            if o.get("usage"):
                usage = o["usage"]
            ch = (o.get("choices") or [{}])[0]
            if ch.get("finish_reason"):
                finish = ch.get("finish_reason")
            d = ch.get("delta") or {}
            t = d.get("content")
            if t:
                parts.append(t)
                yield {"delta_text": t, "done": False, "result": None}
        yield {"delta_text": "", "done": True,
               "result": GenerationResult(text="".join(parts), finish_reason=finish, usage_tokens=usage)}
