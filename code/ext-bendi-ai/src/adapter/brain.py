# -*- coding: utf-8 -*-
"""Brain 接口（D9 §2 唯一定义）：模型可替换的抽象边界，外壳只依赖它。"""
from abc import ABC, abstractmethod


class BrainUnavailableError(Exception):
    """全部降级用尽（D9 §5 第3步）：外壳挂起生成，由调用方记 UNRESOLVED。"""

    def __init__(self, message, trail=None):
        super().__init__(message)
        self.trail = list(trail or [])


class PromptRequest:
    """已组装好的统一请求（D9 §2/§3）。"""

    def __init__(self, messages, tools=None, params=None, stream=False):
        self.messages = list(messages or [])
        self.tools = tools
        self.params = dict(params or {})
        self.stream = bool(stream)


class GenerationResult:
    """生成结果（D9 §2 + S12-v1 扩展字段：tool_calls/reasoning 服务 D9 §3 输出解析）。"""

    def __init__(self, text="", finish_reason=None, usage_tokens=None,
                 latency_ms=None, tool_calls=None, reasoning=None):
        self.text = text or ""
        self.finish_reason = finish_reason
        self.usage_tokens = usage_tokens
        self.latency_ms = latency_ms
        self.tool_calls = tool_calls
        self.reasoning = reasoning


class Brain(ABC):
    """唯一名字，不说 model/engine/backend。"""

    def __init__(self, manifest):
        self.manifest = manifest
        self._cancelled = False

    @abstractmethod
    def generate(self, request):
        raise NotImplementedError

    def generate_stream(self, request):
        """T58 默认实现：整包当一块。流式 Brain 覆盖它。"""
        res = self.generate(request)
        yield {"delta_text": res.text, "done": True, "result": res}

    def interrupt(self):
        self._cancelled = True

    @abstractmethod
    def alive(self):
        raise NotImplementedError
