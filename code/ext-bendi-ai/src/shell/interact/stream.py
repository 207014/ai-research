# -*- coding: utf-8 -*-
"""流式输出驱动（T58）：把 generate_stream 事件按序喂给 sink，返回终局结果。
传输无关（收 chunk 字典），可单测；UI 只需提供一个写 sink。
"""


def render_stream(gen, sink):
    """sink(text_piece) 逐块调用；返回最后的 GenerationResult（或 None）。"""
    final = None
    for ev in gen or []:
        if not isinstance(ev, dict):
            continue
        piece = ev.get("delta_text") or ""
        if piece:
            sink(piece)
        if ev.get("done") and ev.get("result") is not None:
            final = ev["result"]
    return final
