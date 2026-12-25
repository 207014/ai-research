# -*- coding: utf-8 -*-
"""强模型取用（唯一实现）：供记忆提炼等后台任务调用 API 模型。

只做三件事：读 key（环境变量或凭据文件）、设代理、构造 ApiBrain。
不打印 key，不落日志。
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (os.path.join(ROOT, "src", "adapter"),):
    if _p not in sys.path:
        sys.path.insert(0, _p)

CRED_FILE = os.environ.get("BENDIAI_CRED_FILE", "C:/Users/<user>/.dsh/.credentials.yaml")
PROXY = os.environ.get("BENDIAI_HTTPS_PROXY", "http://127.0.0.1:12450")
BRAIN_NAME = os.environ.get("BENDIAI_STRONG_BRAIN", "deepseek-teacher")


def resolve_key(env_name):
    """从环境变量或本机凭据文件取 key（只写进进程环境，绝不落日志）。"""
    if not env_name:
        return False
    if os.environ.get(env_name):
        return True
    try:
        with open(CRED_FILE, encoding="utf-8") as f:
            txt = f.read()
        m = re.search(r"^\s*" + re.escape(env_name) + r":\s*(.+?)\s*$", txt, re.M)
        if m:
            v = m.group(1).strip().strip('"').strip("'")
            if v:
                os.environ[env_name] = v
                return True
    except Exception:
        pass
    return False


def make_strong_brain(name=None):
    """返回可用的强模型 brain；缺 key/网络时返回 None。"""
    os.environ.setdefault("HTTPS_PROXY", PROXY)
    os.environ.setdefault("https_proxy", PROXY)
    try:
        import manifest as MANIFEST
        from brain_api import ApiBrain
        reg, _ = MANIFEST.load_registry(os.path.join(ROOT, "config", "brains.yaml"))
        man = reg[name or BRAIN_NAME]
        if resolve_key((man.extra or {}).get("api_key_env") or ""):
            b = ApiBrain(man)
            if b.alive():
                return b
    except Exception:
        pass
    return None
