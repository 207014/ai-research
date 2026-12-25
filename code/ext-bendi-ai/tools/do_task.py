# -*- coding: utf-8 -*-
"""主循环 CLI：一条命令进，**已验证**的答案出。

用法:
  python tools/do_task.py "任务描述" [--verify-cmd "python {code_file}"] [--memory L3.db]
                            [--lang py|js] [--max-rounds 3] [--brain qwen3-4b-local]

判决口径（S8）：VERIFIED=过闸；FAILED=过闸但错；UNRESOLVED=无闸/非代码/证据不足。
无验证命令时一律 UNRESOLVED（不认成功）。
"""
import argparse
import json
import os
import sys
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (os.path.join(ROOT, "src"), os.path.join(ROOT, "src", "adapter"),
          os.path.join(ROOT, "src", "shell"), os.path.join(ROOT, "src", "shell", "verify"),
          os.path.join(ROOT, "src", "shell", "memory"), os.path.join(ROOT, "tools")):
    if p not in sys.path:
        sys.path.insert(0, p)

import manifest as MANIFEST            # noqa: E402
from brain_llamacpp import LlamaCppBrain  # noqa: E402
from agent import TaskAgent, MAX_ROUNDS  # noqa: E402


def agent_default_rounds():
    """轮数唯一定义取处（agent.MAX_ROUNDS）。"""
    return MAX_ROUNDS

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task")
    ap.add_argument("--verify-cmd", default="", help="验证命令，{code_file} 会被替换为候选代码文件")
    ap.add_argument("--memory", default="", help="L3 记忆库路径（sqlite）")
    ap.add_argument("--l2", default="", help="L2 图式库路径（不给＝不注入图式）")
    ap.add_argument("--teacher", default="", help="教师 Brain 名（仅终局 FAILED 时调一次写教训；默认关闭）")
    ap.add_argument("--teacher-force", action="store_true", help="旁路教师熔断（logged，慎用）")
    ap.add_argument("--think-fallback", action="store_true", help="耗尽加一轮开思考（默认关）")
    ap.add_argument("--rules", default="", help="任务军规（逗号分隔，见 agent.parse_rules；不传＝行为不变）")
    ap.add_argument("--auto-induce", action="store_true", help="生产库新增 lesson 达阈值自动跑归纳")
    ap.add_argument("--induce-every", type=int, default=3, help="触发归纳所需新增 lesson 数")
    ap.add_argument("--ledger", default="", help="账本路径（默认与记忆同目录 verify.db）")
    ap.add_argument("--lang", default="py", choices=["py", "js"])
    ap.add_argument("--max-rounds", type=int, default=None,
                    help="默认取 agent.MAX_ROUNDS（唯一定义处）")
    ap.add_argument("--brain", default=None)
    ap.add_argument("--hints", type=int, default=3)
    ap.add_argument("--out", default="", help="结果 json 落盘路径")
    args = ap.parse_args()

    registry, current = MANIFEST.load_registry(os.path.join(ROOT, "config", "brains.yaml"))
    name = args.brain or current
    m = registry[name]

    brain = LlamaCppBrain(m)
    if not brain.alive():
        print("brain 未运行（%s @ %s）。请先起服务，或用 src/engine/server.py start。" % (name, m.endpoint))
        return 2

    # 后缀只在 agent 建文件时决定一处（2026-10-02 修：CLI 也拼后缀导致 .py.py）
    suffix = ".py" if args.lang == "py" else ".js"
    checks = []
    if args.verify_cmd:
        cmd = args.verify_cmd
        if "{code_file}" not in cmd:
            cmd = cmd + " {code_file}"
        checks = [{"name": "verify", "argv": cmd.split()}]

    # 账本跟随记忆库（2026-10-03 修：原按目录推导，同目录两个库会共用一本账，审计串台）
    ledger = args.ledger or ((args.memory + ".verify.db") if args.memory else "")
    agent = TaskAgent(brain, memory_db=args.memory or None, db_path=ledger or None,
                      max_rounds=args.max_rounds or agent_default_rounds(),
                      schema_db=args.l2 or None,
                      think_fallback=args.think_fallback,
                      rules=args.rules,
                      verify_checks=checks, hints=args.hints,
                      code_suffix=suffix)
    res = agent.solve(args.task)
    if res.verdict == "FAILED" and args.teacher and args.memory:
        import teach as _TEACH
        if not args.teacher_force and _TEACH.fuse_tripped(args.memory):
            print("teach fuse 熔断：近 5 条教师教训零采用，停调（--teacher-force 可旁路）")
        else:
            import teach as _TEACH
            from brain_api import ApiBrain
            tbrain = ApiBrain(registry[args.teacher])
            if not tbrain.alive():
                print("teacher 不可用（缺 key），跳过")
            else:
                fid, usage = _TEACH.maybe_teach(args.task, res.code, res.evidence, tbrain,
                                                args.memory, args.teacher, ledger or None,
                                            src_task=res.task_id)
                print("teach: " + ("fact %s" % fid if fid else "empty lesson")
                  + " usage=" + json.dumps(usage, ensure_ascii=False))
    if args.auto_induce:
        import induce as _IND
        if not args.l2:
            print("auto-induce 需要 --l2，跳过")
            return 2
        from induce import _Brain as _BT
        ran, ires = _IND.maybe_auto_induce(args.memory or None, args.l2, _BT(brain), every=args.induce_every)
        print("induce: " + ("ran -> " + json.dumps(ires, ensure_ascii=False) if ran else "skipped (episodes < %d)" % args.induce_every))
    print(json.dumps(res.to_dict(), ensure_ascii=False, indent=2))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(res.to_dict(), f, ensure_ascii=False, indent=2)
    return 0 if res.verdict == "VERIFIED" else 1


if __name__ == "__main__":
    sys.exit(main())
