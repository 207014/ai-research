"""CNO Runtime B0。

B0 只证明两个命题：进程被强制终止后可以恢复到正确状态；最新状态被破坏后
主体自己能检测、回滚到最近有效状态并继续运行。

模块分工：

- `protocol`   格式与不变量（canonical JSON、状态/事件校验、纯转移函数、退出码）
- `checkpoint` 3 slot 轮换、meta 校验、原子提交、扫描选择、主体事件日志
- `organism`   主体：扫描恢复、静默重放、先输出后提交、fail-closed
- `runner`     测试器：造输入、启停进程、注入损坏、比较结果、生成 receipt

方案书见 `docs/B0方案书.md`；实现确定的细节见 `docs/实现注记.md`。
"""

__all__ = ["protocol", "checkpoint", "organism", "runner"]
