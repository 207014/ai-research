# Brain3 统一计划执行规格（A9/A10/A11/A12/A13/A14/A15/A16/A17）

本文件是给子代理的**唯一执行规格**。未写到的行为必须回报 Lead，禁止自行猜测或新增语义。
当前阶段：**禁止启动任何训练**。只允许改代码、加测试、跑单元测试和静态检查。

## 0. 全局硬约束

1. 一个模型 F、一个 checkpoint、一条真实状态时间线；不得引入第二模型、第二答案网络、旁路规则替模型作答。
2. 禁止 feature flag / 兼容分支 / 新旧双路径；改动直接落到唯一实现。
3. 不得删除或放宽已有测试来“通过”；新增测试不得用 `if x is None: return` 跳过核心断言。
4. 每批改动后必须：
   - `cd D:\贝叶斯大脑`
   - `python -m pytest tests -q`
   - `python -B -m brain3.architecture_guard --seal`
   - `git add -A && git commit`
   任何失败必须回报 Lead，不得自行绕过。
5. 不允许在未获 Lead 确认时启动训练、加载 6GB 模型做真实前向、或修改云端。
6. 所有修改必须写清楚“为什么”，commit message 要能让 reviewer 直接对应到 A 编号。

## 1. A9：原序事件消费（不允许 prefill 提前写入）

### 1.1 数据结构
在 `brain3/reasoning_training.py` 新增：

```python
@dataclass(frozen=True)
class MemoryEvent:
    event_id: str
    role: str            # "user" | "assistant" | "tool"
    content: str
    session_id: str
    observed_time: str   # 原样，禁止补当前时间；缺失用 ""
    train_target: bool   # 仅 assistant 有意义
```

```python
def memory_event_stream(row: dict) -> list[MemoryEvent]:
    """Returns the row's events in their original order.
    Rules:
    - never reorder events;
    - never move an unmatched user event earlier;
    - event fields map 1:1 from row["events"];
    - sessions keep their original session_id;
    - empty content is an error (raise ValueError with sample id).
    """
```

### 1.2 Runtime API（`brain3/continuous.py`）
新增三个方法，签名必须完全一致：

```python
def observe_event(self, role: str, content: str, *,
                  session_id: str, observed_time: str = "",
                  remember_fact: bool = False) -> None:
    """Observe one non-assistant event and advance the SAME state.
    - builds ids through self._dialogue_event_ids(role, content, session_id, observed_time)
    - calls self._observe_ids(ids)
    - stores (ids, role, content, session_id) as self._last_observed
    - if role == "user" and remember_fact: self.remember_turn(content, session_id=..., observed_time=...)
    - if role == "tool": no fact write
    """

def learn_response(self, assistant_text: str, *,
                   session_id: str, observed_time: str = "") -> TurnResult:
    """Teacher-forced response to the last observed user/tool event.
    - requires self._last_observed exists and its role in {"user","tool"}
    - recall query = last observed content
    - forward = self._turn_forward(last_observed_ids, assistant_text, recalled)
    - loss = CE(logits, target) (no extra copy/stop hacks here; stop handled in learn_turn? see A1)
    - adopt output; return TurnResult; DO NOT re-observe the user event
    """

def observe_assistant(self, content: str, *,
                      session_id: str, observed_time: str = "") -> None:
    """Advance state with an already-spoken/other assistant event, no loss."""
```

`reset_thought()` must clear `_last_observed`.

### 1.3 Trainer memory branch 改造
`brain3/reasoning_training.py` 的 memory 分支改为：

1. `events = memory_event_stream(row)`；
2. 创建**空** `PersistentMemoryStore`（禁止 prefill）；
3. `runtime.reset_thought(); runtime.bind_memory(store, partition="memory_stream")`；
4. 按 events 顺序逐个消费：
   - `user`: `runtime.observe_event("user", ...)` 后 `remember_fact=True`（事实在被观察后才可读）；
   - `tool`: `runtime.observe_event("tool", ..., remember_fact=False)`；
   - `assistant` 且 `train_target=True`: `result = runtime.learn_response(...)`，把 `result.loss` 累积；
   - `assistant` 且 `train_target=False`: `runtime.observe_assistant(...)`；
5. 不生成问答对，不 reorder，不 prefill。
6. 保持 TBPTT 边界由 A10 定义（当前先用 `window` 个**有 loss 的 turn** 作为边界，但必须在 commit message 标注这是临时 credit 边界，A10 完成后替换）。

### 1.4 A9 测试（必须新增）
在 `tests/test_reasoning_training.py` 或新文件：
- `test_memory_event_stream_preserves_original_order_and_sessions`：构造含 user/user/assistant/tool 的行，断言顺序、session、role、train_target 全保留；
- `test_future_event_is_not_visible_before_observation`：两个 runtime：A 先 observe 事实1 后问；B 只 observe 事实1 之前就问；断言 recall 结果不同/未来事实不在 B 的召回；
- `test_unpaired_user_and_tool_events_advance_state`：无 loss 事件后 `ticks_done` 增加、session 不变；
- `test_learn_response_uses_last_observed_event`：同一 assistant 文本在不同前置 user 下的 loss/recalled evidence 不同。

## 2. A10：按依赖声明信用区间

### 2.1 定义
新增训练行可选字段 `credit_spans: list[dict]`，每个 span：

```python
{"start_event_id": str, "target_event_id": str}
```

若数据没有该字段，**不得猜测业务依赖**：使用整条 row 作为 span，并在日志里记录 `credit_span_source="row_default"`。

### 2.2 执行语义
- span 起点之前：状态作为常量（detach）进入；
- span 内：参数固定（不 optimizer.step），连续图保留；
- span 结束：对 span 内累积 loss 反向一次，clip，`optimizer.step()`，然后 detach 边界状态；
- 重叠 span 合并；不同 span 不能共享 optimizer step 后的旧图；
- 使用 activation checkpoint/recompute 降低激活显存；重算函数内**不得写 SQLite、不得推进 event clock**，只做纯张量前向；
- 若最大 span 在目标硬件放不下，必须回报 Lead 具体长度与显存不足，禁止静默改小 window。

### 2.3 测试
- 构造 A→B→C 事件，声明 span A..C；断言 B 的 loss 对 A 状态存在非零梯度路径；span 外状态无梯度；
- 重算一致性：开启与关闭 checkpoint 的 loss/grad 在 `1e-4` 内一致（CPU tiny 模型）；
- 断言重算不会重复写 memory（store 写入次数不变）。

## 3. A11：逐 tick 真实状态提交（实体主路径）

### 3.1 定义
实体主路径（训练和生成）必须：
- 每生成/预测一个 token，执行一次真实 F 状态转移；
- 下一个 token 的预测使用**刚刚提交后的状态**，不是轮初状态；
- 已提交状态不得在说完后回退到轮初、再用完整回复重算一条替代轨迹；
- EOS 结束发声但保留 `state/history_mean/query`。

### 3.2 实现要求
在 `Brain3BlockLM` 新增唯一方法：

```python
def token_step(self, state: torch.Tensor, history_mean: torch.Tensor,
               query: torch.Tensor, token_ids: torch.Tensor) -> tuple[...]:
    """One real F transition for one spoken token.
    Must reuse the SAME encoder/cognitive_step/self_readout as reasoning_logits.
    Returns (next_state, next_history_mean, next_query, logits_at_next_token).
    Shapes: state/history_mean/query [B,D] or [B,1,D]; token_ids [B,1].
    """
```

`Runtime.say_turn` 与训练路径统一调用它：
- 生成：对每个候选 token，先 `token_step` 得到 logits，再采样/argmax；实际 token 立即作为下一步输入（不允许 cache 轮初 thought）。
- 训练：逐 token teacher forcing：给定前一个 token 后提交状态，再预测当前 token；loss 为逐 token CE 之和；禁止并行 anchor 作为实体主路径。
- 允许原 parallel-anchor 路径只用于独立语言回放；不得在实体路径调用。

### 3.3 测试
- 固定 token 历史下，训练分步与生成的分步 logits 在 `1e-5` 内一致；
- 同一 token 序列：并行 anchor 路径与 `token_step` 路径对同一位置 logits 差异必须记录（允许数值差但必须一致语义，测试断言在容差内）；
- EOS 后 state/query/history 不变；
- 断言若把第二步输入换成错误 token，第三步状态确实不同（真实提交）。

## 4. A12：绝对状态/驱动幅度约束

- `BlockLMConfig` 新增 `state_radius: float = 64.0` 与 `drive_radius: float = 64.0`（具体初值由 Lead 确认；不得随意改）。
- 每个 tick 后：`state = x * min(1, R/(||x||+eps))`，`drive`（liquid/plastic/expansion 的输入合成）同样投影到 `drive_radius`。
- `content` 不做隐式相对归一，必须记录其范数；若 content 超过硬上限 `content_radius`，该 tick 明确报错/记录并停止该更新，不得静默。
- `history_mean` 满足 `h'=βh+(1-β)s'`，β 为 config 字段 `history_decay=0.9`，保存到模型配置。
- 保存/恢复时验证 state 在半径内。

测试：投影后范数 ≤ R；超界 content 触发明确错误；β 保存恢复一致。

## 5. A13/A14/A15：optimizer 所有者、真实计数、完整恢复

### 5.1 A13
- 从 `Brain3Runtime` 移除所有 `optimizer.step/zero_grad/clip`；runtime 只返回按目标分类的 loss sums 与 counts。
- 训练器是唯一 optimizer 所有者：每个真实 update 先 `zero_grad`，累积 dialogue/evidence/copy/stop/language 的归一 loss，统一 clip 一次，`step` 一次，只有成功 step 后 `global_update += 1`。
- 每个 loss 用本项有效目标数归一；日志记录每项 sum/count/mean 和真实 update。

### 5.2 A14
- autocast 必须包住真实 replay forward/backward，不是只包住计数；
- 计数只在真实成功 step 后增加；任何分支（memory/replay/reward）一致。

### 5.3 A15
- checkpoint 保存：`global_update`、真实 tokenizer token 数、memory_cursor、行顺序/RNG 状态（python/numpy/torch cpu/cuda）、credit span 边界、live state、memory identity/version、`recovery_mode`（fresh_optimizer / exact_resume）、`inherited_weight_digest`；
- 保存用临时文件+校验+原子替换；失败不得继续评估旧文件；
- `restore` 按这些字段恢复；不一致要明确报错。

测试：
- 真实 update 计数等于优化器 step 次数（含 AMP skip 不增加）；
- 保存/恢复后下一 batch/loss/RNG 一致（tiny 模型）；
- 保存失败（mock torch.save 抛错）后训练器退出，不评估。

## 6. A16/A17：评分与验收

### 6.1 A16
- `tools/run_entity_eval.py` 改为结构化评分，不再任取子串：
  - 单值：完整数值+单位；拒绝旧值、多个冲突值、否定答案；
  - 范围：完整上下界；任一端点不算正确；
  - 清单：完整集合；部分清单不算正确；
  - 日期时间：日期和时刻都要；单独 "16" 不算；
  - 复读/超长单独诊断，不替代事实判定；
- probe 前保存**同一** runtime+store version 的克隆，normal/memory-off/wrong-memory/fresh-state 都从同一起点派生；问题/回答写入不得污染其他条件；
- 删除“六题后复制状态再逐题重置”的实现。

### 6.2 A17
- 六题只作开发诊断；新增独立冻结验收集（用户未提供前不得伪造数据；实现加载接口并标记 `holdout_missing`）；
- 历史 4/6 只能按旧规则标注；不得再用六题选 checkpoint。

测试：用旧假阳性样本（"1500 到 18500"、部分清单、否定）断言判错；同一 probe 前状态四条件一致性。

## 7. 交付要求

每个子代理完成时提交：
- 改动文件与 diff 摘要；
- 测试命令与结果（必须真实运行）；
- 未完成/无法确定项清单（必须明确写“未实现”，不得说“基本完成”）；
- commit hash。

## 8. 执行裁定（2026-10-26 01:20，Lead）

1. **并发所有权**：同一时间只允许一个核心实现代理写 `brain3/block_lm.py`、`brain3/continuous.py`、`tests/test_runtime_loop.py`。第二个核心代理已停止写入；评测代理只允许写 `tools/run_entity_eval.py`、`tools/eval_structured.py`、`tests/test_entity_eval.py`。所有代理禁止 `git add -A` / `git commit -a`，必须路径级暂存。
2. **A11 token_step 签名缺口裁定**：
   - 位置参数严格保持 `token_step(state, history_mean, query, token_ids)`；
   - 只追加 keyword-only 可选参数 `context_ids=None, memory=None`；
   - 默认值不是等价实体路径，docstring 必须写明；
   - 实体主路径必须始终传 `context_ids` 与 `memory`，Runtime 用私有 `_entity_token_step` 强制；
   - 只有传入二者时，才允许做逐 token 与并行 anchor 的 logits 容差对比；
   - commit message 与最终报告必须写明这是规格签名缺口下的最小实现选择。
3. **A11/A12 完成后**：核心代理继续 A13/A14/A15；评测代理继续 A16/A17；Lead 在两边提交后做集成审查。
4. **训练禁令**：A1–A18 全部实现、准入检查通过前，禁止启动任何训练；当前 2400 步训练保持暂停。
