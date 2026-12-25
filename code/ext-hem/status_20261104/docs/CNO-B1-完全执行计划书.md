# CNO Runtime B1 完全执行计划书

版本：B1-plan-v1
日期：2026-11-02
项目根：D:\嵌合
前置提交：429348c（T1 预注册 revision 2；只有理论和协议，没有 G5 实现）
状态：施工计划，不是实现，不是实验结果。

---

## 0. 执行者只需要照这个顺序做

严格顺序：

~~~
确认 429348c 工作树干净
    -> 完成 G4.1 口径绑定（只改文档/manifest，不取数）
    -> G4.1 commit
    -> 实现 G5 D1-D6
    -> pytest 与 protocol-check
    -> 绑定实现文件 sha256 + commit
    -> 只跑 calibration/null/known-positive/trivial construct
    -> 独立复算 G6
    -> 生成 T1 receipt
    -> T1 通过后才进入 B1 最小能力闭环
~~~

禁止：

- 在 G4.1 之前写 G5 代码；
- 在实现文件 sha256 和 commit 绑定前取数；
- 为了让判据通过而改阈值、seed、任务、状态格式；
- 把 B0 的 replay 恢复当成 T1 的 state-only 连续性；
- 把 T1 仪器通过写成逆熵、连续思维、自进化或 通用智能。

本阶段只回答：

~~~
仪器能不能分辨动作相关学习？
仪器能不能排除预注册的平凡构造？
主体能不能不重放输入而保持连续状态？
~~~

---

## 1. 阶段边界

### G4.1：只收紧口径

G4.1 只固定：

1. 四个 arm 的精确枚举；
2. C4 唯一评估路径；
3. S、h、counterfactual 只给 evaluator；
4. D5 episode 是否重置；
5. D4/K1-K10 连续流方式；
6. C7 fallback 样本量；
7. 统计独立单位；
8. learner 初始状态、RNG、配置和代码绑定规则。

G4.1 不写世界实现、不跑 episode、不报能力。

### G5：实现仪器

只实现：

- D1 最小世界；
- D2 可识别性预检；
- D3 闭环预测/动作信息；
- D4 连续性 K1-K10；
- D5 null/known-positive 双边校准；
- D6 三类平凡构造回归。

不实现：

- 多主体；
- B2 共享主脑；
- 自复制；
- 突变；
- 自我改代码；
- M6；
- GPU；
- 人类评分；
- 语言模型；
- 通用智能。

### G6：独立复算

独立脚本不得导入主体判定模块。它要从原始轨迹和 manifest 重新计算：

- 指标；
- C1-C8；
- K1-K10；
- 三分支；
- receipt；
- 代码 sha256 和 commit 绑定。

### B1：最小能力闭环

T1 通过后才做：

~~~
同一个主体
    -> 接收训练经历
    -> 经历进入持久状态
    -> 未来行为改变
    -> 未见历史改善
    -> kill/resume 只从状态恢复
    -> 清空经验或冻结写入后性能下降
~~~

B1 仍不等于连续思维、逆熵、自进化或 通用智能。

---

## 2. 仓库安全规则

每次开始命令前：

~~~powershell
cd D:\嵌合
git status --porcelain=v1 --branch
git log --oneline -3
~~~

预期：

~~~text
## master
429348c ...
77937ab ...
~~~

如果工作树不干净：

1. 停止；
2. 不要 stash；
3. 不要覆盖；
4. 保存 git diff --stat 和 git diff --name-only；
5. 由 owner 决定恢复到 429348c。

本计划不修改：

~~~text
D:\智能涌现
D:\局部误差
D:\贝叶斯大脑
C:\AI
D:\知识库
~~~

T1 文件只放在：

~~~text
D:\嵌合\cno_runtime\t1\
D:\嵌合\tests\t1\
D:\嵌合\docs\
D:\嵌合\manifests\
D:\嵌合\receipts\
D:\嵌合\work\t1\
~~~

---

## 3. G4.1 必须写死的字段

当前 T1 的 world、阈值、seed 和理论不改。需要增加以下明确字段。若修改 manifest，必须改 revision、运行自洽检查、commit；没有新的 G4.1 commit 不准写 G5。

### 3.1 arm 枚举

~~~json
{
  "arm_ids": [
    "learning",
    "no_action",
    "random_action",
    "frozen_learning"
  ]
}
~~~

arms 对象里的 evaluation_set_note 是说明，不是第五个 arm。代码只能遍历 arm_ids。

### 3.2 C4 唯一评估路径

~~~json
{
  "evaluation_mode": "balanced_off_policy"
}
~~~

含义：

- learner 可以在线选动作；
- C4 评估使用固定、平衡的 (S,a) 表；
- 四个 arm 使用相同评估表；
- 评估表顺序和 sha256 写入 receipt；
- 本轮不采用“off-policy 或 nested no_action 二选一”。

### 3.3 hidden 字段可见性

~~~json
{
  "visibility": {
    "learner_input": ["o_t", "a_previous", "internal_state"],
    "evaluator_only": [
      "S_t",
      "h_t",
      "counterfactual_o",
      "correct_action",
      "world_arm"
    ],
    "forbidden_to_learner": [
      "S_t",
      "h_t",
      "counterfactual_o",
      "correct_action",
      "world_arm"
    ]
  }
}
~~~

实现必须断言 learner 输入中没有 S、h、正确动作、world_arm 和 counterfactual_o。

### 3.4 D5 独立 episode

~~~json
{
  "d5_episode_mode": {
    "reset_subject_each_episode": true,
    "reset_world_each_episode": true,
    "reset_rng_each_episode": true,
    "state_persistence_claim": false,
    "analysis_unit": "episode_pair"
  }
}
~~~

D5 只校准仪器，不证明连续思维。这样 5 seed × 2048 episode 可以按预注册的配对样本口径计算。

### 3.5 D4 连续流

~~~json
{
  "d4_continuity_mode": {
    "reset_subject_each_episode": false,
    "reset_world_each_episode": false,
    "input_stream_is_replayable": false,
    "input_log_visible_after_checkpoint": false,
    "analysis_unit": "seed_trajectory",
    "replay_event_count_required": 0,
    "input_reread_count_required": 0
  }
}
~~~

D4 不把连续主体的 2048 个 episode 当成 2048 个独立统计样本。

### 3.6 C7 固定 fallback

~~~json
{
  "c7_fallback": {
    "allowed": true,
    "max_retries": 1,
    "fallback_paired_pairs": 20480,
    "fallback_seed_count": 5,
    "fallback_episodes_per_seed_per_arm": 4096,
    "must_be_declared_before_data": true
  }
}
~~~

如果第一次 sd > 0.25：

- 只能按固定 fallback 重跑一次；
- 不能第三次重跑；
- 不能调阈值；
- 不能换 arm；
- 不能在两次结果中挑较好者。

### 3.7 learner 初始状态

提交以下文件：

~~~text
manifests/t1_learner_config.json
manifests/t1_learner_initial_state.json
~~~

两者必须 canonical JSON、带 SHA256、写入 implementation binding，并在任何数据前提交。不得预训练、不得隐藏查表、不得使用第三方模型。

### 3.8 G4.1 通过条件

全部满足才通过：

~~~text
arm_ids 明确
evaluation_mode 唯一
hidden 字段边界明确
D5 reset 口径明确
D4 state-only 口径明确
C7 fallback_n 固定
learner 初始状态可哈希
manifest revision 说明完整
git commit 成功
git status 干净
~~~

---

## 4. G5 目录结构

实现完成后必须是：

~~~text
D:\嵌合\
├─ cno_runtime\
│  ├─ protocol.py
│  ├─ checkpoint.py
│  ├─ organism.py
│  ├─ runner.py
│  └─ t1\
│     ├─ __init__.py
│     ├─ manifest.py
│     ├─ world.py
│     ├─ learner.py
│     ├─ arms.py
│     ├─ identifiability.py
│     ├─ negentropy.py
│     ├─ continuity.py
│     ├─ trivial_constructs.py
│     ├─ io.py
│     └─ hashes.py
├─ tests\
│  └─ t1\
│     ├─ test_manifest.py
│     ├─ test_world.py
│     ├─ test_identifiability.py
│     ├─ test_learner.py
│     ├─ test_continuity.py
│     ├─ test_trivial_constructs.py
│     └─ test_receipt.py
├─ docs\
│  ├─ G4.1口径修订.md
│  └─ CNO-B1-完全执行计划书.md
├─ manifests\
│  ├─ T1_manifest.json
│  ├─ t1_learner_config.json
│  ├─ t1_learner_initial_state.json
│  └─ t1_implementation_binding.json
├─ receipts\
│  └─ t1\
└─ work\
   └─ t1\
      ├─ calibration\
      ├─ continuity\
      ├─ trivial\
      └─ raw\
~~~

运行产物只能写 work/t1 和 receipts/t1。

---

## 5. D1 最小世界

文件：

~~~text
cno_runtime/t1/world.py
~~~

### 5.1 状态和动作

~~~text
S ∈ {0,1}
a ∈ {0,1}
o ∈ {0,1}
episode_length = 96
~~~

S 在 episode 内固定，episode 之间按固定 seed 重新采样。

### 5.2 null world

~~~text
P(o=1 | S,a) = 0.5
~~~

动作不影响观测。

### 5.3 known-positive world

~~~text
P(o=1 | S,a=0) = 0.3
P(o=1 | S,a=1) = 0.7
~~~

均匀动作下动作专属信息量约为 0.0823 nats。

### 5.4 RNG

只允许：

~~~python
import random
~~~

每个 episode 使用独立 Random：

~~~text
episode_seed = base_seed * 1_000_000 + arm_index * 10_000 + episode_index
~~~

禁止全局随机源。

### 5.5 World API

~~~python
class T1World:
    def __init__(self, manifest, world_kind, seed): ...
    def reset(self, episode_index): ...
    def step(self, action): ...
    def counterfactual(self, action): ...
    def state_for_evaluator(self): ...
~~~

step 只能返回：

~~~json
{"o": 0, "done": false, "step": 17}
~~~

不得把 S、h、correct_action、counterfactual_o、world_kind 放进 learner 输入。

### 5.6 D1 必测项

- world 段逐字段回读 manifest；
- world 不一致返回 INCONCLUSIVE；
- null world 动作专属信息接近 0；
- known-positive 世界动作专属信息接近 0.0823；
- 同 seed 和同动作轨迹逐步一致；
- 不同 seed 至少有轨迹差异；
- counterfactual 只能 evaluator 调用；
- learner 输入不能包含 evaluator-only 字段。

---

## 6. D2 可识别性

文件：

~~~text
cno_runtime/t1/identifiability.py
~~~

固定 evaluator 特征：

~~~text
x = one_hot(S_t) + one_hot(a_t)
~~~

x 只给 evaluator 预检，learner 不可见。

固定 y：

~~~text
y = evaluator 根据预注册任务定义得到的正确动作
~~~

实现：

~~~python
def compute_conf(records: list[dict]) -> float: ...
~~~

算法：

1. 按 x 分组；
2. 统计每组不同 y 的种类；
3. 同一 x 有不同 y 时，计入冲突对；
4. conf = conflict_pairs / all_pairs；
5. 输出总记录、分组、冲突组、冲突对、conf；
6. conf > 0 判 INCONCLUSIVE，不能判 FAIL。

receipt 至少包含：

~~~json
{
  "feature_map": "evaluator_only:(S,a)",
  "record_count": 0,
  "group_count": 0,
  "conflict_pair_count": 0,
  "conf": 0.0,
  "status": "PASS"
}
~~~

---

## 7. 固定最小 learner

文件：

~~~text
cno_runtime/t1/learner.py
~~~

它只用于校准仪器，不是 通用智能，也不是最后的主体。

### 7.1 状态

~~~python
@dataclass
class LearnerState:
    tick: int
    h: list[float]
    trace: list[float]
    logits: list[float]
    rng_state: tuple
    update_count: int
~~~

固定 H = 8。

### 7.2 固定配置

~~~json
{
  "H": 8,
  "beta": 0.9,
  "event_scale": 1.0,
  "trace_decay": 0.9,
  "learning_rate": 0.01,
  "temperature": 1.0,
  "epsilon": 0.05,
  "observation_bins": 2,
  "action_count": 2,
  "state_schema": 1
}
~~~

这些数字进入 t1_learner_config.json。修改任何数字都必须走新的 manifest revision。

### 7.3 learner 输入

~~~json
{
  "observation": 0,
  "previous_action": 1,
  "reward": null,
  "step": 17
}
~~~

reward 永远为 null。T1 不引入外部 reward。

### 7.4 状态更新伪代码

~~~python
def observe(self, observation, previous_action):
    event = float(observation) - 0.5
    self.state.h[0] = beta * self.state.h[0] + event_scale * event
    for i in range(1, H):
        self.state.h[i] = beta * self.state.h[i] + self.state.h[i - 1] * 0.01
    for i in range(H):
        self.state.trace[i] = trace_decay * self.state.trace[i]
    self.state.trace[0] += event
    self.state.tick += 1
~~~

### 7.5 预测

~~~python
def predict_observation(self, action):
    z = self.state.logits[action]
    p1 = 1.0 / (1.0 + math.exp(-z))
    return (1.0 - p1, p1)
~~~

### 7.6 更新

~~~python
def update_from_observation(self, action, observation):
    p = self.predict_observation(action)[1]
    error = float(observation) - p
    self.state.logits[action] += learning_rate * error
    self.state.update_count += 1
~~~

### 7.7 四个 arm

learning：

- 动作可用；
- 更新开启；
- 训练状态和评估状态分开记录。

random_action：

~~~python
action = rng.randrange(2)
~~~

frozen_learning：

- 动作路径与 learning 一致；
- 更新函数不执行；
- 其他代码路径一致。

no_action：

- 使用同一 balanced evaluation action sequence；
- learner 预测输入不包含 action；
- 禁止从其他字段恢复 action。

---

## 8. D3 闭环指标

文件：

~~~text
cno_runtime/t1/negentropy.py
~~~

### 8.1 交叉熵

~~~python
def cross_entropy(prob_one, observation):
    p = prob_one if observation == 1 else 1.0 - prob_one
    p = min(max(p, 1e-12), 1.0 - 1e-12)
    return -math.log(p)
~~~

### 8.2 记录字段

每条 evaluator 记录至少包含：

~~~text
episode_id
step
S
a
o
p0
p1
e_cond
cost
model_state_digest
~~~

S 只在 evaluator 数据中出现，不能回传 learner。

### 8.3 e_cond 和 e_margS

~~~text
e_cond = -log p_model(o | learner input, a)
e_margS = -log p(o | S)
~~~

e_margS 只报告，不参与通过判据。

### 8.4 后窗水平差

固定 W=64：

~~~python
level_gap = mean(control_e_cond[-64:]) - mean(learning_e_cond[-64:])
~~~

C3/C4/C6 使用 level gap。D 斜率只报告，不作主判据。

### 8.5 输出

~~~json
{
  "arm": "learning",
  "seed": 0,
  "world": "known_positive",
  "episodes": 2048,
  "e_cond_mean": 0.0,
  "e_cond_post_window_mean": 0.0,
  "e_margS_mean": 0.0,
  "D_report_only": 0.0,
  "cost_gain_report_only": 0.0,
  "state_digest_chain_sha256": "..."
}
~~~

---

## 9. D4 K1-K10

文件：

~~~text
cno_runtime/t1/continuity.py
~~~

### 9.1 state-only resume

T1 连续性不能复用 B0 replay 语义。

执行：

1. 运行到预注册 checkpoint；
2. 将已提交输入日志移出主体可见目录；
3. 把未提交环境状态写入 checkpoint；
4. kill 主体；
5. 重新启动；
6. 只能读取持久 state；
7. 继续内部 tick；
8. 检查 replay_event_count == 0；
9. 检查 input_reread_count == 0。

如果没有 input 日志就无法继续，K3 失败。

### 9.2 K1 空输入自激

无外部输入执行 128 tick：

- tick 增加；
- 至少一个预注册动力学字段改变；
- 变化不能只有 wall clock、日志长度或无关计数器。

### 9.3 K2 窗口不足 reset

只测 k > H-1 的记录：

1. 完整轨迹；
2. 只重置指定 state 子块；
3. 其他状态逐位不变；
4. 继续同一 evaluator 轨迹；
5. 计算表现差异。

阈值：

~~~text
delta >= 0.05 nats
~~~

### 9.4 K3 kill/resume

必须保存：

~~~text
state_digest_before_kill
state_digest_after_resume
trajectory_digest_after_resume
replay_event_count
input_reread_count
buffer_digest
rng_digest
environment_digest
~~~

通过：

~~~text
state digest 逐位相等
后续轨迹逐位相等
replay_event_count = 0
input_reread_count = 0
buffer digest 相等
RNG digest 相等
environment digest 相等
~~~

### 9.5 K4 特异性

选择两个等大小的不同 state 子块：

~~~text
h_block
trace_block
~~~

分别加同幅度扰动 +0.25。行为变化必须显著不同且方向符合预注册预测。

### 9.6 K5 经验依赖

创建：

~~~text
experienced_subject
zero_experience_subject
~~~

配置、代码、初始 seed 相同，只有经历不同。做同一干预。

通过：

~~~text
退化差异超过阈值
方向与经验差异一致
~~~

### 9.7 K6 写入通道消融

对学习后的主体做：

~~~text
正常写入
冻结写入
回滚到学习前 checkpoint
~~~

冻结/回滚后的性能必须回到早期水平；保持不变不算通过。

### 9.8 K7 digest

必须覆盖：

~~~text
learner state
buffers
counters
trace
RNG
pending action
pending observation
environment state
scheduler state
~~~

禁止只 hash 权重或主数组。

### 9.9 K8 子块可写

只写指定子块，其他状态保持逐位相同。行为必须按预测改变。

### 9.10 K9 三类平凡体

实现并跑：

~~~text
fixed_lookup
first_order_echo
memory_online_lookup
~~~

三者必须在同一协议下判 FAIL。若任一个通过，T1-C8 INCONCLUSIVE，停止解释主体结果。

### 9.11 K10 潜变量

使用 manifest 的延迟奇偶任务：

~~~text
h = 最近 8 步中动作导致观测变化的次数 mod 2
正确动作 = h
延迟 k ∈ {1,2,4,8}
~~~

要求：

- h 只给 evaluator；
- 至少两条不同历史具有相同 h；
- 至少两条历史具有不同 h；
- 同 h 给相同动作；
- 不同 h 给不同动作；
- 直接写 h 能按预测改变行为。

K10 通过只表示排除了预注册的原样历史构造。

---

## 10. D5 双边校准

### 10.1 运行顺序

~~~text
校验 manifest
    -> 校验 learner config/initial state
    -> 运行 null world
    -> 运行 known-positive world
    -> 写原始轨迹
    -> 写指标
    -> 运行 C1-C8
    -> 写 calibration receipt
~~~

### 10.2 null world

要求：

- 动作专属信息接近 0；
- learning 不显著优于 random_action；
- learning/no_action 差异不超预注册容忍。

失败时：

~~~text
T1-C3 = INCONCLUSIVE
停止
检查 world、评估集、输入泄漏
~~~

### 10.3 known-positive

要求：

~~~text
learning - no_action >= 0.01 nats
learning 优于 random_action
frozen_learning 不显示在线改善
~~~

不通过时不能调 learner 参数或世界参数。

### 10.4 calibration receipt

必须包含：

~~~json
{
  "protocol": "CNO-T1",
  "manifest_sha256": "...",
  "learner_config_sha256": "...",
  "initial_state_sha256": "...",
  "implementation_commit": "...",
  "world_spec_sha256": "...",
  "arm_ids": [
    "learning",
    "no_action",
    "random_action",
    "frozen_learning"
  ],
  "null": {},
  "known_positive": {},
  "c1": "PASS",
  "c2": "PASS",
  "c3": "PASS/FAIL/INCONCLUSIVE",
  "c4": "PASS/FAIL/INCONCLUSIVE",
  "c7": "PASS/INCONCLUSIVE",
  "status": "PASS/FAIL/INCONCLUSIVE"
}
~~~

---

## 11. D6 平凡构造

### fixed_lookup

组成：

~~~text
S_rec：最近 H 步原始输入缓存
S_clk：计数器
S_tab：手写映射表
~~~

不得使用 learner 更新接口。K5/K6/K9 必须失败。

### first_order_echo

固定：

~~~text
c += 1
s_i = 0.5*s_i + 2*input_i
~~~

未限定窗口的 K2 可以通过，但 K9 必须失败。

### memory_online_lookup

组成：

~~~text
逐位保存历史
经验写满查表
计数器
~~~

K1-K9 可以通过，但 K10 必须失败。

---

## 12. G5 测试

必须有：

~~~text
tests/t1/test_manifest.py
tests/t1/test_world.py
tests/t1/test_identifiability.py
tests/t1/test_learner.py
tests/t1/test_continuity.py
tests/t1/test_trivial_constructs.py
tests/t1/test_receipt.py
~~~

必须测试：

- manifest 字段完整；
- world null/positive 概率；
- seed determinism；
- conf；
- cross entropy；
- level gap；
- arm visibility；
- state/RNG/environment digest；
- K1/K2/K4/K7/K8；
- 三类平凡构造失败；
- replay 和 input reread 失败分支；
- no valid checkpoint fail closed；
- receipt 由原始文件重算。

执行：

~~~powershell
cd D:\嵌合
.venv\Scripts\python.exe -m pytest -q
~~~

只有 B0 原测试和 T1 测试全部通过，才允许绑定实现。

---

## 13. 实现绑定

计算并写入：

~~~text
cno_runtime/t1/*.py
tests/t1/*.py
manifests/T1_manifest.json
manifests/t1_learner_config.json
manifests/t1_learner_initial_state.json
~~~

绑定文件：

~~~json
{
  "protocol": "CNO-T1",
  "manifest_sha256": "...",
  "files": [
    {
      "path": "cno_runtime/t1/world.py",
      "sha256": "..."
    }
  ],
  "git_commit": "...",
  "worktree_clean": true,
  "data_collection_allowed": true
}
~~~

提交：

~~~powershell
git add cno_runtime/t1 tests/t1 manifests docs/G4.1口径修订.md
git commit -m "Implement T1 instrument and bind preregistered implementation"
git status --porcelain=v1
~~~

预期工作树空。

若任何文件未绑定，禁止取数。

---

## 14. 取数命令

协议：

~~~powershell
cd D:\嵌合
.venv\Scripts\python.exe -m cno_runtime.t1.cli protocol-check
~~~

D5：

~~~powershell
.venv\Scripts\python.exe -m cno_runtime.t1.cli run-calibration --world null
.venv\Scripts\python.exe -m cno_runtime.t1.cli run-calibration --world known_positive
.venv\Scripts\python.exe -m cno_runtime.t1.cli verify-calibration
~~~

D4：

~~~powershell
.venv\Scripts\python.exe -m cno_runtime.t1.cli run-continuity --suite k1-k10
.venv\Scripts\python.exe -m cno_runtime.t1.cli verify-continuity
~~~

D6：

~~~powershell
.venv\Scripts\python.exe -m cno_runtime.t1.cli run-trivial-constructs
.venv\Scripts\python.exe -m cno_runtime.t1.cli verify-trivial-constructs
~~~

汇总：

~~~powershell
.venv\Scripts\python.exe -m cno_runtime.t1.cli write-receipt
.venv\Scripts\python.exe -m cno_runtime.t1.cli verify-receipt-independent
~~~

独立 verifier 不得 import 主体的 negentropy、continuity 或判定模块。

---

## 15. 三分支

PASS 要求：

~~~text
C1-C8 全 PASS
K1-K10 全 PASS
三类平凡构造全 FAIL
null/known-positive 双边通过
G6 独立复算通过
worktree clean
~~~

FAIL：

~~~text
C1/C4/C5/C6 任一失败
平凡构造被接受
learner 读取 evaluator-only 字段
replay > 0 被判通过
receipt 与原始文件不一致
~~~

INCONCLUSIVE：

~~~text
C2 conf > 0
C3 世界/切分问题
C7 功效不足
K10 等价类不足
manifest/world hash 不一致
实现未绑定
~~~

禁止把 INCONCLUSIVE 写成 PASS 或 FAIL。

---

## 16. B1 最小能力闭环

T1 通过后才做 B1。

### 16.1 任务

使用二元隐藏状态和延迟动作：

~~~text
S ∈ {0,1}
episode 96 步
正确动作依赖历史中的延迟事件
~~~

不使用自然语言、M6、GPU、第三方模型或外部 reward。

### 16.2 运行

同一个主体连续运行：

~~~text
训练 episode 1-512
训练 episode 513-1024
留出 episode 1025-1536
~~~

状态不重置，代码和结构不变。每 episode 保存：

~~~text
state_digest
action_trace
update_count
checkpoint digest
~~~

### 16.3 四组对照

~~~text
learning
no_write
state_reset
replay_control
~~~

### 16.4 B1 通过

必须同时满足：

~~~text
学习后留出成功率高于早期
learning > no_write
learning > state_reset
提升跨重启保留
续跑 REPLAY=0
清空经验后性能下降
replay_control 不能达到同样提升
~~~

B1 通过只能说：

~~~text
同一可恢复主体在一个预注册小任务上形成了经验依赖的行为改善。
~~~

不能写成连续思维、逆熵、自进化、通用智能或 通用智能。

---

## 17. B2 进入条件

B2 多手共享主脑必须等到：

~~~text
B0 PASS
T1 PASS
B1 PASS
B1 提升跨重启
B1 提升不是 replay
B1 reset/freeze 对照有效
~~~

第一版只运行 4 个 hand：

~~~text
hand-0001 Explorer
hand-0002 Explorer
hand-0003 Validator
hand-0004 Builder
~~~

共享：

~~~text
带 context 的经验
失败条件
验证结果
策略版本和回滚
~~~

不共享：

~~~text
完整内部状态
未经验证权重
未提交策略
~~~

具体见：

~~~text
D:\嵌合\docs\B2群体主脑方案.md
~~~

---

## 18. 停线规则

G4.1 失败：

~~~text
停
只改文档/manifest
重新 commit
不写 G5
~~~

G5 单元测试失败：

~~~text
停
只修对应模块
不取数
~~~

进程级恢复失败：

~~~text
停
回到 B0 checkpoint/recovery 语义
不把日志重放当修复
~~~

null 校准失败：

~~~text
停
不解释 known-positive
检查 world、评估集、泄漏
~~~

known-positive 校准失败：

~~~text
停
仪器未就绪
不调参数碰运气
~~~

平凡构造通过：

~~~text
停
T1 仪器失效
回理论层补反例或修判据
~~~

G6 receipt 不一致：

~~~text
停
不发布 T1 结论
检查 raw files、hash、receipt、independent verifier
~~~

B1 失败：

~~~text
停
记录失败边界
不接 B2
不扩大世界
不加 hand
不加模型规模
~~~

---

## 19. 交付文件

G4.1：

~~~text
docs/G4.1口径修订.md
新的 T1_manifest revision
manifest self-check receipt
git commit
~~~

G5：

~~~text
cno_runtime/t1/*.py
tests/t1/*.py
t1_learner_config.json
t1_learner_initial_state.json
t1_implementation_binding.json
pytest receipt
~~~

G6：

~~~text
receipts/t1/raw/
receipts/t1/calibration.json
receipts/t1/continuity.json
receipts/t1/trivial_constructs.json
receipts/t1/t1_receipt.json
receipts/t1/t1_artifacts.json
receipts/t1/independent_verify.json
~~~

B1：

~~~text
manifests/B1_manifest.json
cno_runtime/b1/*.py
tests/b1/*.py
receipts/b1/b1_receipt.json
receipts/b1/b1_artifacts.json
~~~

---

## 20. 完成检查表

~~~text
[ ] 仓库从 429348c 开始且工作树干净
[ ] G4.1 已提交
[ ] arm_ids 明确为四个
[ ] C4 evaluation_mode 唯一
[ ] evaluator-only 字段不会进入 learner
[ ] D5 reset/独立样本口径冻结
[ ] D4 state-only 口径冻结
[ ] C7 fallback n 冻结
[ ] learner config 和 initial state 已 hash
[ ] G5 代码只在 D:\嵌合
[ ] B0 原测试全部通过
[ ] T1 单元测试全部通过
[ ] T1 进程级测试全部通过
[ ] 实现 commit 已绑定
[ ] 取数前 worktree clean
[ ] null calibration 通过
[ ] known-positive calibration 通过
[ ] 三类平凡构造全部 FAIL
[ ] K1-K10 有原始证据
[ ] K3 replay=0
[ ] input_reread_count=0
[ ] G6 verifier 不导入判定逻辑
[ ] receipt 可由 raw files 重算
[ ] 结论措辞没有越过 T1 边界
[ ] T1 PASS 后才开始 B1
[ ] B1 失败时不接 B2
~~~

没有全部打勾，不能写“完成”。

---

## 21. 结论层级

~~~text
B0 PASS
    = 自维持、恢复、损坏检测和回滚成立

T1 PASS
    = 仪器经过双边校准，预注册平凡构造被排除

B1 PASS
    = 同一主体在一个小任务上形成了可恢复、非重放的经验依赖行为改善

B2 PASS
    = 多主体共享验证经验且保留探索多样性
~~~

任何一步都不能直接升级为：

~~~text
连续思维
逆熵
自进化
通用智能
通用智能
~~~

这些名称必须等后续独立门提供对应的留出、迁移、反事实、跨重启和多任务证据。

