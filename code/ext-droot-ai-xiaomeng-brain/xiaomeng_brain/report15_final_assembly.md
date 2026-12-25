# 报告 15：Phase5 本地推理层 - 四成员更新意见汇编 + 最终交付

- **汇编人**：齐活林（专家团1 · 交付总监）
- **日期**：2026-08-06
- **依据**：报告 13（验证报告）+ 报告 14（可照做实现指南）+ 四成员基于最终结论的更新意见
- **状态**：✅ 交付完成

---

## 一、TL;DR

llama.cpp 崩溃根因实锤（Clang 构建链不兼容 → MSVC 构建可用）+ VLM 本地视觉真实链路走通（7B 准确描述测试图）。四名成员基于最终结论收敛出一致方案：**llama-cpp-python 0.3.34 MSVC wheel 锁为唯一底座 + LLMProvider 抽象实现本地优先/云端兜底双轨 + 防幻觉假阳性断言进 CI + GPU Vulkan 升级列为后置里程碑**。用户核心诉求"本地视觉理解 + 本地优先思考"已验证可行，Phase5 B-M1 可放行。

---

## 二、四成员更新意见（最终版）

### 2.1 产品经理 许清楚 —— P0 验收标准（实测校准）

| 维度 | 标准 |
|------|------|
| 功能 | 本地 7B+mmproj 对基准图输出结构化描述，中文正确率 ≥90%（20 图） |
| 延迟 | CPU 单图全轮 P95 ≤20s（实测 11~16s 留余量）；GPU（6800XT）目标 ≤5s；视觉编码 2.2s/图为锚点 |
| 资源 | 推理内存 8.8GB——32GB 机器可行；16GB 机型不跑 7B VLM，降级 1.5B |
| 可用性 | **mmproj 注入必须可验证（防假阳性，QA 加"图片注入断言"）**；失败自动降级云端 |
| 双轨 | 本地优先，超时(>P95 两倍)/低置信切云，切换留审计 |
| B-M1 影响 | 视觉 P0 并入 B-M2（先图片级理解，后 UI 操作识别） |

### 2.2 工程师 寇豆码 —— 接入最佳实践

```python
from llama_cpp import Llama, Llava15ChatHandler
handler = Llava15ChatHandler(clip_model_path=mmproj, verbose=False)
llm = Llama(model_path, chat_handler=handler, n_ctx=8192,
            n_threads=8, n_batch=512, flash_attn=True)
```

要点：
1. **真图注入断言进 CI**：加载后喂红底 HELLO 图，断言输出含预期 token，防 mmproj 静默失效假阳性（MTT 过程证据）
2. **视觉异步串行队列 + 截图 diff 门控**：13s/轮只能事件驱动（UI 显著变化/用户问屏才调），绝不每帧调用、绝不阻塞主链；单帧预算 15s 上限 + 超时降级云端
3. **单例常驻 + 锁**（非线程安全）；token 预算熔断；LLMProvider 抽象：本地 CPU 优先 → 超时/失败降级云端双轨
4. **内存**：8.8GB 推理 + SQLite/向量 ≈ 13GB，32GB 无压力；embedding 复用 create_embedding 不引 torch
5. ⚠️ 当前 0.3.34 为 CPU wheel，`n_gpu_layers` 无效——GPU 加速需 `CMAKE_ARGS="-DGGML_VULKAN=on"` 重编（务必 MSVC 工具链防 Clang 崩溃复发）；GPU 版未验证前以 CPU 版为安全基线

### 2.3 架构师 高见远 —— 架构选型与衔接

1. **底座锁死**：llama-cpp-python 0.3.34 MSVC wheel 为唯一底座，锁版本 + 锁构建链（禁用 Clang），CPU 为安全基线；0.5B 默认、1.5B 可选，按需求切模型不切底座
2. **衔接**：推理层封装 LLMProvider 抽象接口，单例常驻 + 线程锁；本地 CPU 优先，超时/失败降级云端（P95≤20s 阈值触发）；视觉走异步串行队列 + 截图 diff 门控（13s/轮只能事件驱动）；**Llava15ChatHandler 的 mmproj 注入必须做运行时断言防假阳性**；Brain/E5 控制台仅依赖 Provider 接口不感知后端；记忆写入由 Brain 异步完成，推理链路不阻塞
3. **GPU 路径**：Vulkan wheel 重编列为独立后置里程碑。触发时机 = CPU 全链路稳定运行 ≥1 周且 MSVC 构建链验证通过后；先 0.5B 灰度，失败自动回退 CPU wheel。风险：Clang 崩溃复发、显存竞争、双 wheel 共存需可回滚。未验证前一切以 CPU 为验收基线

### 2.4 QA 工程师 严过关 —— 验证清单与验收标准

**验证清单**：
1. 构建基线：MSVC pinned + **PE 头编译器戳校验**（Clang 禁令自动化）
2. 文本正确性：固定中文 prompt 集断言关键内容；同 prompt ×5 验方差
3. **防幻觉假阳性（核心）**：
   - 图片注入断言——`Llava15ChatHandler` + clip 加载后，喂红底 HELLO 测试图，断言输出**含预期 token（HELLO/红色/白色文字等）**
   - 图像张量非空校验；`Llama(mmproj=...)` 路径禁用（曾静默吞参）
   - 黄金图集 ≥10 张关键特征命中率 ≥95%，仅"有输出"不计过
4. GPU offload：待 Vulkan 版实测补 offload 层数 + 非 CPU 兜底断言；当前 CPU 版不阻塞功能验收
5. 长时稳定性：100+ 请求/1-2h，监控 tok/s 漂移、内存增长、0xC0000374 复发

**验收标准**：0.5B ≥50 tok/s；1.5B ≥30；7B 单轮 P95 ≤16s（实测 13s 达标）、视觉编码 P95 ≤3s（2.2s 达标）；中文正确率 ≥95%；HELLO 注入断言 + 黄金集命中率 ≥95%；内存与主 LLM 并存 <16GB。达标放行 B-M1。

---

## 三、四方收敛共识（交叉印证）

| # | 共识点 | 命中成员 |
|---|--------|---------|
| 1 | llama-cpp-python 0.3.34 MSVC wheel 为唯一底座（锁版本锁构建链） | 架构/工程/QA |
| 2 | LLMProvider 抽象接口实现双轨（本地优先 → 超时/失败切云） | 架构/工程/产品 |
| 3 | **mmproj 注入断言防假阳性**（HELLO 图 + 黄金图集） | 产品/工程/QA |
| 4 | 视觉 13s/轮只能事件驱动（异步串行队列 + 截图 diff 门控） | 架构/工程 |
| 5 | CPU 为验收基线，GPU Vulkan 升级为后置里程碑（未验证不阻塞） | 架构/工程/QA |
| 6 | 性能门槛：0.5B ≥50 tok/s、1.5B ≥30、7B 单轮 P95 ≤16s | 产品/QA |
| 7 | 记忆写入异步不阻塞推理链路 | 架构 |

---

## 四、交付文件清单

| 文件 | 说明 |
|------|------|
| `D:\ai\xiaomeng_brain\report13_verification.md` | 验证报告（崩溃根因 + 基准 + VLM 实测） |
| `D:\ai\xiaomeng_brain\report14_implementation_guide.md` | 可照做实现指南 |
| `D:\ai\xiaomeng_brain\brain_text.py` | 文本推理模板（1.5B，已实测） |
| `D:\ai\xiaomeng_brain\brain_vision.py` | VLM 视觉模板（7B，已实测） |
| `D:\ai\xiaomeng_brain\vlm_v4.py` | VLM 正式验证脚本（真实视觉链路） |
| `D:\ai\xiaomeng_brain\bench_final.py` | 基准测试脚本 |
| `C:\AI\xiaomeng\专家团队的汇报\专家团1_2026-08-04\13/14_*.md` | 归档副本 + 00 索引已更新 |

---

## 五、下一步建议（依优先级）

1. **B-M1 放行**：按报告 14 落地本地推理层（brain_text/brain_vision/brain_router），QA 按严过关清单验收
2. **防假阳性断言进 CI**：HELLO 注入断言 + 黄金图集（首批 10 图）
3. **GPU 升级后置**：CPU 全链路稳定 ≥1 周后，Vulkan wheel 重编灰度（先 0.5B）
4. **视觉并入 B-M2**：图片级理解先行，UI 操作识别后续
5. **记忆层**：Brain 异步记忆写入，SQLite + create_embedding 向量（不引 torch）
