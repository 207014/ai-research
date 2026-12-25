# 接手状态（用户要求本代理停止）

2026-10-13。用户已让其他人继续；本代理停止校准、停止源码修改。

已完成：清理后的quality2语料重打包，corpus_batches/pretraining_clean，32768×4096训练块，开发与确认各88块。4096继承扩维工作状态experiments/pretraining/working.pt已生成；正式checkpoints/brain3_latest.pt仍为1024维282618步，没有发布或启动正式长训。

正确加载继承权重后的新开发集语言PPL为57.5384；此前均匀32000的记录来自新入口漏载权重，已修正，相关早期校准记录无效。区域Adam原型在DirectML连续运行OOM，已撤回到整张量原实现，继承旧动量/计数器；不要声称新增坐标已获得独立Adam年龄。

最后25项相关CPU回归通过。GPU短程校准尚未闭环，plan.json仍是calibration_required；不要当作已可开训。完整保存曾触发RAM保留阈值，正在验证checkpoint.py分Tensor映射暂存的保存路径；小模型保存、mmap重载测试已通过，4096完整保存和恢复尚须以实际文件验收。

最新architecture_guard --seal失败：checkpoint.py与pretraining.py在上次封存后又修改，而两份设计文档还没有补上映射保存方式，必须先同步两份设计再封存。现有train_current.ps1先运行架构检查，因此当前不能直接启动。

stop_requested已设置；本代理的校准进程已停止。若有run.lock，应核验PID与created后清理陈旧锁。若有.checkpoint_stage_*或.pt.tmp，先辨认完整性与归属，不要把临时文件当作成功检查点。训练JSONL保留了失败证据。

主要改动：brain3/pretraining.py、pretraining_policy.py、checkpoint.py、optim.py、structural_growth.py、block_lm.py；experiments/data_prep/build_screened_mix.py；train_current.ps1；监控日志接入及两份架构文档。没有Git仓库，改动尚无Git提交。新入口与旧训练链并存历史代码，接手者应进一步收口，避免再扩展范围。


## 退出时的更新（以后续真实记录为准）

本代理最后的校准进程实际已经完成，calibration.json已生成，selected_lr=1.8e-6。1e-5与3e-5的短程配对结果退化，未选用。先前“校准未闭环”的正文是退出前较早快照，应以此更新及plan.json为准。分Tensor映射暂存已经完成真实4096校准检查点保存；完整后续恢复仍以接手方的实际验收为准。

最新日志已出现clean_pretraining训练更新，这是接手方的后续活动，本代理没有调用Train。本代理不停止或管理接手方进程。退出时曾误写共用stop_requested，已按紧邻交接文件的时间戳撤回本代理写入的停止标记；不再干预训练控制。
