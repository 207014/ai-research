# ⚠️ 这不是当前训练状态 —— 已冻结，请勿据此判断项目进度

**最后写入：2026-10-15 09:26（Course 5 结束时）**

这个目录是**本地冻结副本**，停在 `course_number = 5`、`status = user_pause`、step 约 34 万。
正式训练当天晚上就迁移到了云端，**当前实际状态已经推进到 Course 25、step 约 92.4 万**。

| | 本目录（冻结） | 实际运行 |
|---|---|---|
| 课程 | Course 5 | **Course 25** |
| 步数 | ~34 万 | **~92.4 万** |
| 拍数 | 0/1/2/3/4/6/8 | **0/1/2/4/8/16** |
| 词表 | 32k 迁移前 | **128k** |
| 结构门控 | 未开始 | **全 1.0（FullExposure）** |

## 当前状态应该去哪里看

- **实时训练状态**：云端 `/root/autodl-tmp/brain3/experiments/pretraining/`
- **本机实时镜像**：`D:\brain3_cloud_migration\remote_monitor\experiments\pretraining\`
  （`tools/open_brain3_dashboard.ps1` 优先读这个）
- **实时数字**：`D:\brain3_cloud_migration\remote_monitor\experiments\pretraining\training.jsonl`

## 为什么留在这里而不是删掉

它不在 Git 里（`.gitignore` 已排除 `experiments/pretraining/`），是本地生成物。
删除前应先确认云端镜像完整、且其中没有本地独有的内容。

## 一个已经踩过的坑

`tools/brain3_training_dashboard.py` 里的 `DEFAULT_LOG` 指向**本目录**。
只用默认值启动面板（不传 `--log`）时读到的就是这份两天前的数据，
会显示 Course 5 时代的拍数和 PPL，看起来像"面板坏了"。

面板启动脚本 `open_brain3_dashboard.ps1` 会优先选实时镜像，所以正常双击启动不会踩到；
但任何直接 `python brain3_training_dashboard.py` 不带参数的做法都会踩到。
**读面板数据前先确认路径指向 `remote_monitor`。**

---

归档记录：本目录于 2026-10-17 由 Brain3 读码审计标记为过时。
