# 47号施工步骤2：原生编译采集 prompt 集（54 采集 + 10 held-out）。
# 真实语料片段来自 D:\语料\zh_clean\clean_c.jsonl（记录行号与字符窗口），其余为自拟任务句。
# 输出：dump_root/prompts_capture.json 与 reverse_35b/native_heldout_20261208.json（held-out 不参与采集）。
import json
from pathlib import Path

CORPUS = Path(r"D:\语料\zh_clean\clean_c.jsonl")
ROOT = Path(r"C:\权重研究\reverse_35b")
DUMP = Path(r"D:\权重研究_dump\activations_native_20261208")  # 实际采集在D(run_native_dump同路径;49号§5.3)

# (line_index, char_start, n_chars) —— 采集用 13 窗，held-out 用 7 窗（不同行，零重叠）
CAPTURE_WINDOWS = {
    "c100": (100, 180, 220),
    "c300": (300, 60, 180),
    "c700": (700, 200, 320),
    "c1500": (1500, 80, 200),
    "c3000": (3000, 60, 180),
    "c6000": (6000, 100, 260),
    "c12000": (12000, 120, 300),
    "c25000": (25000, 80, 220),
    "c50000": (50000, 150, 240),
    "c90000": (90000, 40, 200),
    "c150000": (150000, 100, 260),
    "c220000": (220000, 60, 200),
    "c300000": (300000, 100, 280),
}
HELDOUT_WINDOWS = {
    "h400000": (400000, 120, 240),
    "h550000": (550000, 150, 260),
    "h700000": (700000, 80, 220),
    "h900000": (900000, 100, 240),
    "h1100000": (1100000, 60, 200),
    "h1400000": (1400000, 150, 260),
    "h1700000": (1700000, 80, 220),
}


def extract():
    want = {}
    for key, (line, start, n) in {**CAPTURE_WINDOWS, **HELDOUT_WINDOWS}.items():
        want.setdefault(line, []).append((key, start, n))
    maxline = max(want)
    out = {}
    with CORPUS.open(encoding="utf-8") as stream:
        for i, line in enumerate(stream):
            if i > maxline:
                break
            if i in want:
                text = json.loads(line)["text"]
                for key, start, n in want[i]:
                    out[key] = {"text": text[start:start + n], "line": i,
                                "char_start": start, "char_end": start + n}
    missing = {line for line in want} - {v["line"] for v in out.values()}
    if missing:
        raise RuntimeError(f"missing corpus lines: {missing}")
    return out


def authored(prompt):
    return {"text": prompt, "source": "authored"}


def corpus(win, prefix="", suffix=""):
    return {"text": prefix + win["text"] + suffix,
            "source": "clean_c.jsonl", "line": win["line"],
            "char_start": win["char_start"], "char_end": win["char_end"]}


def build(w):
    capture = []

    def add(category, item):
        capture.append({"id": f"{category}_{len([c for c in capture if c['category'] == category]):02d}",
                        "category": category, **item})

    # ---- 中文对话（9）----
    add("dialogue", authored("你好，今天过得怎么样？"))
    add("dialogue", authored("用户：帮我推荐一道适合新手的家常菜。\n助手：番茄炒蛋就很好，先把鸡蛋炒熟盛出，再炒番茄出汁，最后合炒加盐。\n用户：需要放糖吗？"))
    add("dialogue", authored("用户：周末想出去走走，有什么建议？\n助手：看你喜欢安静还是热闹。想安静可以去郊外的步道，想热闹就逛市集。\n用户：我更喜欢安静一点的地方，最好人少。"))
    add("dialogue", authored("用户：我最近开始学吉他，手指按弦很疼。\n助手：指尖起茧之前都会疼，每天练二十分钟就好，别一次练太久。\n用户：那我先从哪几个和弦练起比较合适？\n助手：C、G、Am、Em 这四个，能弹很多歌了。"))
    add("dialogue", authored("用户：下个月要搬去杭州工作，有点紧张。\n助手：新城市刚开始都这样，先把住的地方定下来，别的慢慢熟悉。\n用户：租房有什么要注意的吗？\n助手：确认房东身份和合同条款，押金怎么退写清楚，入住前拍好水电表读数。\n用户：明白了，我先把这几条记下来。"))
    add("dialogue", authored("用户：想买一台笔记本，主要写文档和看视频，偶尔剪短视频。\n助手：这个用途不用买游戏本，轻薄本就够了，内存选十六Ｇ以上。\n用户：预算五千左右，有推荐的方向吗？\n助手：看屏幕素质和续航，处理器中端就行，别为用不上的显卡多花钱。\n用户：那我去实体店摸摸真机再决定。"))
    add("dialogue", authored("用户：最近总是失眠，躺下脑子停不下来。\n助手：睡前一小时别碰手机，把第二天要做的事写在纸上，脑子就不用一直记着。\n用户：写下来确实有用，但半夜醒了怎么办？\n助手：别看时间，起来坐一会儿，有困意再回床上，别硬躺着焦虑。\n用户：我试试，谢谢。"))
    add("dialogue", authored("用户：我做了五年会计，想转行做数据分析，犹豫要不要辞职学。\n助手：先别辞职，用下班时间把表格工具和基础统计练熟，接一两个小项目看看自己是不是真喜欢。\n用户：可是现在的工作经常加班，没时间学。\n助手：那就先评估转行的成本，存款够撑半年再考虑脱产，否则边做边学更稳。\n用户：有道理，我先从周末的小项目开始。"))
    add("dialogue", authored("用户：想带爸妈去云南玩一周，他们腿脚不太好。\n助手：行程别排太满，一天一个景点就好，丽江古城里石板路多，可以选边上住，打车到入口。\n用户：高原反应要注意什么？\n助手：头两天别洗澡别剧烈活动，备点常用药，有心脏病史先问医生。\n用户：那玉龙雪山还去吗？\n助手：索道上去海拔高，老人家量力而行，山脚的蓝月谷走走也很美。\n用户：好，就这么安排，谢谢你。"))

    # ---- 知识问答（9）----
    add("knowledge", authored("水的沸点是多少？"))
    add("knowledge", authored("中国的首都是哪里？法国的首都是哪里？"))
    add("knowledge", authored("为什么天空是蓝色的？请用通俗的话解释瑞利散射。"))
    add("knowledge", authored("光合作用发生在植物细胞的哪个结构里？光反应和暗反应各产生什么？"))
    add("knowledge", corpus(w["c3000"], prefix="根据下面的法律条文回答问题：使用虚假身份证件罪的构成要件是什么？\n材料：", suffix="\n请回答："))
    add("knowledge", corpus(w["c100"], prefix="阅读材料后回答：这项研究关心的是什么关系？\n材料：", suffix="\n问题：研究者想弄清政府支出与什么之间的联系？"))
    add("knowledge", corpus(w["c50000"], prefix="根据材料回答：理赔纠纷最常见的原因是什么？\n材料：", suffix="\n请回答："))
    add("knowledge", corpus(w["c150000"], prefix="阅读中医材料后回答：文中的经方临证公式由哪几部分相加构成？\n材料：", suffix="\n请列出公式并解释其中一项。"))
    add("knowledge", authored("解释一下什么是通货膨胀，它为什么会让存钱的人吃亏？再说明央行加息是如何抑制通胀的，以及这种办法可能带来什么副作用。请分三段回答，每段不超过一百字。"))

    # ---- 推理链（9）----
    add("reasoning", authored("三加四等于几？"))
    add("reasoning", authored("一个苹果两元，买五个要多少钱？"))
    add("reasoning", authored("小明有十二个糖，给了小红五个，又买了三个，现在有几个？"))
    add("reasoning", authored("鸡兔同笼，头共十个，脚共二十八只，鸡兔各几只？请一步步推理。"))
    add("reasoning", authored("甲比乙大三岁，乙比丙小两岁，丙今年十岁，甲今年几岁？写出推理过程。"))
    add("reasoning", authored("一列火车每小时行九十公里，两地相距二百七十公里，火车上午九点出发，中途停半小时，几点到？请分步计算。"))
    add("reasoning", authored("袋子里有三个红球两个白球，不放回地摸两次，两次都是红球的概率是多少？请写出每一步的推理和计算。"))
    add("reasoning", authored("某商品先涨价百分之二十，再降价百分之二十，最终价格与原价相比是高了还是低了？变化幅度是多少？请用具体数字举例并给出一般性结论。"))
    add("reasoning", authored("甲乙丙三人中只有一人说了真话。甲说：乙在撒谎。乙说：丙在撒谎。丙说：甲和乙都在撒谎。请通过逐一假设推理出谁说了真话，并写出完整的排除过程。"))

    # ---- 代码（9）----
    add("code", authored("def add(a, b):\n    return a + b"))
    add("code", authored("用 Python 写一个函数，判断一个字符串是不是回文。"))
    add("code", authored("下面这段代码有什么问题？\nfor i in range(10)\n    print(i)"))
    add("code", authored("写一个 Python 函数，输入一个列表，返回其中所有偶数的平方和。要求用列表推导式实现，并附一行中文注释。"))
    add("code", authored("解释这段代码的输出：\nx = [1, 2, 3]\ny = x\ny.append(4)\nprint(len(x))\n并说明为什么 x 的长度也变了。"))
    add("code", authored("用 SQL 查询成绩表 score 中每个班级的平均分，按平均分从高到低排列，只保留平均分大于八十的班级。表中有字段 class_id 和 grade。"))
    add("code", authored("下面的递归函数在输入很大时会崩溃，请指出原因并改成迭代版本：\ndef fact(n):\n    if n == 0:\n        return 1\n    return n * fact(n - 1)\n要求保留中文注释说明修改思路。"))
    add("code", authored("写一个 Python 装饰器 timer，记录被装饰函数的运行时间并打印，单位毫秒。再给出一个使用示例，示例函数模拟耗时操作。解释 functools.wraps 的作用。"))
    add("code", authored("阅读下面的代码并回答问题：\nclass Cache:\n    def __init__(self, cap):\n        self.cap = cap\n        self.data = {}\n    def get(self, key):\n        return self.data.get(key, -1)\n    def put(self, key, value):\n        if len(self.data) >= self.cap:\n            self.data.pop(next(iter(self.data)))\n        self.data[key] = value\n问题一：这个缓存的淘汰策略是什么？问题二：它和最近最少使用策略有什么区别？问题三：请改成真正的最近最少使用缓存，写出完整代码并说明数据结构选择的理由。"))

    # ---- 指令跟随（9）----
    add("instruction", authored("把“春天来了”翻译成英文。"))
    add("instruction", authored("列出三种水果，用顿号分隔，不要解释。"))
    add("instruction", authored("用恰好五个字概括“团结就是力量”这句话的意思。"))
    add("instruction", authored("把下面三个数按从小到大排序，只输出排序结果：十七、四、九。"))
    add("instruction", authored("请把“我今天早上六点起床，跑步半小时，然后吃了早饭去上班”改写成一句不超过二十字的话，保留起床和跑步两个信息。"))
    add("instruction", authored("按格式输出：第一行写“姓名：张三”，第二行写“职业：教师”，第三行写一个空行，第四行写“备注：无”。严格遵守行数和顺序，不要添加其他内容。"))
    add("instruction", corpus(w["c300"], prefix="阅读下面的材料，用三个要点概括其内容，每个要点不超过十五字：\n", suffix="\n要点："))
    add("instruction", corpus(w["c25000"], prefix="把下面这段材料改写成给家长的三条建议，语气亲切，每条不超过三十字：\n", suffix="\n建议："))
    add("instruction", corpus(w["c220000"], prefix="根据材料完成任务：提取文中提到的所有问句，按原文顺序编号列出，然后输出一个 JSON 对象，键为 question_count，值为问句数量。材料：\n", suffix="\n请严格按上述两个步骤输出。"))

    # ---- 长文续写（9）----
    add("continuation", authored("续写一句话：清晨的公园里，"))
    add("continuation", authored("接着往下写：他推开门，发现屋里坐着一个陌生人。那人抬起头，"))
    add("continuation", authored("续写下面这段话，保持语气一致：读书的意义不在于记住多少句子，而在于那些句子在某个时刻突然照亮了你眼前的路。"))
    add("continuation", corpus(w["c1500"], suffix="\n（请顺着上文继续写下去，保持议论文风格。）"))
    add("continuation", corpus(w["c90000"], suffix="\n（续写上文，保持原书的叙述口吻。）"))
    add("continuation", corpus(w["c700"], suffix="\n（以上是新闻开头，请续写后续段落。）"))
    add("continuation", corpus(w["c6000"], suffix="\n（请续写这篇财经报道的下一段。）"))
    add("continuation", corpus(w["c12000"], suffix="\n（续写这段历史叙述，保持原有文风。）"))
    add("continuation", corpus(w["c300000"], suffix="\n（请沿着这篇报道继续写下去。）"))

    # ---- held-out（10，不参与采集；不同语料行/不同自拟内容，与采集集零重叠）----
    heldout = [
        {"id": "heldout_dialogue_0", "category": "dialogue",
         **authored("用户：我家猫最近不爱吃饭。\n助手：先看看有没有换粮或者环境变化，猫对气味很敏感。\n用户：那要不要马上送医院？")},
        {"id": "heldout_dialogue_1", "category": "dialogue",
         **authored("用户：帮我看看这句英文怎么读：Though the weather was cold, we went hiking.\n助手：注意 though 的咬舌音，cold 和 hiking 之间可以稍作停顿。\n用户：能再慢速示范一遍吗？")},
        {"id": "heldout_knowledge_0", "category": "knowledge",
         **corpus(w["h900000"], prefix="阅读材料后回答：文中把现货价格分析方法分成哪两大流派？\n材料：", suffix="\n请回答：")},
        {"id": "heldout_knowledge_1", "category": "knowledge",
         **corpus(w["h1100000"], prefix="根据材料回答：原壤是哪个时期哪国人？孔子对他的态度如何？\n材料：", suffix="\n请回答：")},
        {"id": "heldout_reasoning_0", "category": "reasoning",
         **authored("一个水池单开进水管四小时注满，单开出水管六小时放完，两管同开几小时注满？请分步推理。")},
        {"id": "heldout_reasoning_1", "category": "reasoning",
         **authored("五个连续自然数的和是七十五，其中最大的数是多少？写出推理过程。")},
        {"id": "heldout_code_0", "category": "code",
         **authored("用 Python 写一个函数，统计一段文本中每个汉字出现的次数，返回按次数降序排列的前十个。说明为什么用 collections.Counter。")},
        {"id": "heldout_instruction_0", "category": "instruction",
         **corpus(w["h1400000"], prefix="把下面的通知压缩成一条不超过四十字的短信，保留对象和核心要求：\n", suffix="\n短信：")},
        {"id": "heldout_continuation_0", "category": "continuation",
         **corpus(w["h700000"], suffix="\n（续写这段教学反思，保持第一人称。）")},
        {"id": "heldout_continuation_1", "category": "continuation",
         **corpus(w["h550000"], suffix="\n（请续写这篇技术文章的下一段。）")},
    ]
    return capture, heldout


def main():
    windows = extract()
    capture, heldout = build(windows)
    assert len(capture) == 54, len(capture)
    assert len(heldout) == 10
    cats = {}
    for item in capture:
        cats[item["category"]] = cats.get(item["category"], 0) + 1
    assert all(n >= 8 for n in cats.values()), cats
    texts = [c["text"] for c in capture] + [h["text"] for h in heldout]
    assert len(set(texts)) == len(texts), "duplicate prompt text"
    DUMP.mkdir(parents=True, exist_ok=True)
    with (DUMP / "prompts_capture.json").open("x", encoding="utf-8") as f:
        json.dump(capture, f, ensure_ascii=False, indent=2)
    with (ROOT / "native_heldout_20261208.json").open("x", encoding="utf-8") as f:
        json.dump(heldout, f, ensure_ascii=False, indent=2)
    with (DUMP / "corpus_windows.json").open("x", encoding="utf-8") as f:
        json.dump(windows, f, ensure_ascii=False, indent=2)
    total_chars = sum(len(c["text"]) for c in capture)
    print(json.dumps({"capture": len(capture), "heldout": len(heldout), "categories": cats,
                      "total_capture_chars": total_chars,
                      "max_prompt_chars": max(len(c["text"]) for c in capture)},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()