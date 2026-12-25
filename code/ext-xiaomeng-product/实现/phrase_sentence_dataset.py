"""
phrase_sentence_dataset.py — 词组与句子学习数据集

学习层次：
  1. 词组（固定搭配）：星期一、第一名、一个人
  2. 简单句（主谓宾）：我吃饭、他看书、她睡觉
  3. 复杂句（定状补）：很好的书、慢慢地走、写得很好
  4. 连贯表达（多句）：今天天气很好。我去公园玩。看到很多花。

目标：
  - 学会词组不是单字的简单拼接
  - 理解句子结构和语法模式
  - 能记住上下文（前面说过什么）
  - 能连续说多句话表达完整意思
"""

import asyncio
import edge_tts
import json
from pathlib import Path
from typing import List, Dict

# 学习数据分层
LEARNING_DATA = {
    # 第一层：常用词组（2-4字固定搭配）
    "phrases": [
        # 数字词组
        "第一", "第二", "第三",
        "一个", "两个", "三个",
        "一些", "一点", "一下",
        
        # 时间词组
        "星期一", "星期二", "星期三", "星期天",
        "今天", "明天", "昨天",
        "早上", "中午", "晚上", "晚上好",
        "现在", "以前", "以后",
        
        # 人称词组
        "我们", "你们", "他们",
        "自己", "别人", "大家",
        
        # 常用动词词组
        "吃饭", "喝水", "睡觉", "起床",
        "上学", "回家", "去玩",
        "看书", "写字", "听歌",
        
        # 常用形容词词组
        "很好", "很大", "很小", "很多", "很少",
        "太好了", "不好", "好看", "好听",
        
        # 方位词组
        "上面", "下面", "左边", "右边",
        "前面", "后面", "里面", "外面",
        
        # 疑问词组
        "什么", "为什么", "怎么样", "在哪里",
    ],
    
    # 第二层：简单句子（主谓宾、主系表）
    "simple_sentences": [
        # 日常生活
        "我吃饭。",
        "他喝水。",
        "她睡觉。",
        "我起床了。",
        "你好吗？",
        "我很好。",
        
        # 基本动作
        "我看书。",
        "他写字。",
        "她听歌。",
        "我去学校。",
        "他回家了。",
        
        # 简单描述
        "天气很好。",
        "苹果很大。",
        "书很多。",
        "我很高兴。",
        
        # 简单疑问
        "你叫什么？",
        "这是什么？",
        "你去哪里？",
        "现在几点？",
    ],
    
    # 第三层：复杂句子（定语、状语、补语）
    "complex_sentences": [
        # 带定语
        "我看一本很好的书。",
        "他是一个好学生。",
        "这是我的书。",
        
        # 带状语
        "我慢慢地走。",
        "他很认真地写字。",
        "她早上去学校。",
        
        # 带补语
        "我吃得很饱。",
        "他写得很好。",
        "她跑得很快。",
        
        # 复合句
        "我吃完饭以后去学校。",
        "因为下雨，所以我不出去。",
        "如果你来，我很高兴。",
    ],
    
    # 第四层：连贯叙事（2-5句话，有上下文关联）
    "narratives": [
        # 自我介绍
        {
            "title": "自我介绍",
            "sentences": [
                "你好，我叫小明。",
                "我今年十岁。",
                "我喜欢看书和画画。",
                "我的梦想是成为画家。"
            ]
        },
        
        # 日常活动
        {
            "title": "我的一天",
            "sentences": [
                "今天早上我七点起床。",
                "我吃了早饭，然后去学校。",
                "在学校我学了数学和语文。",
                "下午我回家做作业。",
                "晚上我看了一会儿电视就睡觉了。"
            ]
        },
        
        # 简单故事
        {
            "title": "去公园",
            "sentences": [
                "今天天气很好。",
                "我和朋友去公园玩。",
                "我们看到很多花和树。",
                "还有小朋友在放风筝。",
                "我们玩得很开心。"
            ]
        },
        
        # 问答对话
        {
            "title": "买东西",
            "sentences": [
                "我想买一本书。",
                "请问这本书多少钱？",
                "这本书二十块钱。",
                "好的，我买了。",
                "谢谢你。"
            ]
        },
        
        # 描述事件
        {
            "title": "下雨了",
            "sentences": [
                "今天早上天气很好。",
                "中午突然下起雨来。",
                "雨下得很大。",
                "我没有带伞，被雨淋湿了。",
                "回到家我马上换了衣服。"
            ]
        }
    ]
}


class PhraseSentenceDataset:
    """词组与句子数据集生成器"""
    
    def __init__(self, output_dir: str = "phrase_sentence_data"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.voice = "zh-CN-XiaoxiaoNeural"
        self.dataset = {
            "phrases": [],
            "simple_sentences": [],
            "complex_sentences": [],
            "narratives": []
        }
        
        print(f"✓ 词组句子数据集初始化")
        print(f"  输出目录: {self.output_dir}")
        print(f"  词组数: {len(LEARNING_DATA['phrases'])}")
        print(f"  简单句: {len(LEARNING_DATA['simple_sentences'])}")
        print(f"  复杂句: {len(LEARNING_DATA['complex_sentences'])}")
        print(f"  叙事段: {len(LEARNING_DATA['narratives'])}")
    
    async def generate_phrase(self, phrase: str, index: int) -> Dict:
        """生成词组发音"""
        filename = f"phrase_{index:04d}_{phrase[:10]}.wav"
        filepath = self.output_dir / filename
        
        # 如果文件已存在，跳过生成
        if filepath.exists():
            return {
                "type": "phrase",
                "text": phrase,
                "index": index,
                "wav_path": str(filepath.relative_to(self.output_dir)),
                "char_count": len(phrase),
            }
        
        # 重试机制
        for attempt in range(3):
            try:
                communicate = edge_tts.Communicate(phrase, self.voice, rate="+0%")
                await communicate.save(str(filepath))
                break
            except Exception as e:
                if attempt < 2:
                    print(f"  重试 {attempt+1}/3: {phrase}")
                    await asyncio.sleep(1)
                else:
                    raise e
        
        await asyncio.sleep(0.1)  # 避免请求过快
        
        return {
            "type": "phrase",
            "text": phrase,
            "index": index,
            "wav_path": str(filepath.relative_to(self.output_dir)),
            "char_count": len(phrase),
        }
    
    async def generate_sentence(self, sentence: str, index: int, sentence_type: str) -> Dict:
        """生成句子发音"""
        filename = f"{sentence_type}_{index:04d}_{sentence[:10]}.wav"
        filepath = self.output_dir / filename
        
        # 如果文件已存在，跳过生成
        if filepath.exists():
            return {
                "type": sentence_type,
                "text": sentence,
                "index": index,
                "wav_path": str(filepath.relative_to(self.output_dir)),
                "char_count": len(sentence),
            }
        
        # 重试机制
        for attempt in range(3):
            try:
                communicate = edge_tts.Communicate(sentence, self.voice, rate="+0%")
                await communicate.save(str(filepath))
                break
            except Exception as e:
                if attempt < 2:
                    print(f"  重试 {attempt+1}/3: {sentence[:20]}")
                    await asyncio.sleep(2)
                else:
                    raise e
        
        await asyncio.sleep(0.15)  # 避免请求过快
        
        return {
            "type": sentence_type,
            "text": sentence,
            "index": index,
            "wav_path": str(filepath.relative_to(self.output_dir)),
            "char_count": len(sentence),
        }
    
    async def generate_narrative(self, narrative: Dict, index: int) -> Dict:
        """生成叙事段落发音（多句连贯）"""
        title = narrative["title"]
        sentences = narrative["sentences"]
        
        # 合并为完整段落
        full_text = " ".join(sentences)
        
        filename = f"narrative_{index:04d}_{title}.wav"
        filepath = self.output_dir / filename
        
        # 如果文件已存在，跳过生成
        if filepath.exists():
            return {
                "type": "narrative",
                "title": title,
                "sentences": sentences,
                "full_text": full_text,
                "index": index,
                "wav_path": str(filepath.relative_to(self.output_dir)),
                "sentence_count": len(sentences),
            }
        
        # 重试机制
        for attempt in range(3):
            try:
                communicate = edge_tts.Communicate(full_text, self.voice, rate="-5%")
                await communicate.save(str(filepath))
                break
            except Exception as e:
                if attempt < 2:
                    print(f"  重试 {attempt+1}/3: {title}")
                    await asyncio.sleep(3)
                else:
                    raise e
        
        await asyncio.sleep(0.2)  # 避免请求过快
        
        return {
            "type": "narrative",
            "title": title,
            "sentences": sentences,
            "full_text": full_text,
            "index": index,
            "wav_path": str(filepath.relative_to(self.output_dir)),
            "sentence_count": len(sentences),
        }
    
    async def generate_all(self):
        """生成完整数据集"""
        print(f"\n{'='*60}")
        print(f"开始生成词组句子数据集")
        print(f"{'='*60}\n")
        
        # 1. 生成词组
        print(f"[1/4] 生成词组...")
        for i, phrase in enumerate(LEARNING_DATA["phrases"]):
            entry = await self.generate_phrase(phrase, i)
            self.dataset["phrases"].append(entry)
            if (i + 1) % 10 == 0:
                print(f"  进度: {i+1}/{len(LEARNING_DATA['phrases'])}")
        print(f"✓ 词组完成: {len(self.dataset['phrases'])} 条\n")
        
        # 2. 生成简单句
        print(f"[2/4] 生成简单句...")
        for i, sentence in enumerate(LEARNING_DATA["simple_sentences"]):
            entry = await self.generate_sentence(sentence, i, "simple")
            self.dataset["simple_sentences"].append(entry)
        print(f"✓ 简单句完成: {len(self.dataset['simple_sentences'])} 条\n")
        
        # 3. 生成复杂句
        print(f"[3/4] 生成复杂句...")
        for i, sentence in enumerate(LEARNING_DATA["complex_sentences"]):
            entry = await self.generate_sentence(sentence, i, "complex")
            self.dataset["complex_sentences"].append(entry)
        print(f"✓ 复杂句完成: {len(self.dataset['complex_sentences'])} 条\n")
        
        # 4. 生成叙事段落
        print(f"[4/4] 生成叙事段落...")
        for i, narrative in enumerate(LEARNING_DATA["narratives"]):
            entry = await self.generate_narrative(narrative, i)
            self.dataset["narratives"].append(entry)
            print(f"  {narrative['title']}: {len(narrative['sentences'])} 句")
        print(f"✓ 叙事段落完成: {len(self.dataset['narratives'])} 段\n")
        
        # 保存索引
        index_file = self.output_dir / "dataset_index.json"
        with open(index_file, "w", encoding="utf-8") as f:
            json.dump({
                "total_phrases": len(self.dataset["phrases"]),
                "total_simple_sentences": len(self.dataset["simple_sentences"]),
                "total_complex_sentences": len(self.dataset["complex_sentences"]),
                "total_narratives": len(self.dataset["narratives"]),
                "dataset": self.dataset,
            }, f, ensure_ascii=False, indent=2)
        
        print(f"✓ 数据集生成完成！")
        print(f"  词组: {len(self.dataset['phrases'])}")
        print(f"  简单句: {len(self.dataset['simple_sentences'])}")
        print(f"  复杂句: {len(self.dataset['complex_sentences'])}")
        print(f"  叙事段: {len(self.dataset['narratives'])}")
        print(f"  索引文件: {index_file}")


async def main():
    generator = PhraseSentenceDataset()
    await generator.generate_all()


if __name__ == "__main__":
    asyncio.run(main())
