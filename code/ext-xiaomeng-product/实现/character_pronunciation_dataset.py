"""
character_pronunciation_dataset.py — 汉字发音数据集生成器

功能：
  - 生成常用汉字的标准发音（edge-tts）
  - 包含：单字、同音字组、常用词组、示例语句
  - 输出：字形 + 拼音 + WAV 文件

教学顺序：
  1. 单字发音：一 yī、二 èr、三 sān...
  2. 同音字：一/衣/医/依 (yī)、是/十/时 (shí)
  3. 词组：一二、星期一、第一名
  4. 语句：这是第一个、我要一杯水
"""

import asyncio
import edge_tts
import os
from pathlib import Path
from typing import List, Dict, Tuple
import json

# 常用汉字分级（从简单到复杂）
LEVEL1_CHARS = [
    # 数字（10个）
    "一", "二", "三", "四", "五", "六", "七", "八", "九", "十",
    # 基础字（20个）
    "人", "大", "天", "地", "日", "月", "水", "火", "山", "木",
    "手", "口", "目", "耳", "心", "我", "你", "他", "是", "的",
]

# 同音字组（用于区分上下文）
HOMOPHONE_GROUPS = [
    ("一", "衣", "医", "依"),  # yī
    ("是", "十", "时", "石"),  # shí
    ("不", "步", "布"),  # bù
    ("大", "打"),  # dà
    ("人", "仁"),  # rén
]

# 常用词组（2-3字）
COMMON_PHRASES = [
    "一二", "二十", "三十", "星期一", "第一", "一个", "一天",
    "大人", "人口", "日子", "月亮", "山水", "木头", "手机",
    "是的", "不是", "你好", "我的", "他的",
]

# 示例语句（完整意思）
EXAMPLE_SENTENCES = [
    "这是第一个",
    "我要一杯水",
    "今天星期一",
    "你好吗",
    "天气很好",
    "一二三四五",
    "我是一个人",
    "大山和大海",
]


class CharacterPronunciationDataset:
    """汉字发音数据集生成器"""
    
    def __init__(self, output_dir: str = "pronunciation_data"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # 使用中文女声
        self.voice = "zh-CN-XiaoxiaoNeural"  # 清晰标准的女声
        
        self.dataset = {
            "single_chars": [],
            "homophone_groups": [],
            "phrases": [],
            "sentences": [],
        }
    
    async def generate_single_char(self, char: str, index: int) -> Dict:
        """生成单字发音"""
        filename = f"char_{index:04d}_{char}.wav"
        filepath = self.output_dir / "single_chars" / filename
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        # 生成发音（重复3次，增加学习样本）
        text = f"{char}。{char}。{char}"
        
        communicate = edge_tts.Communicate(text, self.voice, rate="-10%")  # 稍慢清晰
        await communicate.save(str(filepath))
        
        return {
            "char": char,
            "index": index,
            "wav_path": str(filepath.relative_to(self.output_dir)),
            "text": text,
        }
    
    async def generate_homophone_group(self, chars: Tuple[str, ...], group_id: int) -> Dict:
        """生成同音字组发音"""
        filename = f"homo_{group_id:03d}_{''.join(chars)}.wav"
        filepath = self.output_dir / "homophones" / filename
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        # 每个字单独念，帮助区分
        text = "、".join(chars) + "。"
        
        communicate = edge_tts.Communicate(text, self.voice, rate="-20%")
        await communicate.save(str(filepath))
        
        return {
            "chars": list(chars),
            "group_id": group_id,
            "wav_path": str(filepath.relative_to(self.output_dir)),
            "text": text,
        }
    
    async def generate_phrase(self, phrase: str, index: int) -> Dict:
        """生成词组发音"""
        filename = f"phrase_{index:04d}_{phrase}.wav"
        filepath = self.output_dir / "phrases" / filename
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        # 重复2次
        text = f"{phrase}。{phrase}"
        
        communicate = edge_tts.Communicate(text, self.voice)
        await communicate.save(str(filepath))
        
        return {
            "phrase": phrase,
            "index": index,
            "wav_path": str(filepath.relative_to(self.output_dir)),
            "text": text,
        }
    
    async def generate_sentence(self, sentence: str, index: int) -> Dict:
        """生成语句发音"""
        filename = f"sent_{index:04d}.wav"
        filepath = self.output_dir / "sentences" / filename
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        text = sentence
        
        communicate = edge_tts.Communicate(text, self.voice)
        await communicate.save(str(filepath))
        
        return {
            "sentence": sentence,
            "index": index,
            "wav_path": str(filepath.relative_to(self.output_dir)),
            "text": text,
        }
    
    async def generate_all(self):
        """生成完整数据集"""
        print(f"开始生成汉字发音数据集...")
        print(f"输出目录: {self.output_dir}")
        
        # 1. 单字发音
        print(f"\n[1/4] 生成单字发音 ({len(LEVEL1_CHARS)} 个)...")
        for i, char in enumerate(LEVEL1_CHARS):
            entry = await self.generate_single_char(char, i)
            self.dataset["single_chars"].append(entry)
            print(f"  {i+1}/{len(LEVEL1_CHARS)}: {char}")
        
        # 2. 同音字组
        print(f"\n[2/4] 生成同音字组 ({len(HOMOPHONE_GROUPS)} 组)...")
        for i, group in enumerate(HOMOPHONE_GROUPS):
            entry = await self.generate_homophone_group(group, i)
            self.dataset["homophone_groups"].append(entry)
            print(f"  {i+1}/{len(HOMOPHONE_GROUPS)}: {''.join(group)}")
        
        # 3. 词组
        print(f"\n[3/4] 生成词组 ({len(COMMON_PHRASES)} 个)...")
        for i, phrase in enumerate(COMMON_PHRASES):
            entry = await self.generate_phrase(phrase, i)
            self.dataset["phrases"].append(entry)
            print(f"  {i+1}/{len(COMMON_PHRASES)}: {phrase}")
        
        # 4. 语句
        print(f"\n[4/4] 生成语句 ({len(EXAMPLE_SENTENCES)} 句)...")
        for i, sentence in enumerate(EXAMPLE_SENTENCES):
            entry = await self.generate_sentence(sentence, i)
            self.dataset["sentences"].append(entry)
            print(f"  {i+1}/{len(EXAMPLE_SENTENCES)}: {sentence}")
        
        # 保存索引
        index_file = self.output_dir / "dataset_index.json"
        with open(index_file, "w", encoding="utf-8") as f:
            json.dump(self.dataset, f, ensure_ascii=False, indent=2)
        
        print(f"\n✓ 数据集生成完成！")
        print(f"  单字: {len(self.dataset['single_chars'])}")
        print(f"  同音字组: {len(self.dataset['homophone_groups'])}")
        print(f"  词组: {len(self.dataset['phrases'])}")
        print(f"  语句: {len(self.dataset['sentences'])}")
        print(f"  索引: {index_file}")


async def main():
    generator = CharacterPronunciationDataset()
    await generator.generate_all()


if __name__ == "__main__":
    asyncio.run(main())
