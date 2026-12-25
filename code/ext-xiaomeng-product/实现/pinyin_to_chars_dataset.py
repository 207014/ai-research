"""
pinyin_to_chars_dataset.py — 拼音→汉字映射数据集

核心思路：
  - 不是"字→音"（多音字太复杂）
  - 而是"音→字"（像拼音输入法）
  - 一个读音（如 yī）对应多个同音字（一/衣/医/依...）

学习流程：
  1. 生成每个拼音的发音（yī, èr, sān...）
  2. 列出该拼音对应的所有常用字
  3. 系统听到声音 → 提取声学特征 → 关联到这组字
  4. 后续通过语境判断具体是哪个字

数据来源：
  - 常用 1500 拼音+字 组合
  - 每个拼音生成标准发音
"""

import asyncio
import edge_tts
import json
from pathlib import Path
from typing import Dict, List, Tuple

# 常用拼音→汉字映射（按使用频率排序）
# 数据来源：现代汉语常用字表 + 拼音使用频率
PINYIN_TO_CHARS = {
    # 声母 + 韵母组合，四声完整
    
    # yi 系列
    "yi1": ["一", "医", "衣", "依", "伊"],
    "yi2": ["宜", "姨", "移", "仪", "疑", "遗"],
    "yi3": ["以", "已", "椅", "蚁", "倚"],
    "yi4": ["意", "义", "易", "艺", "议", "亿", "异"],
    
    # er 系列
    "er4": ["二", "而", "儿", "耳"],
    
    # san 系列  
    "san1": ["三", "山"],
    
    # si 系列
    "si4": ["四", "是", "似", "寺", "饲"],
    
    # wu 系列
    "wu3": ["五", "伍", "武", "舞"],
    "wu2": ["无", "吴", "吾"],
    "wu4": ["物", "务", "误", "雾"],
    
    # liu 系列
    "liu4": ["六", "刘", "流", "留"],
    
    # qi 系列
    "qi1": ["七", "期", "欺", "妻"],
    "qi2": ["其", "奇", "齐", "棋"],
    "qi3": ["起", "企", "启"],
    "qi4": ["气", "器", "弃"],
    
    # ba 系列
    "ba1": ["八", "巴", "吧"],
    "ba3": ["把"],
    "ba4": ["爸", "吧"],
    
    # jiu 系列
    "jiu3": ["九", "久", "酒"],
    "jiu4": ["就", "旧"],
    
    # shi 系列
    "shi2": ["十", "时", "石", "食", "实", "识"],
    "shi4": ["是", "事", "世", "市", "式"],
    "shi3": ["使", "史"],
    
    # 人/大/天/地 等基础字
    "ren2": ["人", "仁"],
    "da4": ["大", "打"],
    "tian1": ["天", "添"],
    "di4": ["地", "第"],
    "ri4": ["日"],
    "yue4": ["月", "越", "乐"],
    "shui3": ["水"],
    "huo3": ["火"],
    "shan1": ["山", "删"],
    "mu4": ["木", "目", "母", "牧"],
    
    # 我/你/他
    "wo3": ["我"],
    "ni3": ["你"],
    "ta1": ["他", "她", "它"],
    
    # 高频字
    "de5": ["的", "得", "地"],  # 轻声
    "zhe4": ["这", "着"],
    "na4": ["那"],
    "le5": ["了"],
    "ma5": ["吗", "妈"],
    "ne5": ["呢"],
    "ba5": ["吧"],
    
    # 动词
    "lai2": ["来"],
    "qu4": ["去"],
    "shuo1": ["说"],
    "zuo4": ["做", "坐", "作"],
    "kan4": ["看"],
    "ting1": ["听"],
    "xie3": ["写"],
    "du2": ["读"],
    
    # 方位
    "shang4": ["上"],
    "xia4": ["下"],
    "zuo3": ["左"],
    "you4": ["右", "有", "又"],
    "qian2": ["前"],
    "hou4": ["后"],
    "li3": ["里"],
    "wai4": ["外"],
    
    # 常用形容词
    "hao3": ["好"],
    "xiao3": ["小"],
    "duo1": ["多"],
    "shao3": ["少"],
    "chang2": ["长"],
    "duan3": ["短"],
    "gao1": ["高"],
    "di1": ["低"],
}


class PinyinToCharsDataset:
    """拼音→汉字映射数据集生成器"""
    
    def __init__(self, output_dir: str = "pinyin_chars_data"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.voice = "zh-CN-XiaoxiaoNeural"
        self.dataset = []
        
        print(f"✓ 拼音→汉字数据集初始化")
        print(f"  输出目录: {self.output_dir}")
        print(f"  拼音总数: {len(PINYIN_TO_CHARS)}")
        total_chars = sum(len(chars) for chars in PINYIN_TO_CHARS.values())
        print(f"  汉字总数: {total_chars}")
    
    async def generate_pinyin_pronunciation(self, pinyin: str, chars: List[str], index: int) -> Dict:
        """
        生成拼音发音
        
        Args:
            pinyin: 拼音（如 yi1, er4）
            chars: 对应的汉字列表
            index: 序号
        """
        # 文件名
        filename = f"pinyin_{index:04d}_{pinyin}.wav"
        filepath = self.output_dir / filename
        
        # 生成教学文本：先念拼音，再念所有字
        # 例如："yi1，一、衣、医、依、伊"
        pinyin_display = pinyin[:-1] + " " + pinyin[-1] + " 声"  # yi1 -> yi 1 声
        chars_text = "、".join(chars)
        text = f"{pinyin_display}。{chars_text}"
        
        # 生成发音（稍慢清晰）
        communicate = edge_tts.Communicate(text, self.voice, rate="-15%")
        await communicate.save(str(filepath))
        
        return {
            "pinyin": pinyin,
            "chars": chars,
            "index": index,
            "wav_path": str(filepath.relative_to(self.output_dir)),
            "text": text,
        }
    
    async def generate_all(self):
        """生成完整数据集"""
        print(f"\n开始生成拼音发音数据集...")
        
        for i, (pinyin, chars) in enumerate(PINYIN_TO_CHARS.items()):
            entry = await self.generate_pinyin_pronunciation(pinyin, chars, i)
            self.dataset.append(entry)
            
            print(f"  [{i+1}/{len(PINYIN_TO_CHARS)}] {pinyin}: {', '.join(chars[:3])}{'...' if len(chars) > 3 else ''}")
        
        # 保存索引
        index_file = self.output_dir / "pinyin_index.json"
        with open(index_file, "w", encoding="utf-8") as f:
            json.dump({
                "total_pinyins": len(self.dataset),
                "total_chars": sum(len(entry["chars"]) for entry in self.dataset),
                "entries": self.dataset,
            }, f, ensure_ascii=False, indent=2)
        
        print(f"\n✓ 数据集生成完成！")
        print(f"  拼音: {len(self.dataset)}")
        print(f"  汉字: {sum(len(entry['chars']) for entry in self.dataset)}")
        print(f"  索引: {index_file}")


async def main():
    generator = PinyinToCharsDataset()
    await generator.generate_all()


if __name__ == "__main__":
    asyncio.run(main())
