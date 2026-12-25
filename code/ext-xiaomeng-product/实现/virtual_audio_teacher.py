"""
virtual_audio_teacher.py — 虚拟音频教学器

功能：
  - 播放汉字发音 WAV 文件
  - 通过虚拟音频回路喂给 AudioCapture
  - 同时显示对应的文字（建立声音↔文字映射）

工作流程：
  1. 加载发音数据集索引
  2. 播放 WAV → 捕获音频 → 提取声学特征
  3. 显示对应文字 → 建立映射
  4. 重复多次增强学习
"""

import numpy as np
import json
import time
from pathlib import Path
from typing import Dict, List, Optional
from dataclasses import dataclass
import librosa


@dataclass
class TeachingItem:
    """教学项"""
    text: str           # 文字内容（一、二、三...）
    wav_path: Path      # 音频文件路径
    category: str       # 类别：single_char, homophone, phrase, sentence
    index: int          # 序号


class VirtualAudioTeacher:
    """虚拟音频教学器"""
    
    def __init__(self, dataset_dir: str = "pronunciation_data"):
        self.dataset_dir = Path(dataset_dir)
        self.index_file = self.dataset_dir / "dataset_index.json"
        
        # 加载数据集索引
        with open(self.index_file, "r", encoding="utf-8") as f:
            self.dataset = json.load(f)
        
        # 构建教学序列
        self.teaching_items: List[TeachingItem] = []
        self._build_teaching_sequence()
        
        print(f"✓ 虚拟音频教学器初始化完成")
        print(f"  数据集目录: {self.dataset_dir}")
        print(f"  教学项总数: {len(self.teaching_items)}")
    
    def _build_teaching_sequence(self):
        """构建教学序列"""
        # 1. 单字
        for item in self.dataset["single_chars"]:
            self.teaching_items.append(TeachingItem(
                text=item["char"],
                wav_path=self.dataset_dir / item["wav_path"],
                category="single_char",
                index=item["index"],
            ))
        
        # 2. 同音字组
        for item in self.dataset["homophone_groups"]:
            self.teaching_items.append(TeachingItem(
                text="".join(item["chars"]),
                wav_path=self.dataset_dir / item["wav_path"],
                category="homophone",
                index=item["group_id"],
            ))
        
        # 3. 词组
        for item in self.dataset["phrases"]:
            self.teaching_items.append(TeachingItem(
                text=item["phrase"],
                wav_path=self.dataset_dir / item["wav_path"],
                category="phrase",
                index=item["index"],
            ))
        
        # 4. 语句
        for item in self.dataset["sentences"]:
            self.teaching_items.append(TeachingItem(
                text=item["sentence"],
                wav_path=self.dataset_dir / item["wav_path"],
                category="sentence",
                index=item["index"],
            ))
    
    def load_wav(self, wav_path: Path) -> np.ndarray:
        """加载音频文件为 numpy 数组（支持 MP3/WAV）"""
        # 使用 librosa 加载，自动处理 MP3/WAV 格式
        audio, sr = librosa.load(str(wav_path), sr=16000, mono=True)
        
        # audio 已经是 float32 [-1, 1] 范围
        return audio
    
    def get_teaching_item(self, index: int) -> Optional[TeachingItem]:
        """获取指定序号的教学项"""
        if 0 <= index < len(self.teaching_items):
            return self.teaching_items[index]
        return None
    
    def get_items_by_category(self, category: str) -> List[TeachingItem]:
        """获取指定类别的教学项"""
        return [item for item in self.teaching_items if item.category == category]
    
    def play_item_to_array(self, item: TeachingItem) -> np.ndarray:
        """播放教学项并返回音频数组"""
        if not item.wav_path.exists():
            raise FileNotFoundError(f"WAV file not found: {item.wav_path}")
        
        print(f"[教学] {item.category:12s} | {item.text}")
        
        # 加载音频
        audio = self.load_wav(item.wav_path)
        
        return audio
    
    def teach_sequence(self, category: Optional[str] = None, 
                       repeat: int = 1) -> List[Dict]:
        """
        教学序列
        
        Args:
            category: 类别过滤（None=全部）
            repeat: 每项重复次数
        
        Returns:
            教学记录列表
        """
        if category:
            items = self.get_items_by_category(category)
        else:
            items = self.teaching_items
        
        records = []
        
        for item in items:
            for rep in range(repeat):
                try:
                    audio = self.play_item_to_array(item)
                    
                    record = {
                        "text": item.text,
                        "category": item.category,
                        "index": item.index,
                        "repeat": rep,
                        "audio_shape": audio.shape,
                        "audio_duration_s": len(audio) / 16000,
                        "audio": audio,  # 原始音频
                    }
                    
                    records.append(record)
                    
                    # 模拟播放延迟（实际教学时会实时播放）
                    time.sleep(0.1)
                
                except Exception as e:
                    print(f"  ✗ 失败: {e}")
        
        return records


def main():
    """测试虚拟音频教学器"""
    teacher = VirtualAudioTeacher()
    
    print("\n" + "="*60)
    print("测试：教学单字发音（前 5 个）")
    print("="*60)
    
    single_chars = teacher.get_items_by_category("single_char")[:5]
    
    for item in single_chars:
        audio = teacher.play_item_to_array(item)
        print(f"  音频长度: {len(audio)} 采样点 ({len(audio)/16000:.2f} 秒)")
        print(f"  RMS: {np.sqrt(np.mean(audio**2)):.6f}")
        print()


if __name__ == "__main__":
    main()
