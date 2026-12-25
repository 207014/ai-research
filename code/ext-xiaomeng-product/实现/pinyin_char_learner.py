"""
pinyin_char_learner.py — 拼音→汉字学习器

核心能力：
  - 听到声音 → 识别拼音 → 列出所有同音字
  - 就像拼音输入法的第一步
  - 建立 声学特征 ↔ 拼音 ↔ 汉字组 的完整映射

学习流程：
  1. 加载拼音发音数据集
  2. 提取每个拼音的声学嵌入（128-D）
  3. 建立 embedding → pinyin → chars 映射
  4. 测试：给定声音 → 预测拼音 → 输出所有可能的字
"""

import json
import librosa
import numpy as np
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Tuple, Optional

from audio_auto_gain import AutomaticGainControl
from speech_features import extract_features
from speech_embed import embed_audio


class PinyinCharLearner:
    """拼音→汉字学习器"""
    
    def __init__(self, dataset_dir: str = "pinyin_chars_data"):
        self.dataset_dir = Path(dataset_dir)
        
        # AGC
        self.agc = AutomaticGainControl(target_rms=0.05, max_gain=50.0)
        
        # 学习数据
        self.pinyin_to_embeddings: Dict[str, List[np.ndarray]] = defaultdict(list)
        self.pinyin_to_chars: Dict[str, List[str]] = {}
        self.all_pinyins = set()
        
        # 统计
        self.total_samples = 0
        
        print(f"✓ 拼音→汉字学习器初始化完成")
    
    def load_dataset(self):
        """加载拼音数据集索引"""
        index_file = self.dataset_dir / "pinyin_index.json"
        
        if not index_file.exists():
            raise FileNotFoundError(f"索引文件不存在: {index_file}")
        
        with open(index_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        self.dataset = data["entries"]
        
        print(f"\n✓ 数据集已加载")
        print(f"  拼音数: {len(self.dataset)}")
        print(f"  汉字数: {data['total_chars']}")
    
    def learn_pinyin(self, pinyin: str, chars: List[str], wav_path: str) -> Dict:
        """
        学习单个拼音的发音
        
        Args:
            pinyin: 拼音（如 yi1）
            chars: 对应的汉字列表
            wav_path: 音频文件路径
        """
        # 1. 加载音频
        audio_path = self.dataset_dir / wav_path
        audio, sr = librosa.load(str(audio_path), sr=16000, mono=True)
        
        # 2. AGC 增益
        audio_boosted = self.agc.process(audio)
        
        # 3. 提取声学特征
        mel, f0, energy = extract_features(audio_boosted, sr=16000)
        
        # 4. 提取声学嵌入（128-D）
        embedding = embed_audio(audio_boosted, sample_rate=16000)
        
        # 5. 记录映射
        self.pinyin_to_embeddings[pinyin].append(embedding)
        self.pinyin_to_chars[pinyin] = chars
        self.all_pinyins.add(pinyin)
        
        self.total_samples += 1
        
        return {
            "pinyin": pinyin,
            "chars": chars,
            "audio_duration_s": len(audio) / 16000,
            "raw_rms": np.sqrt(np.mean(audio ** 2)),
            "boosted_rms": np.sqrt(np.mean(audio_boosted ** 2)),
            "mel_shape": mel.shape,
            "f0_mean": f0.mean(),
            "energy_mean": energy.mean(),
            "embedding_shape": embedding.shape,
        }
    
    def learn_all(self, repeat: int = 5):
        """
        学习所有拼音（每个重复多次）
        
        Args:
            repeat: 每个拼音重复学习次数
        """
        print(f"\n{'='*60}")
        print(f"开始学习拼音→汉字映射 (每个拼音重复 {repeat} 次)")
        print(f"{'='*60}\n")
        
        total_entries = len(self.dataset)
        
        for idx, entry in enumerate(self.dataset, 1):
            pinyin = entry["pinyin"]
            chars = entry["chars"]
            wav_path = entry["wav_path"]
            
            print(f"[{idx}/{total_entries}] {pinyin}: {', '.join(chars)}")
            
            # 重复学习
            for rep in range(repeat):
                record = self.learn_pinyin(pinyin, chars, wav_path)
                
                if rep == 0:  # 只打印第一次的详细信息
                    print(f"  时长: {record['audio_duration_s']:.2f}s")
                    print(f"  RMS: {record['raw_rms']:.6f} → {record['boosted_rms']:.6f}")
                    print(f"  Mel: {record['mel_shape']}, F0均值: {record['f0_mean']:.1f} Hz")
                    print(f"  声学嵌入: {record['embedding_shape']}")
            
            # 进度报告
            if idx % 10 == 0:
                print(f"\n--- 进度 ---")
                print(f"  已学习拼音: {len(self.all_pinyins)}")
                print(f"  总样本数: {self.total_samples}\n")
    
    def recognize_pinyin(self, audio: np.ndarray, top_k: int = 3) -> List[Tuple[str, float, List[str]]]:
        """
        识别拼音并返回对应的汉字
        
        Args:
            audio: 音频数据（16kHz）
            top_k: 返回前 k 个最相似的拼音
        
        Returns:
            [(pinyin, similarity, [chars]), ...]
        """
        # 1. AGC 增益
        audio_boosted = self.agc.process(audio)
        
        # 2. 提取测试音频的声学嵌入
        test_embedding = embed_audio(audio_boosted, sample_rate=16000)
        
        # 3. 与所有拼音的嵌入计算相似度
        similarities = []
        
        for pinyin, embeddings in self.pinyin_to_embeddings.items():
            # 计算与该拼音所有样本的平均相似度
            sims = [np.dot(test_embedding, emb) for emb in embeddings]
            avg_sim = np.mean(sims)
            
            chars = self.pinyin_to_chars[pinyin]
            similarities.append((pinyin, avg_sim, chars))
        
        # 4. 按相似度排序
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        return similarities[:top_k]
    
    def test_recognition(self, sample_count: int = 10):
        """
        测试识别准确率
        
        Args:
            sample_count: 测试样本数
        """
        print(f"\n{'='*60}")
        print(f"拼音识别测试")
        print(f"{'='*60}\n")
        
        correct = 0
        total = 0
        
        test_samples = self.dataset[:sample_count]
        
        for entry in test_samples:
            pinyin = entry["pinyin"]
            chars = entry["chars"]
            wav_path = entry["wav_path"]
            
            # 加载音频
            audio_path = self.dataset_dir / wav_path
            audio, _ = librosa.load(str(audio_path), sr=16000, mono=True)
            
            # 识别
            results = self.recognize_pinyin(audio, top_k=3)
            predicted_pinyin, similarity, predicted_chars = results[0]
            
            is_correct = predicted_pinyin == pinyin
            if is_correct:
                correct += 1
            total += 1
            
            status = "✓ 正确" if is_correct else "✗ 错误"
            print(f"[测试 {total}] 真实: {pinyin} ({', '.join(chars[:3])}) | 预测: {predicted_pinyin} ({', '.join(predicted_chars[:3])}) | {status}")
            print(f"  相似度: {similarity:.4f}")
            print(f"  Top-3: {[(p, f'{s:.4f}') for p, s, _ in results]}")
        
        accuracy = correct / total if total > 0 else 0.0
        print(f"\n识别准确率: {correct}/{total} = {accuracy*100:.1f}%")
    
    def save_knowledge(self, output_file: str = "pinyin_char_knowledge.json"):
        """保存学习的知识"""
        knowledge = {
            "total_pinyins": len(self.all_pinyins),
            "total_samples": self.total_samples,
            "pinyin_to_chars": self.pinyin_to_chars,
            "pinyins": list(self.all_pinyins),
        }
        
        output_path = Path(output_file)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(knowledge, f, ensure_ascii=False, indent=2)
        
        print(f"\n✓ 知识已保存到: {output_path}")
        print(f"  拼音总数: {len(self.all_pinyins)}")
        print(f"  样本总数: {self.total_samples}")


def main():
    learner = PinyinCharLearner(dataset_dir="pinyin_chars_data")
    
    # 加载数据集
    learner.load_dataset()
    
    # 学习所有拼音（每个重复 5 次）
    learner.learn_all(repeat=5)
    
    # 测试识别
    learner.test_recognition(sample_count=15)
    
    # 保存知识
    learner.save_knowledge()


if __name__ == "__main__":
    main()
