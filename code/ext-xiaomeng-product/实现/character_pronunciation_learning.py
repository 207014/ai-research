"""
character_pronunciation_learning.py — 字形-读音学习循环

功能：
  - 播放汉字发音 → 系统听到声音 → 提取声学特征
  - 同时显示文字 → 建立 声音↔文字 的映射
  - 重复学习，形成稳定的字形-读音关联

教学流程：
  1. 加载教学项（一、二、三...）
  2. 播放发音（虚拟音频）
  3. 系统捕获音频并提取特征（mel/F0/energy + 声学嵌入）
  4. 记录 (声学特征, 文字) 配对
  5. 重复多次，建立可检索的映射
"""

import numpy as np
import time
from pathlib import Path
from typing import List, Dict, Optional
from collections import defaultdict
import json

from virtual_audio_teacher import VirtualAudioTeacher
from speech_features import extract_features
from speech_embed import embed_audio
from audio_auto_gain import AutomaticGainControl


class CharacterPronunciationLearner:
    """字形-读音学习器"""
    
    def __init__(self, dataset_dir: str = "pronunciation_data"):
        # 虚拟音频教师
        self.teacher = VirtualAudioTeacher(dataset_dir)
        
        # AGC（保持一致的音量）
        self.agc = AutomaticGainControl(target_rms=0.05, max_gain=100.0)
        
        # 学习到的 字形→声学特征 映射
        self.char_to_acoustics: Dict[str, List[np.ndarray]] = defaultdict(list)
        
        # 学习统计
        self.total_samples = 0
        self.unique_chars = set()
        
        print(f"✓ 字形-读音学习器初始化完成")
    
    def learn_single_item(self, text: str, audio: np.ndarray) -> Dict:
        """
        学习单个教学项
        
        Args:
            text: 文字内容（如 "一"）
            audio: 音频数组 (16kHz float32)
        
        Returns:
            学习记录
        """
        # 1. AGC 增益
        audio_boosted = self.agc.process(audio)
        
        # 2. 提取声学特征（返回 tuple: mel, f0, energy）
        mel, f0, energy = extract_features(audio_boosted, sr=16000)
        
        # 3. 提取声学嵌入（128-D 声纹向量）
        embedding = embed_audio(audio_boosted, sample_rate=16000)
        
        # 4. 记录映射
        for char in text:  # 如果是词组，拆分为单字
            self.char_to_acoustics[char].append(embedding)
            self.unique_chars.add(char)
        
        self.total_samples += 1
        
        # 5. 返回学习记录
        record = {
            "text": text,
            "audio_duration_s": len(audio) / 16000,
            "raw_rms": np.sqrt(np.mean(audio ** 2)),
            "boosted_rms": np.sqrt(np.mean(audio_boosted ** 2)),
            "gain": self.agc.current_gain,
            "mel_shape": mel.shape,
            "f0_mean": f0.mean(),
            "energy_mean": energy.mean(),
            "embedding_shape": embedding.shape,
            "embedding_norm": np.linalg.norm(embedding),
        }
        
        return record
    
    def teach_category(self, category: str, repeat: int = 5):
        """
        教学指定类别
        
        Args:
            category: 'single_char', 'homophone', 'phrase', 'sentence'
            repeat: 每项重复次数
        """
        items = self.teacher.get_items_by_category(category)
        
        print(f"\n{'='*60}")
        print(f"开始教学：{category} (共 {len(items)} 项，每项重复 {repeat} 次)")
        print(f"{'='*60}\n")
        
        for idx, item in enumerate(items):
            print(f"[{idx+1}/{len(items)}] 教学: {item.text}")
            
            # 加载音频
            audio = self.teacher.play_item_to_array(item)
            
            # 重复学习
            for rep in range(repeat):
                record = self.learn_single_item(item.text, audio)
                
                if rep == 0:  # 只打印第一次的详细信息
                    print(f"  时长: {record['audio_duration_s']:.2f}s")
                    print(f"  RMS: {record['raw_rms']:.6f} → {record['boosted_rms']:.6f} (gain={record['gain']:.1f}x)")
                    print(f"  Mel: {record['mel_shape']}, F0均值: {record['f0_mean']:.1f} Hz")
                    print(f"  声学嵌入: {record['embedding_shape']}, 范数: {record['embedding_norm']:.2f}")
            
            print()
            
            # 定期报告进度
            if (idx + 1) % 10 == 0:
                self._report_progress()
    
    def _report_progress(self):
        """报告学习进度"""
        print(f"--- 进度 ---")
        print(f"  已学习样本: {self.total_samples}")
        print(f"  不同字符: {len(self.unique_chars)}")
        
        # 显示每个字的样本数
        char_counts = {char: len(samples) for char, samples in self.char_to_acoustics.items()}
        top_chars = sorted(char_counts.items(), key=lambda x: x[1], reverse=True)[:10]
        print(f"  样本最多的字: {', '.join([f'{c}({n})' for c, n in top_chars])}")
        print()
    
    def test_recognition(self, test_text: str, test_audio: np.ndarray, top_k: int = 5) -> List[tuple]:
        """
        测试识别：给定音频，返回最可能的字符
        
        Args:
            test_text: 真实文字（用于验证）
            test_audio: 测试音频
            top_k: 返回前 k 个最相似的字符
        
        Returns:
            [(char, similarity), ...] 列表
        """
        # 提取测试音频的声学嵌入
        test_audio_boosted = self.agc.process(test_audio)
        test_embedding = embed_audio(test_audio_boosted, sample_rate=16000)
        
        # 计算与所有已学字符的相似度
        similarities = []
        
        for char, embeddings in self.char_to_acoustics.items():
            # 与该字符的所有样本计算相似度，取最大值
            char_sims = []
            for emb in embeddings:
                sim = self._cosine_similarity(test_embedding, emb)
                char_sims.append(sim)
            
            max_sim = max(char_sims) if char_sims else 0.0
            similarities.append((char, max_sim))
        
        # 排序
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        # 检查是否识别正确
        top1_char = similarities[0][0] if similarities else None
        correct = (top1_char == test_text)
        
        print(f"\n[识别测试] 真实: '{test_text}' | 预测: '{top1_char}' | {'✓ 正确' if correct else '✗ 错误'}")
        print(f"  Top-{top_k}: {similarities[:top_k]}")
        
        return similarities[:top_k]
    
    def _cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        """余弦相似度"""
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        
        if norm_a < 1e-6 or norm_b < 1e-6:
            return 0.0
        
        return float(np.dot(a, b) / (norm_a * norm_b))
    
    def save_knowledge(self, output_path: str = "char_pronunciation_knowledge.json"):
        """保存学习到的知识"""
        knowledge = {
            "total_samples": self.total_samples,
            "unique_chars": list(self.unique_chars),
            "char_sample_counts": {char: len(samples) for char, samples in self.char_to_acoustics.items()},
        }
        
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(knowledge, f, ensure_ascii=False, indent=2)
        
        print(f"\n✓ 知识已保存到: {output_path}")
        print(f"  不同字符: {len(self.unique_chars)}")
        print(f"  总样本数: {self.total_samples}")


def main():
    """主教学流程"""
    learner = CharacterPronunciationLearner()
    
    # 阶段1：教学单字（重复 10 次）
    learner.teach_category("single_char", repeat=10)
    
    # 最终报告
    learner._report_progress()
    
    # 测试识别：随机选一个字测试
    print("\n" + "="*60)
    print("识别测试")
    print("="*60)
    
    # 加载测试样本
    test_items = learner.teacher.get_items_by_category("single_char")[:5]
    
    for item in test_items:
        audio = learner.teacher.play_item_to_array(item)
        learner.test_recognition(item.text, audio, top_k=3)
    
    # 保存知识
    learner.save_knowledge()


if __name__ == "__main__":
    main()
