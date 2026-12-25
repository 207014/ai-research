"""
language_learner.py — 语言学习器

目标：
  1. 学会词组是固定搭配，不是单字拼接
  2. 理解句子结构（主谓宾、定状补）
  3. 记住上下文（前面说过什么）
  4. 能连续说多句话表达完整意思

学习层次：
  - 词组层：星期一 ≠ 星期 + 一
  - 句子层：我吃饭 = 主语 + 谓语 + 宾语
  - 段落层：多句话有时序关系和指代关系
  - 对话层：问答匹配、上下文连贯
"""

import json
import librosa
import numpy as np
from pathlib import Path
from collections import defaultdict, deque
from typing import Dict, List, Tuple, Optional

from audio_auto_gain import AutomaticGainControl
from speech_features import extract_features
from speech_embed import embed_audio


class LanguageLearner:
    """语言学习器：词组→句子→段落→对话"""
    
    def __init__(self, dataset_dir: str = "phrase_sentence_data"):
        self.dataset_dir = Path(dataset_dir)
        
        # AGC
        self.agc = AutomaticGainControl(target_rms=0.05, max_gain=50.0)
        
        # 学习的知识
        self.phrases = {}  # 词组 -> 声学嵌入列表
        self.sentences = {}  # 句子 -> 声学嵌入列表
        self.narratives = {}  # 标题 -> 叙事信息
        
        # 上下文记忆（短期工作记忆）
        self.context_window = deque(maxlen=10)  # 最近 10 句话
        self.current_topic = None  # 当前话题
        
        # 统计
        self.total_phrases_learned = 0
        self.total_sentences_learned = 0
        self.total_narratives_learned = 0
        
        print(f"✓ 语言学习器初始化完成")
    
    def load_dataset(self):
        """加载数据集索引"""
        index_file = self.dataset_dir / "dataset_index.json"
        
        if not index_file.exists():
            raise FileNotFoundError(f"索引文件不存在: {index_file}")
        
        with open(index_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        self.dataset = data["dataset"]
        
        print(f"\n✓ 数据集已加载")
        print(f"  词组: {data['total_phrases']}")
        print(f"  简单句: {data['total_simple_sentences']}")
        print(f"  复杂句: {data['total_complex_sentences']}")
        print(f"  叙事段: {data['total_narratives']}")
    
    def learn_phrase(self, text: str, audio: np.ndarray) -> Dict:
        """
        学习词组
        
        Args:
            text: 词组文本
            audio: 音频数据
        """
        # AGC 增益
        audio_boosted = self.agc.process(audio)
        
        # 提取特征
        mel, f0, energy = extract_features(audio_boosted, sr=16000)
        embedding = embed_audio(audio_boosted, sample_rate=16000)
        
        # 记录
        if text not in self.phrases:
            self.phrases[text] = []
        self.phrases[text].append(embedding)
        
        self.total_phrases_learned += 1
        
        return {
            "text": text,
            "type": "phrase",
            "char_count": len(text),
            "embedding_shape": embedding.shape,
        }
    
    def learn_sentence(self, text: str, audio: np.ndarray, sentence_type: str) -> Dict:
        """
        学习句子
        
        Args:
            text: 句子文本
            audio: 音频数据
            sentence_type: 句子类型（simple/complex）
        """
        # AGC 增益
        audio_boosted = self.agc.process(audio)
        
        # 提取特征
        mel, f0, energy = extract_features(audio_boosted, sr=16000)
        embedding = embed_audio(audio_boosted, sample_rate=16000)
        
        # 记录
        if text not in self.sentences:
            self.sentences[text] = {
                "type": sentence_type,
                "embeddings": [],
                "char_count": len(text),
            }
        self.sentences[text]["embeddings"].append(embedding)
        
        self.total_sentences_learned += 1
        
        return {
            "text": text,
            "type": sentence_type,
            "char_count": len(text),
            "embedding_shape": embedding.shape,
        }
    
    def learn_narrative(self, title: str, sentences: List[str], audio: np.ndarray) -> Dict:
        """
        学习叙事段落（多句连贯）
        
        Args:
            title: 标题
            sentences: 句子列表
            audio: 完整音频数据
        """
        # AGC 增益
        audio_boosted = self.agc.process(audio)
        
        # 提取整体特征
        mel, f0, energy = extract_features(audio_boosted, sr=16000)
        embedding = embed_audio(audio_boosted, sample_rate=16000)
        
        # 记录叙事结构
        self.narratives[title] = {
            "sentences": sentences,
            "sentence_count": len(sentences),
            "full_text": " ".join(sentences),
            "embedding": embedding,
            "mel_shape": mel.shape,
        }
        
        self.total_narratives_learned += 1
        
        return {
            "title": title,
            "type": "narrative",
            "sentence_count": len(sentences),
            "embedding_shape": embedding.shape,
        }
    
    def learn_all(self, repeat_phrases: int = 3, repeat_sentences: int = 3, repeat_narratives: int = 3):
        """
        学习完整数据集
        
        Args:
            repeat_phrases: 词组重复次数
            repeat_sentences: 句子重复次数
            repeat_narratives: 叙事重复次数
        """
        print(f"\n{'='*60}")
        print(f"开始语言学习")
        print(f"{'='*60}\n")
        
        # 1. 学习词组
        print(f"[1/4] 学习词组...")
        for entry in self.dataset["phrases"]:
            text = entry["text"]
            wav_path = self.dataset_dir / entry["wav_path"]
            
            audio, _ = librosa.load(str(wav_path), sr=16000, mono=True)
            
            for _ in range(repeat_phrases):
                self.learn_phrase(text, audio)
        
        print(f"✓ 词组学习完成: {len(self.phrases)} 个不同词组，{self.total_phrases_learned} 个样本\n")
        
        # 2. 学习简单句
        print(f"[2/4] 学习简单句...")
        for entry in self.dataset["simple_sentences"]:
            text = entry["text"]
            wav_path = self.dataset_dir / entry["wav_path"]
            
            audio, _ = librosa.load(str(wav_path), sr=16000, mono=True)
            
            for _ in range(repeat_sentences):
                self.learn_sentence(text, audio, "simple")
        
        print(f"✓ 简单句学习完成: {len([s for s in self.sentences.values() if s['type'] == 'simple'])} 个句子\n")
        
        # 3. 学习复杂句
        print(f"[3/4] 学习复杂句...")
        for entry in self.dataset["complex_sentences"]:
            text = entry["text"]
            wav_path = self.dataset_dir / entry["wav_path"]
            
            audio, _ = librosa.load(str(wav_path), sr=16000, mono=True)
            
            for _ in range(repeat_sentences):
                self.learn_sentence(text, audio, "complex")
        
        print(f"✓ 复杂句学习完成: {len([s for s in self.sentences.values() if s['type'] == 'complex'])} 个句子\n")
        
        # 4. 学习叙事段落
        print(f"[4/4] 学习叙事段落...")
        for entry in self.dataset["narratives"]:
            title = entry["title"]
            sentences = entry["sentences"]
            wav_path = self.dataset_dir / entry["wav_path"]
            
            audio, _ = librosa.load(str(wav_path), sr=16000, mono=True)
            
            for _ in range(repeat_narratives):
                record = self.learn_narrative(title, sentences, audio)
                if _ == 0:
                    print(f"  {title}: {record['sentence_count']} 句")
        
        print(f"✓ 叙事段落学习完成: {len(self.narratives)} 段\n")
    
    def recognize_phrase(self, audio: np.ndarray, top_k: int = 3) -> List[Tuple[str, float]]:
        """识别词组"""
        audio_boosted = self.agc.process(audio)
        test_embedding = embed_audio(audio_boosted, sample_rate=16000)
        
        similarities = []
        for phrase, embeddings in self.phrases.items():
            sims = [np.dot(test_embedding, emb) for emb in embeddings]
            avg_sim = np.mean(sims)
            similarities.append((phrase, avg_sim))
        
        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:top_k]
    
    def recognize_sentence(self, audio: np.ndarray, top_k: int = 3) -> List[Tuple[str, float, str]]:
        """识别句子（返回：文本、相似度、类型）"""
        audio_boosted = self.agc.process(audio)
        test_embedding = embed_audio(audio_boosted, sample_rate=16000)
        
        similarities = []
        for text, info in self.sentences.items():
            embeddings = info["embeddings"]
            sims = [np.dot(test_embedding, emb) for emb in embeddings]
            avg_sim = np.mean(sims)
            similarities.append((text, avg_sim, info["type"]))
        
        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:top_k]
    
    def recognize_narrative(self, audio: np.ndarray, top_k: int = 3) -> List[Tuple[str, float, List[str]]]:
        """识别叙事段落（返回：标题、相似度、句子列表）"""
        audio_boosted = self.agc.process(audio)
        test_embedding = embed_audio(audio_boosted, sample_rate=16000)
        
        similarities = []
        for title, info in self.narratives.items():
            embedding = info["embedding"]
            sim = np.dot(test_embedding, embedding)
            similarities.append((title, sim, info["sentences"]))
        
        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:top_k]
    
    def test_recognition(self):
        """测试识别准确率"""
        print(f"\n{'='*60}")
        print(f"语言识别测试")
        print(f"{'='*60}\n")
        
        # 测试词组
        print(f"[1/3] 测试词组识别...")
        correct = 0
        total = 0
        test_samples = self.dataset["phrases"][:10]
        
        for entry in test_samples:
            text = entry["text"]
            wav_path = self.dataset_dir / entry["wav_path"]
            audio, _ = librosa.load(str(wav_path), sr=16000, mono=True)
            
            results = self.recognize_phrase(audio, top_k=3)
            predicted = results[0][0]
            
            is_correct = predicted == text
            if is_correct:
                correct += 1
            total += 1
            
            status = "✓" if is_correct else "✗"
            print(f"  {status} 真实: {text} | 预测: {predicted} | 相似度: {results[0][1]:.4f}")
        
        print(f"词组识别准确率: {correct}/{total} = {correct/total*100:.1f}%\n")
        
        # 测试句子
        print(f"[2/3] 测试句子识别...")
        correct = 0
        total = 0
        test_samples = self.dataset["simple_sentences"][:5] + self.dataset["complex_sentences"][:5]
        
        for entry in test_samples:
            text = entry["text"]
            wav_path = self.dataset_dir / entry["wav_path"]
            audio, _ = librosa.load(str(wav_path), sr=16000, mono=True)
            
            results = self.recognize_sentence(audio, top_k=3)
            predicted, sim, stype = results[0]
            
            is_correct = predicted == text
            if is_correct:
                correct += 1
            total += 1
            
            status = "✓" if is_correct else "✗"
            print(f"  {status} 真实: {text[:20]}... | 预测: {predicted[:20]}... | {sim:.4f}")
        
        print(f"句子识别准确率: {correct}/{total} = {correct/total*100:.1f}%\n")
        
        # 测试叙事
        print(f"[3/3] 测试叙事段落识别...")
        correct = 0
        total = 0
        
        for entry in self.dataset["narratives"]:
            title = entry["title"]
            wav_path = self.dataset_dir / entry["wav_path"]
            audio, _ = librosa.load(str(wav_path), sr=16000, mono=True)
            
            results = self.recognize_narrative(audio, top_k=3)
            predicted_title, sim, sentences = results[0]
            
            is_correct = predicted_title == title
            if is_correct:
                correct += 1
            total += 1
            
            status = "✓" if is_correct else "✗"
            print(f"  {status} 真实: {title} | 预测: {predicted_title} | {sim:.4f}")
            if is_correct:
                print(f"      包含 {len(sentences)} 句话")
        
        print(f"叙事识别准确率: {correct}/{total} = {correct/total*100:.1f}%\n")
    
    def save_knowledge(self, output_file: str = "language_knowledge.json"):
        """保存语言知识"""
        knowledge = {
            "total_phrases": len(self.phrases),
            "total_sentences": len(self.sentences),
            "total_narratives": len(self.narratives),
            "phrases_list": list(self.phrases.keys()),
            "sentences_list": list(self.sentences.keys()),
            "narratives_list": list(self.narratives.keys()),
        }
        
        output_path = Path(output_file)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(knowledge, f, ensure_ascii=False, indent=2)
        
        print(f"✓ 语言知识已保存到: {output_path}")
        print(f"  词组: {len(self.phrases)}")
        print(f"  句子: {len(self.sentences)}")
        print(f"  叙事: {len(self.narratives)}")


def main():
    learner = LanguageLearner(dataset_dir="phrase_sentence_data")
    
    # 加载数据集
    learner.load_dataset()
    
    # 学习所有内容
    learner.learn_all(repeat_phrases=3, repeat_sentences=3, repeat_narratives=3)
    
    # 测试识别
    learner.test_recognition()
    
    # 保存知识
    learner.save_knowledge()


if __name__ == "__main__":
    main()
