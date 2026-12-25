"""
dialogue_pattern_learner.py — 对话模式学习器

从大量文本中学习对话模式，不使用任何硬编码规则
"""

import json
import re
from collections import defaultdict, Counter
from typing import List, Tuple, Optional
import numpy as np


class DialoguePatternLearner:
    """对话模式学习器 - 从文本中自动学习对话模式"""
    
    def __init__(self, knowledge_file: str = 'complete_knowledge.json'):
        self.knowledge_file = knowledge_file
        
        # 对话对（问-答）
        self.qa_pairs = []
        
        # 句子特征 -> 可能的回复
        self.response_patterns = defaultdict(list)
        
        # 词频统计
        self.word_freq = Counter()
        
        # 句子向量（简单词袋）
        self.sentence_vectors = {}
        
        print("✓ 对话模式学习器初始化")
    
    def learn_from_books(self):
        """从知识库中学习对话模式"""
        print("\n开始从书籍中提取对话模式...")
        
        # 加载知识库
        with open(self.knowledge_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        sentences = data.get('sentences', [])
        print(f"总句子数: {len(sentences):,}")
        
        # 第一步：识别对话句子（包含引号的）
        dialogue_sentences = []
        for sent in sentences:
            text = sent.get('text', '')
            # 检测引号（中文、英文）
            if any(q in text for q in ['"', '"', '"', "'", "'"]):
                dialogue_sentences.append(text)
        
        print(f"找到对话句子: {len(dialogue_sentences):,}")
        
        # 第二步：提取引号内的对话内容
        dialogues = []
        quote_pattern = re.compile(r'[""]([^""]+)[""]|[\'\']([^\'\'"]+)[\'\']')
        
        for sent in dialogue_sentences:
            matches = quote_pattern.findall(sent)
            for match in matches:
                content = match[0] if match[0] else match[1]
                if content and len(content) > 2:
                    dialogues.append(content.strip())
        
        print(f"提取对话内容: {len(dialogues):,} 条")
        
        # 第三步：构建对话对（连续的对话可能是一问一答）
        for i in range(len(dialogues) - 1):
            q = dialogues[i]
            a = dialogues[i + 1]
            
            # 简单过滤：问句后面跟的可能是回答
            if self._looks_like_question(q):
                self.qa_pairs.append((q, a))
                
                # 提取特征 -> 回复映射
                features = self._extract_sentence_features(q)
                self.response_patterns[features].append(a)
        
        print(f"学到对话对: {len(self.qa_pairs):,}")
        
        # 第四步：统计词频
        for dialogue in dialogues:
            words = self._tokenize(dialogue)
            self.word_freq.update(words)
        
        print(f"词汇表大小: {len(self.word_freq):,}")
        print("✓ 对话模式学习完成")
    
    def _looks_like_question(self, text: str) -> bool:
        """判断是否像问句（基于标点，不是硬编码语义）"""
        # 纯标点判断，不涉及关键词
        return '？' in text or '?' in text or text.endswith('吗')
    
    def _tokenize(self, text: str) -> List[str]:
        """简单分词（按字符）"""
        # 移除标点
        text = re.sub(r'[，。！？、；：""''（）《》【】\s]+', '', text)
        return list(text)
    
    def _extract_sentence_features(self, text: str) -> str:
        """提取句子特征（长度 + 标点类型）"""
        length_bucket = len(text) // 10  # 长度分桶
        
        # 标点特征
        has_question = '？' in text or '?' in text
        has_exclaim = '！' in text or '!' in text
        
        return f"len_{length_bucket}_q_{has_question}_e_{has_exclaim}"
    
    def _compute_sentence_similarity(self, s1: str, s2: str) -> float:
        """计算句子相似度（词袋余弦相似度）"""
        words1 = set(self._tokenize(s1))
        words2 = set(self._tokenize(s2))
        
        if not words1 or not words2:
            return 0.0
        
        intersection = len(words1 & words2)
        union = len(words1 | words2)
        
        return intersection / union if union > 0 else 0.0
    
    def generate_response(self, user_input: str) -> str:
        """生成回复 - 基于学到的模式"""
        # 特征匹配
        features = self._extract_sentence_features(user_input)
        candidates = self.response_patterns.get(features, [])
        
        if candidates:
            # 从候选中随机选一个（可以改进为基于相似度）
            import random
            return random.choice(candidates)
        
        # 如果没有特征匹配，找最相似的问句
        best_similarity = 0.0
        best_response = None
        
        for q, a in self.qa_pairs[:1000]:  # 只搜前1000个，避免太慢
            sim = self._compute_sentence_similarity(user_input, q)
            if sim > best_similarity:
                best_similarity = sim
                best_response = a
        
        if best_response and best_similarity > 0.3:
            return best_response
        
        # 实在找不到，返回最常见的回复
        if self.qa_pairs:
            import random
            return random.choice(self.qa_pairs)[1]
        
        return "我还在学习中..."
    
    def chat(self, user_input: str) -> str:
        """对话接口"""
        return self.generate_response(user_input)
    
    def save_patterns(self, output_file: str = 'dialogue_patterns.json'):
        """保存学到的模式"""
        data = {
            'qa_pairs_count': len(self.qa_pairs),
            'qa_pairs_sample': self.qa_pairs[:100],  # 只保存样本
            'vocabulary_size': len(self.word_freq),
            'top_words': self.word_freq.most_common(100),
        }
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        
        print(f"✓ 对话模式已保存到 {output_file}")


def test_dialogue_learning():
    """测试对话学习"""
    learner = DialoguePatternLearner()
    
    # 从书籍学习
    learner.learn_from_books()
    
    # 保存模式
    learner.save_patterns()
    
    # 测试对话
    print("\n" + "="*60)
    print("测试对话生成")
    print("="*60)
    
    test_inputs = [
        "你是谁？",
        "你叫什么名字？",
        "你好吗？",
        "你在做什么？",
        "能帮我吗？",
    ]
    
    for inp in test_inputs:
        response = learner.chat(inp)
        print(f"\n输入: {inp}")
        print(f"回复: {response}")


if __name__ == "__main__":
    test_dialogue_learning()
