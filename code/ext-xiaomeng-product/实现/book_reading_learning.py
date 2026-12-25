"""
book_reading_learning.py — 阅读学习系统

目标：
  1. 读真实的书、文章、故事
  2. 从文本中学习词汇、句式、知识
  3. 无限上下文记忆（不限制长度）
  4. 持久化学到的知识

核心能力：
  - 读取文本文件
  - 自动分词、提取词汇
  - 学习句式模板
  - 提取知识点
  - 保存到知识库
"""

import json
import re
from pathlib import Path
from collections import defaultdict, Counter
from typing import List, Dict, Tuple, Optional


class BookReader:
    """书籍阅读器：从文本中学习"""
    
    def __init__(self, knowledge_base_path: str = "learned_knowledge.json"):
        self.knowledge_base_path = knowledge_base_path
        
        # 学到的词汇（词 -> 出现次数、上下文）
        self.vocabulary = defaultdict(lambda: {"count": 0, "contexts": []})
        
        # 学到的句子（用于理解句式）
        self.sentences = []
        
        # 学到的知识点（事实、概念、关系）
        self.knowledge_facts = []
        
        # 读过的书
        self.books_read = []
        
        # 统计
        self.total_chars = 0
        self.total_words = 0
        self.total_sentences = 0
        
        print("✓ 书籍阅读器初始化")
        
        # 加载已有知识
        self.load_knowledge()
    
    def load_knowledge(self):
        """加载已保存的知识"""
        path = Path(self.knowledge_base_path)
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            
            self.vocabulary = defaultdict(lambda: {"count": 0, "contexts": []}, data.get("vocabulary", {}))
            self.sentences = data.get("sentences", [])
            self.knowledge_facts = data.get("knowledge_facts", [])
            self.books_read = data.get("books_read", [])
            self.total_chars = data.get("total_chars", 0)
            self.total_words = data.get("total_words", 0)
            self.total_sentences = data.get("total_sentences", 0)
            
            print(f"✓ 已加载知识库")
            print(f"  词汇: {len(self.vocabulary)}")
            print(f"  句子: {len(self.sentences)}")
            print(f"  知识点: {len(self.knowledge_facts)}")
            print(f"  读过的书: {len(self.books_read)}")
    
    def save_knowledge(self):
        """保存学到的知识"""
        data = {
            "vocabulary": dict(self.vocabulary),
            "sentences": self.sentences,
            "knowledge_facts": self.knowledge_facts,
            "books_read": self.books_read,
            "total_chars": self.total_chars,
            "total_words": self.total_words,
            "total_sentences": self.total_sentences,
        }
        
        with open(self.knowledge_base_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        
        print(f"✓ 知识库已保存到 {self.knowledge_base_path}")
    
    def read_book(self, file_path: str, book_title: Optional[str] = None):
        """读一本书"""
        path = Path(file_path)
        if not path.exists():
            print(f"错误：文件不存在 {file_path}")
            return
        
        print(f"\n开始阅读: {book_title or path.name}")
        print("="*60)
        
        # 读取文本
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
        
        # 学习这本书的内容
        self._learn_from_text(text, book_title or path.name)
        
        # 记录读过的书
        self.books_read.append({
            "title": book_title or path.name,
            "path": str(path),
            "chars": len(text),
        })
        
        print(f"✓ 阅读完成: {book_title or path.name}")
        print(f"  字符数: {len(text)}")
    
    def _learn_from_text(self, text: str, source: str):
        """从文本中学习"""
        # 清理文本
        text = text.strip()
        
        # 统计字符
        self.total_chars += len(text)
        
        # 分句（按句号、问号、感叹号）
        sentences = self._split_sentences(text)
        
        for sentence in sentences:
            if len(sentence) < 2:  # 跳过太短的句子
                continue
            
            # 学习这个句子
            self._learn_sentence(sentence, source)
            self.total_sentences += 1
        
        print(f"  学到句子: {len(sentences)}")
    
    def _split_sentences(self, text: str) -> List[str]:
        """分句"""
        # 按标点符号分句
        sentences = re.split(r'[。！？\.\!\?]', text)
        
        # 清理空白
        sentences = [s.strip() for s in sentences if s.strip()]
        
        return sentences
    
    def _learn_sentence(self, sentence: str, source: str):
        """学习一个句子"""
        # 保存句子
        self.sentences.append({
            "text": sentence,
            "source": source,
            "length": len(sentence),
        })
        
        # 分词（简单贪心匹配）
        words = self._simple_segment(sentence)
        
        # 学习每个词
        for i, word in enumerate(words):
            # 记录词
            self.vocabulary[word]["count"] += 1
            
            # 保存上下文（前后各 2 个词）
            context_before = words[max(0, i-2):i]
            context_after = words[i+1:min(len(words), i+3)]
            
            context = {
                "before": context_before,
                "after": context_after,
                "sentence": sentence[:50],  # 前 50 字
            }
            
            # 限制每个词最多保存 10 个上下文
            if len(self.vocabulary[word]["contexts"]) < 10:
                self.vocabulary[word]["contexts"].append(context)
            
            self.total_words += 1
        
        # 提取知识点（简单规则）
        self._extract_knowledge(sentence, words, source)
    
    def _simple_segment(self, text: str) -> List[str]:
        """简单分词（贪心最长匹配，1-4字）"""
        words = []
        i = 0
        while i < len(text):
            # 跳过标点和空白
            if text[i] in ' \t\n，。！？；：""''（）【】《》、':
                i += 1
                continue
            
            # 尝试匹配最长词（4, 3, 2, 1字）
            matched = False
            for length in [4, 3, 2, 1]:
                if i + length <= len(text):
                    candidate = text[i:i+length]
                    # 如果已经学过这个词，或者长度 >= 2，就认为是词
                    if candidate in self.vocabulary or length >= 2:
                        words.append(candidate)
                        i += length
                        matched = True
                        break
            
            if not matched:
                # 单字
                words.append(text[i])
                i += 1
        
        return words
    
    def _extract_knowledge(self, sentence: str, words: List[str], source: str):
        """提取知识点（简单规则）"""
        # 规则 1：包含"是"的句子可能是定义
        if "是" in sentence:
            parts = sentence.split("是", 1)
            if len(parts) == 2:
                subject = parts[0].strip()
                definition = parts[1].strip()
                if len(subject) <= 10 and len(definition) <= 50:
                    self.knowledge_facts.append({
                        "type": "定义",
                        "subject": subject,
                        "content": definition,
                        "source": source,
                    })
        
        # 规则 2：包含数字的句子可能是事实
        if any(c.isdigit() for c in sentence):
            self.knowledge_facts.append({
                "type": "事实",
                "content": sentence,
                "source": source,
            })
        
        # 规则 3：包含"因为"、"所以"的句子是因果关系
        if "因为" in sentence and "所以" in sentence:
            self.knowledge_facts.append({
                "type": "因果",
                "content": sentence,
                "source": source,
            })
    
    def get_statistics(self) -> Dict:
        """获取学习统计"""
        return {
            "total_chars": self.total_chars,
            "total_words": self.total_words,
            "total_sentences": self.total_sentences,
            "unique_words": len(self.vocabulary),
            "knowledge_facts": len(self.knowledge_facts),
            "books_read": len(self.books_read),
        }
    
    def get_most_common_words(self, n: int = 20) -> List[Tuple[str, int]]:
        """获取最常见的词"""
        word_counts = [(word, data["count"]) for word, data in self.vocabulary.items()]
        word_counts.sort(key=lambda x: x[1], reverse=True)
        return word_counts[:n]
    
    def search_word(self, word: str) -> Optional[Dict]:
        """查询词汇"""
        if word in self.vocabulary:
            return dict(self.vocabulary[word])
        return None


def create_sample_books():
    """创建示例书籍"""
    sample_books = [
        {
            "title": "小红帽",
            "content": """从前有一个可爱的小女孩，大家都叫她小红帽。
有一天，妈妈让小红帽去看望生病的奶奶。
小红帽穿过森林，遇到了一只大灰狼。
大灰狼问小红帽要去哪里。
小红帽说她要去看望奶奶。
大灰狼听了以后，跑到奶奶家。
大灰狼吃掉了奶奶，然后装成奶奶的样子。
小红帽来到奶奶家，发现奶奶很奇怪。
她问奶奶为什么耳朵这么大。
大灰狼说是为了更好地听她说话。
她又问为什么眼睛这么大。
大灰狼说是为了更好地看她。
最后小红帽问为什么嘴巴这么大。
大灰狼说是为了吃掉她！
幸好猎人及时赶到，救出了小红帽和奶奶。
从此以后，小红帽再也不和陌生人说话了。"""
        },
        {
            "title": "基础知识",
            "content": """一年有十二个月。
一个星期有七天。
星期一是一周的第一天。
地球是一个行星。
太阳是一颗恒星。
月亮围绕地球转。
水在零度会结冰。
水在一百度会沸腾。
人需要吃饭才能活着。
植物需要阳光和水。
小鸟会飞。
鱼会游泳。
人类是哺乳动物。
学习是获取知识的过程。
书籍是人类进步的阶梯。
健康比金钱更重要。
时间是宝贵的。
朋友是人生的财富。"""
        },
        {
            "title": "日常对话",
            "content": """你好，很高兴认识你。
我叫小明，你叫什么名字？
我今年十岁了。
我喜欢看书和画画。
你有什么爱好吗？
我最喜欢的颜色是蓝色。
你喜欢什么颜色？
今天天气真好。
我们一起去公园玩吧。
公园里有很多花。
这些花真漂亮。
我们可以一起玩游戏。
你会踢足球吗？
我很喜欢踢足球。
放学后我们一起玩。
我家离学校很近。
走路只要十分钟。
你家在哪里？
我们可以一起回家。
明天见！"""
        },
    ]
    
    # 创建书籍目录
    books_dir = Path("sample_books")
    books_dir.mkdir(exist_ok=True)
    
    for book in sample_books:
        file_path = books_dir / f"{book['title']}.txt"
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(book["content"])
        print(f"✓ 创建示例书籍: {file_path}")
    
    return books_dir


def main():
    print("="*60)
    print("阅读学习系统")
    print("="*60)
    
    # 创建示例书籍
    print("\n[1/4] 创建示例书籍...")
    books_dir = create_sample_books()
    
    # 初始化阅读器
    print("\n[2/4] 初始化阅读器...")
    reader = BookReader()
    
    # 读所有书
    print("\n[3/4] 开始阅读书籍...")
    for book_file in sorted(books_dir.glob("*.txt")):
        reader.read_book(str(book_file))
    
    # 保存知识
    print("\n[4/4] 保存知识库...")
    reader.save_knowledge()
    
    # 显示统计
    print("\n" + "="*60)
    print("学习统计")
    print("="*60)
    stats = reader.get_statistics()
    print(f"总字符数: {stats['total_chars']}")
    print(f"总词数: {stats['total_words']}")
    print(f"总句子数: {stats['total_sentences']}")
    print(f"词汇量: {stats['unique_words']}")
    print(f"知识点: {stats['knowledge_facts']}")
    print(f"读过的书: {stats['books_read']}")
    
    # 显示最常见的词
    print("\n最常见的 20 个词:")
    for word, count in reader.get_most_common_words(20):
        print(f"  {word}: {count} 次")
    
    # 显示部分知识点
    print(f"\n部分知识点（共 {len(reader.knowledge_facts)} 个）:")
    for fact in reader.knowledge_facts[:10]:
        print(f"  [{fact['type']}] {fact.get('subject', '')} {fact['content'][:40]}")


if __name__ == "__main__":
    main()
