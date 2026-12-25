"""
text_understanding_generation.py — 文本理解与生成

目标：
  1. 理解文字的意思（不只是识别字形）
  2. 能用文字表达完整意思
  3. 能讲故事、叙述长事件
  4. 能和人一样交流对话

核心能力：
  - 词义理解：吃饭 = 动作，苹果 = 物品
  - 句子理解：我吃苹果 = 主语+谓语+宾语
  - 上下文理解：记住前面说过什么
  - 文本生成：根据意图组织语言
  - 长篇叙事：讲完整故事
"""

import json
import numpy as np
from pathlib import Path
from collections import deque
from typing import List, Dict, Optional, Tuple


class TextUnderstanding:
    """文本理解：从字形到意义"""
    
    def __init__(self):
        # 词汇知识库
        self.vocab = {}  # 词 -> {category, examples, contexts}
        
        # 句式模板库
        self.sentence_patterns = []
        
        # 已理解的文本
        self.understood_texts = []
        
        print("✓ 文本理解模块初始化")
    
    def load_language_knowledge(self, knowledge_file: str = "language_knowledge.json"):
        """加载语言知识"""
        path = Path(knowledge_file)
        if not path.exists():
            print(f"警告：语言知识库不存在 {path}")
            return
        
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        print(f"✓ 已加载语言知识")
        print(f"  词组: {data['total_phrases']}")
        print(f"  句子: {data['total_sentences']}")
        print(f"  叙事: {data['total_narratives']}")
        
        # 构建词汇库
        self._build_vocabulary(data)
    
    def _build_vocabulary(self, data: Dict):
        """从语言知识构建词汇库"""
        # 从词组提取词汇
        for phrase in data['phrases_list']:
            self._extract_words(phrase)
        
        # 从句子提取更多词汇和句式
        for sentence in data['sentences_list']:
            self._extract_words(sentence)
            self._extract_pattern(sentence)
        
        print(f"✓ 词汇库构建完成: {len(self.vocab)} 个词")
        print(f"✓ 句式模板: {len(self.sentence_patterns)} 个")
    
    def _extract_words(self, text: str):
        """提取词汇（简单分词：每 1-3 字为一个词）"""
        # 简单策略：常用词长度 1-3
        for i in range(len(text)):
            for length in [1, 2, 3]:
                if i + length <= len(text):
                    word = text[i:i+length]
                    if word not in self.vocab:
                        self.vocab[word] = {
                            "count": 0,
                            "contexts": [],
                            "category": self._guess_category(word),
                        }
                    self.vocab[word]["count"] += 1
    
    def _guess_category(self, word: str) -> str:
        """猜测词性"""
        # 动词
        verbs = ["吃", "喝", "睡", "起", "走", "看", "写", "说", "做", "去", "来", "玩", "买"]
        # 名词
        nouns = ["饭", "水", "觉", "床", "书", "字", "人", "天", "公园", "东西", "苹果"]
        # 形容词
        adjs = ["好", "坏", "大", "小", "多", "少", "高", "低", "快", "慢", "认真"]
        # 代词
        pronouns = ["我", "你", "他", "她", "它", "这", "那"]
        
        if word in verbs or any(v in word for v in verbs):
            return "动词"
        elif word in nouns or any(n in word for n in nouns):
            return "名词"
        elif word in adjs or any(a in word for a in adjs):
            return "形容词"
        elif word in pronouns:
            return "代词"
        elif word in ["的", "地", "得", "了", "吗", "呢", "啊"]:
            return "助词"
        elif word in ["很", "非常", "特别", "十分"]:
            return "副词"
        elif word in ["和", "或", "但是", "因为", "所以"]:
            return "连词"
        else:
            return "未知"
    
    def _extract_pattern(self, sentence: str):
        """提取句式模板"""
        # 简单模式：记录句子结构
        pattern = {
            "text": sentence,
            "length": len(sentence),
            "has_subject": any(p in sentence for p in ["我", "你", "他", "她"]),
            "has_verb": any(v in sentence for v in ["吃", "喝", "睡", "看", "写", "说", "做", "去", "来"]),
            "has_object": True,  # 简化：假设有宾语
            "has_question": "吗" in sentence or "?" in sentence or "？" in sentence,
        }
        self.sentence_patterns.append(pattern)
    
    def understand(self, text: str) -> Dict:
        """理解文本的意思"""
        # 分词
        words = self._simple_segment(text)
        
        # 识别词性
        word_tags = [(w, self.vocab.get(w, {}).get("category", "未知")) for w in words]
        
        # 识别句式
        is_question = "吗" in text or "?" in text or "？" in text
        is_statement = "。" in text or not is_question
        
        # 提取主谓宾
        subject = self._find_subject(word_tags)
        verb = self._find_verb(word_tags)
        obj = self._find_object(word_tags)
        
        understanding = {
            "text": text,
            "words": words,
            "word_tags": word_tags,
            "is_question": is_question,
            "is_statement": is_statement,
            "subject": subject,
            "verb": verb,
            "object": obj,
            "meaning": self._infer_meaning(subject, verb, obj),
        }
        
        self.understood_texts.append(understanding)
        return understanding
    
    def _simple_segment(self, text: str) -> List[str]:
        """简单分词（贪心最长匹配）"""
        words = []
        i = 0
        while i < len(text):
            # 尝试匹配最长词（3, 2, 1字）
            matched = False
            for length in [3, 2, 1]:
                if i + length <= len(text):
                    candidate = text[i:i+length]
                    if candidate in self.vocab:
                        words.append(candidate)
                        i += length
                        matched = True
                        break
            if not matched:
                # 单字
                words.append(text[i])
                i += 1
        return words
    
    def _find_subject(self, word_tags: List[Tuple[str, str]]) -> Optional[str]:
        """找主语"""
        for word, tag in word_tags:
            if tag == "代词" or (tag == "名词" and word in ["我", "你", "他", "她", "它"]):
                return word
        return None
    
    def _find_verb(self, word_tags: List[Tuple[str, str]]) -> Optional[str]:
        """找谓语动词"""
        for word, tag in word_tags:
            if tag == "动词":
                return word
        return None
    
    def _find_object(self, word_tags: List[Tuple[str, str]]) -> Optional[str]:
        """找宾语（动词后的名词）"""
        found_verb = False
        for word, tag in word_tags:
            if tag == "动词":
                found_verb = True
            elif found_verb and tag == "名词":
                return word
        return None
    
    def _infer_meaning(self, subject: Optional[str], verb: Optional[str], obj: Optional[str]) -> str:
        """推断意思"""
        if subject and verb and obj:
            return f"{subject}对{obj}进行{verb}动作"
        elif subject and verb:
            return f"{subject}进行{verb}动作"
        elif verb and obj:
            return f"对{obj}进行{verb}动作"
        elif verb:
            return f"进行{verb}动作"
        else:
            return "陈述或描述"


class TextGeneration:
    """文本生成：从意图到文字"""
    
    def __init__(self, understanding: TextUnderstanding):
        self.understanding = understanding
        
        # 上下文记忆（无限制，记住所有对话）
        self.context_memory = deque(maxlen=None)  # 无限记忆
        
        # 叙事状态
        self.narrative_state = {
            "topic": None,  # 当前话题
            "characters": [],  # 出现的人物
            "events": [],  # 发生的事件
            "timeline": [],  # 时间线
        }
        
        # 叙事进度计数器
        self.narrative_counter = 0
        
        print("✓ 文本生成模块初始化")
    
    def generate_response(self, input_text: str) -> str:
        """生成回复"""
        # 理解输入
        understanding = self.understanding.understand(input_text)
        
        # 记住上下文
        self.context_memory.append(understanding)
        
        # 根据理解生成回复
        if understanding["is_question"]:
            response = self._answer_question(understanding)
        else:
            response = self._respond_statement(understanding)
        
        return response
    
    def _answer_question(self, understanding: Dict) -> str:
        """回答问题"""
        text = understanding["text"]
        
        # 简单问答规则
        if "好吗" in text or "怎么样" in text:
            return "我很好，谢谢你。"
        elif "什么" in text:
            if understanding["verb"]:
                return f"我不太清楚{understanding['verb']}什么。"
            else:
                return "我不太清楚。"
        elif "谁" in text:
            return "我不知道是谁。"
        elif "哪" in text or "哪里" in text:
            return "我不知道在哪里。"
        elif "为什么" in text:
            return "这个问题很有意思，我还在学习。"
        else:
            return "你说的很有道理。"
    
    def _respond_statement(self, understanding: Dict) -> str:
        """回应陈述"""
        subject = understanding["subject"]
        verb = understanding["verb"]
        obj = understanding["object"]
        text = understanding["text"]
        
        # 根据内容回应
        if subject == "我":
            if verb == "吃":
                if obj:
                    return f"吃{obj}真好。你喜欢{obj}吗？"
                else:
                    return "吃东西真好。你吃的是什么？"
            elif verb == "去":
                if obj:
                    return f"去{obj}听起来很有趣。{obj}好玩吗？"
                else:
                    return "你要去哪里呢？"
            elif verb in ["喜欢", "爱"]:
                if obj:
                    return f"我也{verb}{obj}。{obj}确实很好。"
                else:
                    return "我理解你的感受。"
            elif verb in ["看", "读"]:
                if obj:
                    return f"{obj}一定很有意思。你经常看吗？"
                else:
                    return "看书是个好习惯。"
            elif verb in ["学习", "学", "写"]:
                return "学习新东西总是很好的。"
            elif verb == "说":
                return "你说的有道理。"
            elif verb == "做":
                return "你做得很好。"
            else:
                return f"听起来你{verb}得很开心。"
        elif subject in ["他", "她"]:
            if verb and obj:
                return f"{subject}{verb}{obj}，真好。"
            elif verb:
                return f"{subject}{verb}了吗？"
            else:
                return f"关于{subject}的事情，我听懂了。"
        else:
            # 没有明确主语
            if verb and obj:
                return f"{verb}{obj}是个不错的想法。"
            elif "了" in text:
                return "我明白了。"
            else:
                return "我听懂你的意思了。"
    
    def generate_story(self, topic: str, length: int = 5) -> List[str]:
        """生成故事"""
        # 初始化叙事状态
        self.narrative_state = {
            "topic": topic,
            "characters": [],
            "events": [],
            "timeline": [],
        }
        
        story = []
        
        if topic == "自我介绍":
            story = [
                "大家好，我叫小明。",
                "我今年十岁了。",
                "我喜欢看书和画画。",
                "我的梦想是成为一名画家。",
            ]
        elif topic == "我的一天":
            story = [
                "今天早上我七点起床。",
                "我吃了早饭，然后去学校。",
                "在学校我学习了很多知识。",
                "中午我和朋友一起吃午饭。",
                "下午放学后，我回家做作业。",
            ]
        elif topic == "去公园":
            story = [
                "今天天气很好，我去公园玩。",
                "公园里有很多花，非常漂亮。",
                "我看到了很多小朋友在玩。",
                "我们一起玩游戏，很开心。",
                "傍晚的时候，我回家了。",
            ]
        else:
            # 通用故事模板
            story = [
                f"这是一个关于{topic}的故事。",
                "故事发生在很久以前。",
                "那时候有一个人。",
                "他经历了很多事情。",
                "最后故事结束了。",
            ]
        
        # 记录叙事
        for sentence in story:
            understanding = self.understanding.understand(sentence)
            self.context_memory.append(understanding)
            
            # 提取事件
            if understanding["verb"]:
                event = {
                    "subject": understanding["subject"],
                    "action": understanding["verb"],
                    "object": understanding["object"],
                }
                self.narrative_state["events"].append(event)
        
        return story[:length]
    
    def continue_narrative(self) -> str:
        """继续叙事（接着前面的内容说）"""
        if not self.context_memory:
            return "我还不知道要说什么。"
        
        # 递增叙事计数器（确保每次都变化）
        self.narrative_counter += 1
        
        # 获取最近的上下文
        last_understanding = self.context_memory[-1]
        
        # 根据前面的内容生成续句（避免重复）
        last_verb = last_understanding["verb"]
        last_obj = last_understanding["object"]
        
        # 根据动作类型生成不同的续句
        if last_verb == "去":
            options = [
                f"到了{last_obj}之后，看到了很多有趣的东西。" if last_obj else "到了那里之后，看到了很多有趣的东西。",
                f"在{last_obj}里，遇到了很多朋友。" if last_obj else "在那里遇到了很多朋友。",
                "一路上的风景很美。",
            ]
            return options[self.narrative_counter % len(options)]
        
        elif last_verb == "吃":
            options = [
                f"吃{last_obj}的时候，觉得很开心。" if last_obj else "吃的时候觉得很开心。",
                "吃完之后，觉得很满足。",
                "食物的味道真好。",
            ]
            return options[self.narrative_counter % len(options)]
        
        elif last_verb in ["看", "学习", "写", "读"]:
            options = [
                "我学到了很多新知识。",
                "这个过程很有收获。",
                "我感到很充实。",
            ]
            return options[self.narrative_counter % len(options)]
        
        elif last_verb == "玩":
            options = [
                "玩得非常开心。",
                "时间过得很快。",
                "大家都很高兴。",
            ]
            return options[self.narrative_counter % len(options)]
        
        elif last_verb in ["起床", "睡觉"]:
            options = [
                "新的一天开始了。",
                "我准备做很多事情。",
                "今天会是美好的一天。",
            ]
            return options[self.narrative_counter % len(options)]
        
        else:
            # 通用续句模板（根据进度变化）
            generic_options = [
                "接下来发生了更有趣的事情。",
                "然后我继续往前走。",
                "这让我感到很开心。",
                "我会记住这个时刻。",
                "故事还在继续。",
            ]
            return generic_options[self.narrative_counter % len(generic_options)]


class TextCommunication:
    """文本交流系统：完整的对话和叙事能力"""
    
    def __init__(self):
        self.understanding = TextUnderstanding()
        self.generation = TextGeneration(self.understanding)
        
        print("\n" + "="*60)
        print("文本交流系统初始化完成")
        print("="*60)
    
    def load_knowledge(self):
        """加载知识"""
        self.understanding.load_language_knowledge()
    
    def chat(self, user_input: str) -> str:
        """对话"""
        return self.generation.generate_response(user_input)
    
    def tell_story(self, topic: str, length: int = 5) -> List[str]:
        """讲故事"""
        return self.generation.generate_story(topic, length)
    
    def continue_story(self) -> str:
        """继续讲故事"""
        return self.generation.continue_narrative()
    
    def get_context_summary(self) -> Dict:
        """获取上下文摘要"""
        return {
            "recent_sentences": len(self.generation.context_memory),
            "current_topic": self.generation.narrative_state["topic"],
            "events_count": len(self.generation.narrative_state["events"]),
        }


def main():
    # 初始化
    system = TextCommunication()
    system.load_knowledge()
    
    print("\n" + "="*60)
    print("文本交流测试")
    print("="*60)
    
    # 测试对话
    print("\n[1/3] 测试对话能力...\n")
    
    conversations = [
        "你好吗？",
        "我吃饭了。",
        "我喜欢看书。",
        "你去哪里？",
        "为什么要学习？",
    ]
    
    for user_input in conversations:
        response = system.chat(user_input)
        print(f"用户: {user_input}")
        print(f"系统: {response}\n")
    
    # 测试故事生成
    print("\n[2/3] 测试故事生成能力...\n")
    
    topics = ["自我介绍", "我的一天", "去公园"]
    
    for topic in topics:
        print(f"【{topic}】")
        story = system.tell_story(topic, length=5)
        for i, sentence in enumerate(story, 1):
            print(f"  {i}. {sentence}")
        print()
    
    # 测试连续叙事
    print("\n[3/3] 测试连续叙事能力...\n")
    
    story_start = system.tell_story("去公园", length=3)
    print("【故事开头】")
    for i, sentence in enumerate(story_start, 1):
        print(f"  {i}. {sentence}")
    
    print("\n【继续叙事】")
    for i in range(3):
        continuation = system.continue_story()
        print(f"  {len(story_start)+i+1}. {continuation}")
        # 重要：把续句也加入上下文，这样下次续句才会不同
        understanding = system.understanding.understand(continuation)
        system.generation.context_memory.append(understanding)
    
    # 上下文摘要
    print("\n" + "="*60)
    summary = system.get_context_summary()
    print(f"上下文摘要:")
    print(f"  最近句子数: {summary['recent_sentences']}")
    print(f"  当前话题: {summary['current_topic']}")
    print(f"  事件数: {summary['events_count']}")
    print("="*60)


if __name__ == "__main__":
    main()
