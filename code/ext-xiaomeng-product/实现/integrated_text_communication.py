"""
integrated_text_communication.py — 集成文本交流系统

功能：
  1. 加载已读书籍的知识库（60万字，8万词）
  2. 无限上下文记忆
  3. 基于学到的知识进行对话
  4. 持久化对话历史
"""

import json
from pathlib import Path
from collections import deque
from text_understanding_generation import TextCommunication


class IntegratedTextCommunication:
    """集成文本交流系统"""
    
    def __init__(self, knowledge_path: str = "local_textbook_knowledge.json"):
        print("="*60)
        print("集成文本交流系统")
        print("="*60)
        
        # 加载学习到的知识
        self.knowledge = self._load_knowledge(knowledge_path)
        
        # 初始化交流系统
        self.comm_system = TextCommunication()
        
        # 对话历史持久化路径
        self.history_path = "conversation_history.json"
        self.conversation_history = []
        
        # 加载历史对话
        self._load_history()
        
        print("\n✅ 系统准备就绪")
        print(f"   知识库词汇: {len(self.knowledge['vocabulary']):,} 个")
        print(f"   知识库句子: {len(self.knowledge['sentences']):,} 句")
        print(f"   知识点: {len(self.knowledge['knowledge_facts']):,} 个")
        print(f"   读过的书: {len(self.knowledge['books_read'])} 本")
        print(f"   历史对话: {len(self.conversation_history)} 轮")
        print(f"   上下文记忆: 无限制")
    
    def _load_knowledge(self, path: str) -> dict:
        """加载知识库"""
        knowledge_file = Path(path)
        if knowledge_file.exists():
            with open(knowledge_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            print(f"\n✓ 已加载知识库: {path}")
            return data
        else:
            print(f"\n⚠ 知识库不存在: {path}")
            return {
                "vocabulary": {},
                "sentences": [],
                "knowledge_facts": [],
                "books_read": [],
            }
    
    def _load_history(self):
        """加载对话历史"""
        history_file = Path(self.history_path)
        if history_file.exists():
            with open(history_file, "r", encoding="utf-8") as f:
                self.conversation_history = json.load(f)
            print(f"✓ 已加载对话历史: {len(self.conversation_history)} 轮")
            
            # 恢复到上下文记忆
            for turn in self.conversation_history:
                if "user" in turn:
                    understanding = self.comm_system.understanding.understand(turn["user"])
                    self.comm_system.generation.context_memory.append(understanding)
    
    def _save_history(self):
        """保存对话历史"""
        with open(self.history_path, "w", encoding="utf-8") as f:
            json.dump(self.conversation_history, f, ensure_ascii=False, indent=2)
    
    def chat(self, user_input: str) -> str:
        """对话"""
        # 生成回复
        response = self.comm_system.chat(user_input)
        
        # 记录到历史
        self.conversation_history.append({
            "user": user_input,
            "assistant": response,
            "context_size": len(self.comm_system.generation.context_memory),
        })
        
        # 保存历史
        self._save_history()
        
        return response
    
    def tell_story(self, topic: str, length: int = 5) -> list:
        """讲故事"""
        sentences = self.comm_system.tell_story(topic, length)
        
        # 记录到历史
        self.conversation_history.append({
            "action": "tell_story",
            "topic": topic,
            "sentences": sentences,
            "context_size": len(self.comm_system.generation.context_memory),
        })
        
        self._save_history()
        
        return sentences
    
    def continue_story(self, num_sentences: int = 3) -> list:
        """继续故事"""
        continuations = []
        for _ in range(num_sentences):
            sentence = self.comm_system.continue_story()
            continuations.append(sentence)
        
        # 记录到历史
        self.conversation_history.append({
            "action": "continue_story",
            "sentences": continuations,
            "context_size": len(self.comm_system.generation.context_memory),
        })
        
        self._save_history()
        
        return continuations
    
    def get_statistics(self) -> dict:
        """获取统计信息"""
        return {
            "knowledge": {
                "vocabulary": len(self.knowledge["vocabulary"]),
                "sentences": len(self.knowledge["sentences"]),
                "facts": len(self.knowledge["knowledge_facts"]),
                "books": len(self.knowledge["books_read"]),
            },
            "conversation": {
                "history_turns": len(self.conversation_history),
                "context_memory_size": len(self.comm_system.generation.context_memory),
            },
        }
    
    def search_knowledge(self, keyword: str, max_results: int = 5) -> list:
        """搜索知识库"""
        results = []
        
        # 搜索句子
        for sentence in self.knowledge["sentences"]:
            if keyword in sentence["text"]:
                results.append({
                    "type": "句子",
                    "content": sentence["text"],
                    "source": sentence.get("source", "未知"),
                })
                if len(results) >= max_results:
                    break
        
        return results


def interactive_mode():
    """交互模式"""
    system = IntegratedTextCommunication()
    
    print("\n" + "="*60)
    print("交互模式")
    print("="*60)
    print("命令:")
    print("  输入文字 -> 对话")
    print("  /story <主题> -> 讲故事")
    print("  /continue -> 继续故事")
    print("  /stats -> 显示统计")
    print("  /search <关键词> -> 搜索知识")
    print("  /quit -> 退出")
    print("="*60)
    
    while True:
        try:
            user_input = input("\n你: ").strip()
            
            if not user_input:
                continue
            
            if user_input == "/quit":
                print("再见！")
                break
            
            elif user_input == "/stats":
                stats = system.get_statistics()
                print("\n统计信息:")
                print(f"  知识库词汇: {stats['knowledge']['vocabulary']:,}")
                print(f"  知识库句子: {stats['knowledge']['sentences']:,}")
                print(f"  知识点: {stats['knowledge']['facts']:,}")
                print(f"  读过的书: {stats['knowledge']['books']}")
                print(f"  对话轮数: {stats['conversation']['history_turns']}")
                print(f"  上下文记忆: {stats['conversation']['context_memory_size']} 句")
            
            elif user_input.startswith("/story"):
                parts = user_input.split(maxsplit=1)
                topic = parts[1] if len(parts) > 1 else "自我介绍"
                sentences = system.tell_story(topic, 5)
                print("\n系统:")
                for i, sentence in enumerate(sentences, 1):
                    print(f"  {i}. {sentence}")
            
            elif user_input == "/continue":
                sentences = system.continue_story(3)
                print("\n系统:")
                for sentence in sentences:
                    print(f"  {sentence}")
            
            elif user_input.startswith("/search"):
                parts = user_input.split(maxsplit=1)
                if len(parts) < 2:
                    print("用法: /search <关键词>")
                    continue
                keyword = parts[1]
                results = system.search_knowledge(keyword, 5)
                print(f"\n搜索 '{keyword}' 的结果:")
                if results:
                    for i, result in enumerate(results, 1):
                        print(f"  {i}. [{result['type']}] {result['content'][:50]}...")
                        print(f"     来源: {result['source']}")
                else:
                    print("  没有找到相关内容")
            
            else:
                response = system.chat(user_input)
                print(f"\n系统: {response}")
        
        except KeyboardInterrupt:
            print("\n\n再见！")
            break
        except Exception as e:
            print(f"\n错误: {e}")


def test_mode():
    """测试模式"""
    system = IntegratedTextCommunication()
    
    print("\n" + "="*60)
    print("测试文本交流能力")
    print("="*60)
    
    # 测试对话
    print("\n[1/3] 测试对话能力...")
    test_conversations = [
        "你好",
        "你是谁",
        "你读过什么书",
        "你学到了什么",
    ]
    
    for user_msg in test_conversations:
        response = system.chat(user_msg)
        print(f"\n用户: {user_msg}")
        print(f"系统: {response}")
    
    # 测试讲故事
    print("\n\n[2/3] 测试讲故事能力...")
    story = system.tell_story("去公园", 5)
    print("\n【故事】")
    for i, sentence in enumerate(story, 1):
        print(f"  {i}. {sentence}")
    
    # 测试继续故事
    print("\n\n[3/3] 测试续写故事...")
    continuations = system.continue_story(3)
    print("\n【续写】")
    for i, sentence in enumerate(continuations, len(story)+1):
        print(f"  {i}. {sentence}")
    
    # 显示统计
    print("\n" + "="*60)
    stats = system.get_statistics()
    print("最终统计:")
    print(f"  知识库: {stats['knowledge']['vocabulary']:,} 词")
    print(f"  对话: {stats['conversation']['history_turns']} 轮")
    print(f"  上下文: {stats['conversation']['context_memory_size']} 句（无限制）")
    print("="*60)


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "interactive":
        interactive_mode()
    else:
        test_mode()
