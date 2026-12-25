"""
reading_to_cognition.py — 阅读连接到认知系统

让他像人一样一个字一个字读书，自己领悟语言
"""

import json
import time
from pathlib import Path
from typing import Optional


class ReadingToCognition:
    """阅读到认知的连接器"""
    
    def __init__(self, knowledge_file: str = 'complete_knowledge.json'):
        self.knowledge_file = knowledge_file
        
        # 阅读状态
        self.current_book = None
        self.current_position = 0
        self.total_chars_read = 0
        
        # 加载已读的书
        self.sentences = []
        self._load_knowledge()
        
        print(f"✓ 阅读认知系统初始化")
        print(f"  已有句子: {len(self.sentences):,}")
    
    def _load_knowledge(self):
        """加载知识库"""
        try:
            with open(self.knowledge_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            self.sentences = data.get('sentences', [])
        except FileNotFoundError:
            print(f"  知识库文件不存在: {self.knowledge_file}")
            self.sentences = []
    
    def read_character_by_character(self, text: str, callback=None):
        """
        一个字一个字读
        
        Args:
            text: 要读的文本
            callback: 每读一个字的回调函数 callback(char, position)
        """
        for i, char in enumerate(text):
            # 跳过空白
            if char.strip():
                # 让认知系统处理这个字
                if callback:
                    callback(char, i)
                
                self.total_chars_read += 1
    
    def read_sentence_by_sentence(self, max_sentences: Optional[int] = None):
        """
        一句一句读已有的句子
        
        Args:
            max_sentences: 最多读多少句，None 表示全部
        """
        sentences_to_read = self.sentences[:max_sentences] if max_sentences else self.sentences
        
        print(f"\n开始阅读 {len(sentences_to_read):,} 句话...")
        print("="*60)
        
        for i, sentence_obj in enumerate(sentences_to_read, 1):
            text = sentence_obj.get('text', '')
            
            if not text.strip():
                continue
            
            # 显示进度
            if i % 10000 == 0:
                print(f"[{i:,}/{len(sentences_to_read):,}] 已读 {self.total_chars_read:,} 字")
            
            # 一个字一个字读这句话
            self.read_character_by_character(
                text,
                callback=lambda char, pos: self._process_character(char)
            )
        
        print(f"\n✓ 阅读完成")
        print(f"  总共读了: {self.total_chars_read:,} 字")
    
    def _process_character(self, char: str):
        """
        处理单个字符
        
        这里应该连接到 DN-Growth 认知核心
        让神经系统自己处理这个字
        """
        # TODO: 连接到 AgentCore，让神经系统处理
        pass
    
    def interactive_reading(self):
        """交互式阅读 - 显示正在读的内容"""
        print("\n" + "="*60)
        print("交互式阅读模式")
        print("="*60)
        print("他会一句一句读书，你可以看到他在读什么")
        print("按 Ctrl+C 停止")
        print("="*60)
        
        try:
            for i, sentence_obj in enumerate(self.sentences, 1):
                text = sentence_obj.get('text', '')
                
                if not text.strip():
                    continue
                
                # 显示正在读的句子
                print(f"\n[第 {i:,} 句] {text}")
                
                # 一个字一个字读
                for char in text:
                    if char.strip():
                        self._process_character(char)
                        self.total_chars_read += 1
                
                # 稍微延迟，让用户看到
                time.sleep(0.1)
                
                # 每 50 句显示统计
                if i % 50 == 0:
                    print(f"\n>>> 已读 {i:,} 句，共 {self.total_chars_read:,} 字")
        
        except KeyboardInterrupt:
            print(f"\n\n✓ 阅读中断")
            print(f"  已读: {self.total_chars_read:,} 字")


def main():
    """测试阅读"""
    reader = ReadingToCognition()
    
    # 先读 1000 句测试
    print("\n测试：读前 1000 句")
    reader.read_sentence_by_sentence(max_sentences=1000)
    
    print(f"\n统计:")
    print(f"  总字符: {reader.total_chars_read:,}")


if __name__ == "__main__":
    main()
