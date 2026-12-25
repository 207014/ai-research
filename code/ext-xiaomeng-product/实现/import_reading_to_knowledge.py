"""
import_reading_to_knowledge.py — 将阅读的 2439 万字导入知识库

让他能用读过的所有内容回答问题
"""

import json
import sqlite3
from pathlib import Path


def import_sentences_to_knowledge():
    """将 complete_knowledge.json 的句子导入知识库"""
    
    print("="*60)
    print("导入阅读内容到知识库")
    print("="*60)
    
    # 加载句子
    print("\n加载 complete_knowledge.json...")
    with open('complete_knowledge.json', 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    sentences = data.get('sentences', [])
    print(f"  句子数: {len(sentences):,}")
    
    # 连接数据库
    print("\n连接知识库...")
    conn = sqlite3.connect('knowledge_base.db')
    cursor = conn.cursor()
    
    # 检查现有条目
    cursor.execute("SELECT COUNT(*) FROM knowledge")
    existing_count = cursor.fetchone()[0]
    print(f"  现有知识条目: {existing_count:,}")
    
    # 导入句子（批量插入）
    print("\n开始导入句子...")
    batch_size = 10000
    imported = 0
    
    for i in range(0, len(sentences), batch_size):
        batch = sentences[i:i+batch_size]
        
        records = []
        for sent_obj in batch:
            text = sent_obj.get('text', '').strip()
            book_title = sent_obj.get('book_title', '未知')
            
            if not text or len(text) < 5:  # 过滤太短的句子
                continue
            
            records.append((
                '阅读',  # subject
                'reading',  # knowledge_type
                book_title[:50],  # name (书名)
                text[:100],  # zh_name (句子前100字)
                text,  # content (完整句子)
                1.0,  # confidence
                book_title,  # source_file
            ))
        
        if records:
            cursor.executemany("""
                INSERT INTO knowledge 
                (subject, knowledge_type, name, zh_name, content, confidence, source_file)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, records)
            
            imported += len(records)
            
            if (i // batch_size + 1) % 10 == 0:
                print(f"  已导入: {imported:,} / {len(sentences):,}")
                conn.commit()
    
    conn.commit()
    
    # 最终统计
    cursor.execute("SELECT COUNT(*) FROM knowledge")
    final_count = cursor.fetchone()[0]
    
    print(f"\n✓ 导入完成")
    print(f"  导入句子: {imported:,}")
    print(f"  总知识条目: {final_count:,} (原 {existing_count:,} + 新 {imported:,})")
    
    conn.close()


if __name__ == "__main__":
    import_sentences_to_knowledge()
