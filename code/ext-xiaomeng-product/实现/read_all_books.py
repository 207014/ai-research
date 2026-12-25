"""
read_all_books.py — 自动连续阅读所有书籍

让 通用智能 自动读完所有30本书
"""

import json
import time
from pathlib import Path
from book_reading_learning import BookReader


# 本地书籍路径
BOOK_DIR = Path(r"C:\AI\xiaomeng成品\训练资料全部\网文\资料\网络文学20年十大二次元作家作品系列〖33部〗")


def find_all_books():
    """找到所有可读的书"""
    books = []
    for txt_file in BOOK_DIR.rglob("*.txt"):
        if txt_file.stat().st_size > 1_000_000:  # 大于 1MB
            books.append(txt_file)
    return sorted(books)


def main():
    """连续阅读所有书"""
    print("="*60)
    print("自动连续阅读所有书籍")
    print("="*60)
    
    # 找到所有书
    all_books = find_all_books()
    print(f"\n找到 {len(all_books)} 本书")
    
    # 初始化阅读器
    reader = BookReader()
    
    # 逐本阅读
    for i, book_path in enumerate(all_books, 1):
        print(f"\n{'='*60}")
        print(f"开始阅读第 {i}/{len(all_books)} 本")
        print(f"书名: {book_path.name}")
        print(f"{'='*60}")
        
        try:
            # 读取文本
            with open(book_path, 'r', encoding='utf-8', errors='ignore') as f:
                text = f.read()
            
            char_count = len(text)
            print(f"字数: {char_count:,}")
            
            # 阅读
            start_time = time.time()
            reader.read_book(text, book_title=book_path.stem)
            elapsed = time.time() - start_time
            
            print(f"\n✓ 阅读完成 (耗时 {elapsed:.1f}秒)")
            
            # 显示当前总进度
            with open('complete_knowledge.json', 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            total_chars = sum(len(s.get('text', '')) for s in data.get('sentences', []))
            total_sentences = len(data.get('sentences', []))
            
            print(f"\n当前总进度:")
            print(f"  已读: {i}/{len(all_books)} 本")
            print(f"  总句子: {total_sentences:,}")
            print(f"  总字数: {total_chars:,}")
            
        except KeyboardInterrupt:
            print("\n\n用户中断，停止阅读")
            break
        except Exception as e:
            print(f"\n✗ 阅读失败: {e}")
            print("跳过此书，继续下一本...")
            continue
    
    print(f"\n{'='*60}")
    print("所有书籍阅读完成！")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
