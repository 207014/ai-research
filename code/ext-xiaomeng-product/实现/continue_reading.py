"""
continue_reading.py — 继续大量阅读

让 通用智能 继续读更多书，积累语言经验
"""

import json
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
    return books


def load_reading_progress():
    """加载已读进度"""
    try:
        with open('complete_knowledge.json', 'r', encoding='utf-8') as f:
            data = json.load(f)
        read_books = set()
        for sent in data.get('sentences', []):
            book_title = sent.get('book_title', '')
            if book_title:
                read_books.add(book_title)
        return read_books
    except:
        return set()


def main():
    """继续阅读"""
    print("="*60)
    print("继续阅读学习")
    print("="*60)
    
    # 找到所有书
    all_books = find_all_books()
    print(f"\n找到 {len(all_books)} 本书")
    
    # 检查已读
    read_books = load_reading_progress()
    print(f"已读: {len(read_books)} 本")
    
    # 初始化阅读器
    reader = BookReader()
    
    # 读取未读的书
    books_to_read = []
    for book_path in all_books:
        book_name = book_path.stem
        if book_name not in read_books:
            books_to_read.append(book_path)
    
    print(f"待读: {len(books_to_read)} 本")
    
    if not books_to_read:
        print("\n所有书都已读完！")
        return
    
    # 开始阅读
    print(f"\n开始阅读第 {len(read_books) + 1} 本书...")
    book_path = books_to_read[0]
    print(f"书名: {book_path.name}")
    
    try:
        # 读取文本
        with open(book_path, 'r', encoding='utf-8', errors='ignore') as f:
            text = f.read()
        
        print(f"字数: {len(text):,}")
        
        # 逐字阅读并学习
        print("\n开始阅读...")
        reader.read_book(text, book_title=book_path.stem)
        
        print("\n✓ 阅读完成")
        
        # 显示总进度
        stats = reader.get_stats()
        print(f"\n总阅读进度:")
        print(f"  总字数: {stats['total_chars']:,}")
        print(f"  总词汇: {stats['total_words']:,}")
        print(f"  总句子: {stats['total_sentences']:,}")
        print(f"  已读书籍: {len(read_books) + 1}")
        
    except Exception as e:
        print(f"\n✗ 阅读失败: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
