"""
download_books.py — 下载免费中文电子书

从公开资源下载经典中文书籍，让 通用智能 继续阅读学习
"""

import requests
import time
from pathlib import Path


# 古腾堡计划中文书籍 + 其他公开资源
BOOK_URLS = [
    # 经典名著（公开领域）
    "https://www.gutenberg.org/cache/epub/24264/pg24264.txt",  # 三国演义
    "https://www.gutenberg.org/cache/epub/23962/pg23962.txt",  # 西游记
    "https://www.gutenberg.org/cache/epub/9736/pg9736.txt",    # 红楼梦
    "https://www.gutenberg.org/cache/epub/27692/pg27692.txt",  # 水浒传
]


def download_book(url: str, output_dir: Path) -> bool:
    """下载一本书"""
    try:
        print(f"下载: {url}")
        response = requests.get(url, timeout=30)
        response.encoding = 'utf-8'
        
        # 提取文件名
        filename = url.split('/')[-1]
        output_path = output_dir / filename
        
        # 保存
        output_path.write_text(response.text, encoding='utf-8')
        
        # 统计字数
        char_count = len(response.text)
        print(f"  ✓ 已保存: {output_path.name} ({char_count:,} 字)")
        
        return True
        
    except Exception as e:
        print(f"  ✗ 下载失败: {e}")
        return False


def main():
    """下载所有书籍"""
    print("="*60)
    print("下载免费中文电子书")
    print("="*60)
    
    # 创建输出目录
    output_dir = Path("downloaded_books")
    output_dir.mkdir(exist_ok=True)
    
    # 下载所有书籍
    success_count = 0
    for url in BOOK_URLS:
        if download_book(url, output_dir):
            success_count += 1
        time.sleep(2)  # 礼貌延迟
    
    print(f"\n✓ 下载完成: {success_count}/{len(BOOK_URLS)} 本")
    print(f"保存目录: {output_dir.absolute()}")


if __name__ == "__main__":
    main()
