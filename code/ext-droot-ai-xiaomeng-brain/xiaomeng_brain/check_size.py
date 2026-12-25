import urllib.request, json

# ModelScope API: 查询 qwen2.5-0.5b-instruct 仓库文件列表及大小
def api(url):
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode())

# 尝试几个可能的仓库
repos = [
    ('Qwen/Qwen2.5-0.5B-Instruct-GGUF', 'qwen2.5-0.5b-instruct-fp16.gguf'),
    ('Qwen/Qwen2.5-0.5B-Instruct-GGUF', 'qwen2.5-0.5b-instruct-q4_k_m.gguf'),
]
for repo, fname in repos:
    try:
        url = f'https://modelscope.cn/api/v1/models/{repo}/repo/files?Revision=master&Recursive=true'
        data = api(url)
        files = data.get('Data', {}).get('Files', [])
        for f in files:
            if f.get('Name') == fname or 'fp16' in f.get('Name','').lower() or 'q4' in f.get('Name','').lower():
                print(f"{repo} | {f['Name']} | {f.get('Size', '?')} bytes")
    except Exception as e:
        print(f'{repo}: ERR {e}')
