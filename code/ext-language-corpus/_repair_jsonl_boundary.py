from pathlib import Path
p=Path(r'语言能力语料/小梦中文语言能力超长主语料.jsonl')
s=p.read_text(encoding='utf-8')
needle='}]}{"sample_id":"xm_chat_880007"'
repl='}]}\n{"sample_id":"xm_chat_880007"'
count=s.count(needle)
print('matches',count)
if count!=1:
    raise SystemExit('unexpected boundary match count')
s=s.replace(needle,repl,1)
p.write_text(s,encoding='utf-8',newline='\n')
print('repaired_bytes',p.stat().st_size)
