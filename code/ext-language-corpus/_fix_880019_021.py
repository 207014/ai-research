from pathlib import Path
p=Path(r'语言能力语料/_append_880019_021.py')
s=p.read_text(encoding='utf-8')
old="oldpages=one(obj21,'正文64页','user')"
new="oldpages=one(obj21,'成品A5，正文64页','user')"
if s.count(old)!=1:
    raise SystemExit(f'matches={s.count(old)}')
p.write_text(s.replace(old,new,1),encoding='utf-8')
print('fixed')
