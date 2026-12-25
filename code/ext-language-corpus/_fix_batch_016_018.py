from pathlib import Path
p=Path(r'语言能力语料/_append_880016_018.py')
lines=p.read_text(encoding='utf-8').splitlines()
changes=0
for i,line in enumerate(lines):
    if line.startswith("notice=one(obj16,'自4月1日起启用新门牌'"):
        lines[i]="notice=one(obj16,'自4月1日起启用新门牌','user'); notice['source_event_time']=None; notice['valid_at']='1972-04-01T00:00:00+08:00'"; changes+=1
    elif "若函数在区间满足中值定理条件" in line:
        lines[i]="A('s1','对。若函数在区间满足中值定理条件，任取x1<x2，存在某个c在中间，使(f(x2)-f(x1))/(x2-x1)=f′(c)。如果导数处处>0，右边正、分母也正，于是f(x2)>f(x1)。'),"; changes+=1
    elif "把f(x)-f(a)写成" in line:
        lines[i]="A('s2','把f(x)-f(a)写成[(f(x)-f(a))/(x-a)]·(x-a)。x→a时，第一项趋近f′(a)，第二项趋近0，所以函数值差趋近0。'),"; changes+=1
    elif "如果n>N=1/ε^2并不能" in line:
        lines[i]="A('s3','你取的是一个很保守的N。我们检一下：真正刚好对应不等式的是n>1/sqrt(ε)，但定义不要求N最小；如果你能证明1/ε^2这个选择对所有ε都足够，它也可以。'),"; changes+=1
    elif "对，你这个N虽然远大于必要值" in line:
        lines[i]="A('s3','对。对0<ε≤1，1/ε^2显然比1/sqrt(ε)更大；ε>1时其实取N=1就已经够了。所以可以分情况，或者直接选一个统一、好证明的N。N不必最小，只要有效。'),"; changes+=1
    elif "命题说“若f在R上可导且有界" in line:
        lines[i]="U('s8','命题说“若f在R上可导且有界，则f′(x)也有界”。我直觉想说对，后来觉得不一定。'),"; changes+=1
if changes!=6:
    raise SystemExit(f'unexpected changes={changes}')
p.write_text('\n'.join(lines)+'\n',encoding='utf-8')
print('changes',changes)
