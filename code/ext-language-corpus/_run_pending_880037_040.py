import json,subprocess,sys,os
MAIN=r"语言能力语料/小梦中文语言能力超长主语料.jsonl"
items=[('xm_chat_880037',r'语言能力语料/_append_880037.py'),('xm_chat_880038',r'语言能力语料/_append_880038.py'),('xm_chat_880039',r'语言能力语料/_append_880039.py'),('xm_chat_880040',r'语言能力语料/_append_880040.py')]
def ids():
 out=set()
 with open(MAIN,'r',encoding='utf-8') as f:
  for line in f:
   if line.strip(): out.add(json.loads(line)['sample_id'])
 return out
for sid,script in items:
 current=ids()
 if sid in current:
  print('SKIP_EXISTS',sid)
  continue
 print('RUN',sid)
 p=subprocess.run([sys.executable,script],text=True,capture_output=True)
 if p.stdout: print(p.stdout.rstrip())
 if p.stderr: print(p.stderr.rstrip(),file=sys.stderr)
 if p.returncode!=0:
  raise SystemExit(p.returncode)
print('PENDING_BATCH_DONE',os.path.getsize(MAIN))
