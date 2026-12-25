"""Build the current four-category Foundation corpus from the curated source tree.

All tokens use the course-pinned BPE and full next-token loss. Source directories
marked as evaluation/candidate data are never traversed. Replays are allowed;
deterministic document partitioning, rather than training deduplication, keeps
the development and confirmation documents out of training.
"""
from __future__ import annotations
import argparse
import collections
import hashlib
import heapq
import json
import math
import os
from pathlib import Path
import random
import tarfile
import time
import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

ROOT=Path(__file__).resolve().parents[1]
BLOCK=4096
DOMAINS={
 'chinese': [('01_中文语料/01_基础语言主料',1.0),('01_中文语料/02_中文推理补充',0.12),('01_中文语料/05_次级长文辅助_低权重',0.04)],
 'english': [('02_英文语料/01_基础语言主料',1.0),('02_英文语料/02_英文推理补充',0.12)],
 'math': [('04_数学语料/01_数学主料',1.0)],
 'code': [('03_代码语料/01_代码主料',1.0)],
}
GROUPS={name+'_core':{'domains':[name],'target_ppl':None} for name in DOMAINS}

from .hashing import sha256_file as file_sha

def json_sha(value):
 return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False).encode()).hexdigest()

def record_text(row):
 """Extract one representation, never serialize teacher or task metadata."""
 if isinstance(row,str):return row
 if not isinstance(row,dict):return ''
 if isinstance(row.get('text'),str) and row['text'].strip():return row['text']
 turns=row.get('messages') or row.get('conversations') or row.get('conversation')
 if isinstance(turns,list):
  result=[]
  for m in turns:
   if not isinstance(m,dict):continue
   role=m.get('role',m.get('from',''))
   if role in {'system','developer'}:continue
   value=m.get('content',m.get('value',''))
   if isinstance(value,list):value='\n'.join(v.get('text','') for v in value if isinstance(v,dict) and isinstance(v.get('text'),str))
   if isinstance(value,str) and value.strip():result.append(value.strip())
   # Tool call schemas and execution wrappers are metadata; their ordinary text
   # observations are already represented by tool messages above.
  if result:return '\n\n'.join(result)
 if isinstance(row.get('problem'),str):
  answer=row.get('deepseek_solution') or row.get('solution') or row.get('ground_truth_solution') or row.get('answer')
  return '\n\n'.join(v for v in [row['problem'],answer] if isinstance(v,str) and v.strip())
 prompt=row.get('instruction') or row.get('prompt') or row.get('input') or row.get('question')
 answer=row.get('response') or row.get('output') or row.get('answer') or row.get('solution') or row.get('content')
 if isinstance(prompt,str) or isinstance(answer,str):
  extra=row.get('input') if row.get('instruction') else None
  return '\n\n'.join(v for v in [prompt,extra,answer] if isinstance(v,str) and v.strip())
 return row.get('content','') if isinstance(row.get('content'),str) else ''

def records(path):
 if path.suffix=='.parquet':
  pf=pq.ParquetFile(path)
  for batch in pf.iter_batches(batch_size=32):yield from batch.to_pylist()
 elif path.suffix=='.jsonl':
  with path.open(encoding='utf-8-sig') as f:
   for n,line in enumerate(f,1):
    if line.strip():
     try:yield json.loads(line)
     except json.JSONDecodeError as exc:raise ValueError(f'invalid JSONL {path}:{n}') from exc
 elif path.suffix=='.json':
  import ijson
  with path.open('rb') as f:yield from ijson.items(f,'item')

def fingerprint(text):
 return hashlib.blake2b(text.encode('utf-8'),digest_size=16).digest()

def partition_fingerprint(row,text):
 # A repaired input/content record must stay in its historical partition:
 # otherwise a prompt previously used for training could move into heldout.
 if (isinstance(row,dict) and isinstance(row.get('content'),str)
     and any(isinstance(row.get(k),str) and row[k] for k in ('input','instruction','prompt','question'))
     and not any(row.get(k) for k in ('text','messages','conversations','conversation','response','output','answer','solution'))):
  legacy=dict(row);legacy.pop('content',None)
  text=record_text(legacy).replace('\r\n','\n').replace('\r','\n').strip()
 return fingerprint(text)

class Pack:
 def __init__(self,capacity,eos,sink=None):
  self.capacity=capacity;self.eos=eos;self.sink=sink;self.buffer=[];self.count=0;self.rows=[]
 @property
 def done(self):return self.count>=self.capacity
 def add(self,ids):
  if self.done:return
  self.buffer.extend(ids);self.buffer.append(self.eos)
  while len(self.buffer)>=BLOCK and not self.done:
   row=np.asarray(self.buffer[:BLOCK],dtype=np.int32)
   if self.sink is None:self.rows.append(row)
   else:self.sink[self.count]=row
   self.count+=1;del self.buffer[:BLOCK]
  if self.done:self.buffer.clear()

SOURCE_MANIFEST = None
RECIPE = None


def discover(source,domain):
 category = DOMAINS[domain][0][0].split('/')[0]
 rules = json.loads((source/category/'训练白名单.json').read_text(encoding='utf-8'))
 approved = rules.get('approved_main_sources', rules.get('approved_main', [])) + rules.get('approved_optional', [])
 blocked = [item.split('（',1)[0] for item in rules.get('blocked', [])]
 groups = {}
 def admit(path):
  relative = path.relative_to(source/category).as_posix()
  if not any(relative == item or relative.startswith(item+'/') for item in approved):raise ValueError('source not approved: '+relative)
  if any(relative == item or relative.startswith(item+'/') for item in blocked):raise ValueError('heldout/candidate source forbidden: '+relative)
  if path.suffix not in {'.jsonl','.parquet','.json'} or not path.is_file():raise ValueError('invalid explicit source file: '+relative)
  return path
 if RECIPE and domain in RECIPE['domains']:
  seen=set()
  for item in RECIPE['domains'][domain]:
   paths=[admit((source/category/name).resolve()) for name in item['files']]
   for path in paths:
    if path in seen:raise ValueError('source file counted twice: '+str(path))
    seen.add(path)
   if not paths or not math.isfinite(item['share']) or item['share']<=0:raise ValueError('invalid source budget')
   groups[item['name']]={'files':paths,'weight':item['share'],'max_passes':item.get('max_passes',1),'partition':item.get('partition','legacy_text')}
  if abs(sum(g['weight'] for g in groups.values())-1)>1e-8:raise ValueError('domain shares must sum to one')
 elif SOURCE_MANIFEST:
  for previous in SOURCE_MANIFEST['sources'][domain]['files_used']:
   parts=Path(previous.replace('\\','/')).parts
   path=admit(source/category/Path(*parts[1:]))
   family=category+'/'+ '/'.join(path.relative_to(source/category).parts[:2])
   factor=next((factor for prefix,factor in DOMAINS[domain] if path.relative_to(source).as_posix().startswith(prefix+'/')),None)
   if factor is None:raise ValueError('source outside domain roots')
   groups.setdefault(family,{'files':[],'factor':factor,'max_passes':1,'partition':'legacy_text'})['files'].append(path)
  for group in groups.values():group['weight']=math.sqrt(min(sum(p.stat().st_size for p in group['files']),512*1024*1024))*group['factor']
 else:raise ValueError('explicit approved recipe or source manifest required')
 if not groups:raise ValueError('no admitted sources: '+domain)
 return groups


def keep_candidate(pool,ids,key,capacity):
 # Bottom-hash sample across the consumed documents; no early long file can
 # occupy multiple held-out blocks. Each document contributes <=1024 tokens.
 score=int.from_bytes(key,'big')
 if any(item[2]==key for item in pool):return
 item=(-score,ids,key)
 if len(pool)<capacity:heapq.heappush(pool,item)
 elif score < -pool[0][0]:heapq.heapreplace(pool,item)

def build_domain(source,domain,tokenizer,eos,sink,quota,heldout,seed):
 groups=discover(source,domain);total_weight=sum(g['weight'] for g in groups.values())
 raw={k:quota*g['weight']/total_weight for k,g in groups.items()}
 budgets={k:int(v) for k,v in raw.items()}
 for k in sorted(groups,key=lambda k:raw[k]-budgets[k],reverse=True)[:quota-sum(budgets.values())]:budgets[k]+=1
 reservoir={k:{'dev':[],'confirm':[]} for k in groups};stats={};started=time.monotonic();offset=0
 for name,group in groups.items():
  if budgets[name]<=0:raise ValueError('source budget below one block')
  pack=Pack(budgets[name],eos,sink[offset:offset+budgets[name]])
  passes=0
  while not pack.done and passes<group['max_passes']:
   passes+=1;iterators=[(path,records(path)) for path in group['files']]
   try:
    while iterators and not pack.done:
     batch=[];keys=[];paths=[];remaining=[]
     for path,iterator in iterators:
      try:row=next(iterator)
      except StopIteration:continue
      remaining.append((path,iterator))
      info=stats.setdefault(path.relative_to(source).as_posix(),{'bytes':path.stat().st_size,'mtime_ns':path.stat().st_mtime_ns,'rows_read':0,'train_tokens':0,'family':name})
      info['rows_read']+=1
      text=record_text(row).replace('\r\n','\n').replace('\r','\n').strip()
      if len(text)<40:continue
      key=partition_fingerprint(row,text)
      if group['partition']=='book_title':
       if not isinstance(row,dict) or not row.get('title'):raise ValueError('book source lacks title')
       key=fingerprint('gutenberg-book:'+str(row['title'])+str(row.get('authors','')))
      batch.append(text);keys.append(key);paths.append(path)
     iterators=remaining
     for enc,key,path in zip(tokenizer.encode_batch(batch,add_special_tokens=False),keys,paths):
      ids=enc.ids
      if len(ids)<24:continue
      bucket=int.from_bytes(key[:4],'big')%100
      side='dev' if bucket<6 else 'confirm' if bucket<12 else 'train'
      if side=='train':
       if len(ids)>32768:
        start=int.from_bytes(key[4:8],'big')%(len(ids)-32768+1);ids=ids[start:start+32768]
       before=pack.count*BLOCK+len(pack.buffer);pack.add(ids)
       stats[path.relative_to(source).as_posix()]['train_tokens']+=max(0,pack.count*BLOCK+len(pack.buffer)-before)
      else:
       if len(ids)>1024:
        start=int.from_bytes(key[4:8],'big')%(len(ids)-1024+1);ids=ids[start:start+1024]
       # Book split is grouped, while distinct chunks remain separate samples.
       keep_candidate(reservoir[name][side],ids,fingerprint(text),heldout*8+32)
      if pack.done:break
   finally:
    for _,iterator in iterators:iterator.close()
  if not pack.done:raise ValueError(f'{domain}/{name}: insufficient selected text {pack.count}/{budgets[name]} after {passes} passes')
  group['passes_used']=passes;offset+=budgets[name]
  print('SOURCE_READY',domain,name,budgets[name],'passes',passes,flush=True)
 arrays={}
 for side in ['dev','confirm']:
  pack=Pack(heldout,eos);queues={k:sorted(v[side],reverse=True) for k,v in reservoir.items() if v[side]};emitted=dict.fromkeys(queues,0)
  while queues and not pack.done:
   name=min(queues,key=lambda k:emitted[k]/groups[k]['weight'])
   _,ids,_=queues[name].pop();pack.add(ids);emitted[name]+=len(ids)+1
   if not queues[name]:del queues[name]
  if not pack.done:raise ValueError(f'{domain}: insufficient independent {side} documents')
  arrays[side]=np.stack(pack.rows)
 for rel,info in stats.items():
  path=source/rel
  if (path.stat().st_size,path.stat().st_mtime_ns)!=(info['bytes'],info['mtime_ns']):raise ValueError('source changed during build: '+rel)
 return arrays,{'train_blocks':quota,'validation_blocks':heldout,'confirmation_blocks':heldout,'files_used':list(stats),'files':stats,'source_families':{k:{'blocks':budgets[k],'share':budgets[k]/quota,'max_passes':g['max_passes'],'passes_used':g['passes_used'],'partition':g['partition']} for k,g in groups.items()},'seconds':time.monotonic()-started}


def main():
 global SOURCE_MANIFEST,RECIPE
 p=argparse.ArgumentParser();p.add_argument('--source-manifest');p.add_argument('--recipe');p.add_argument('--reuse-corpus');p.add_argument('--source',required=True);p.add_argument('--out',required=True);p.add_argument('--tokenizer',default=str(ROOT/'tools/tokenizer_128k.json'));p.add_argument('--blocks-per-domain',type=int,default=16384);p.add_argument('--dev-each',type=int,default=16);p.add_argument('--seed',type=int,default=20261016);p.add_argument('--archive',action='store_true');args=p.parse_args()
 SOURCE_MANIFEST=json.loads(Path(args.source_manifest).read_text(encoding='utf-8')) if args.source_manifest else None
 RECIPE=json.loads(Path(args.recipe).read_text(encoding='utf-8')) if args.recipe else None
 source=Path(args.source).resolve();out=Path(args.out)
 if out.exists():raise FileExistsError(out)
 out.mkdir(parents=True)
 tok=Tokenizer.from_file(args.tokenizer);eos=tok.token_to_id('</s>')
 if eos is None:raise ValueError('course tokenizer lacks EOS')
 base=Path(args.reuse_corpus) if args.reuse_corpus else None
 previous=json.loads((base/'tok_meta.json').read_text(encoding='utf-8')) if base else None
 if base and (not RECIPE or previous['tokenizer_sha256']!=file_sha(args.tokenizer)):raise ValueError('reuse requires an explicit recipe and identical tokenizer')
 domains=list(DOMAINS);quota=args.blocks_per_domain
 quotas={d:quota if not base or d in RECIPE['domains'] else previous['quota_train_blocks'][d] for d in domains}
 total=sum(quotas.values());train=np.lib.format.open_memmap(out/'train_blocks.npy',mode='w+',dtype=np.int32,shape=(total,BLOCK))
 old_train=np.load(base/'train_blocks.npy',mmap_mode='r') if base else None
 dev=[];confirm=[];sources={};offset=0;replaced=[]
 for i,domain in enumerate(domains):
  n=quotas[domain]
  if not base or domain in RECIPE['domains']:
   arrays,info=build_domain(source,domain,tok,eos,train[offset:offset+n],n,args.dev_each,args.seed+i)
   if base:np.save(out/('replacement_'+domain+'.npy'),np.asarray(train[offset:offset+n]),allow_pickle=False);replaced.append(domain)
  else:
   before=sum(previous['quota_train_blocks'][d] for d in previous['val_blocks_interleaved_across'][:previous['val_blocks_interleaved_across'].index(domain)])
   train[offset:offset+n]=old_train[before:before+n]
   index=previous['val_blocks_interleaved_across'].index(domain);count=len(previous['val_blocks_interleaved_across'])
   arrays={'dev':np.load(base/'val_blocks.npy')[index::count],'confirm':np.load(base/'confirmation_blocks.npy')[index::count]}
   info=dict(previous['sources'][domain],reused_from_corpus_id=previous['corpus_id'])
  dev.append(arrays['dev']);confirm.append(arrays['confirm']);sources[domain]=info;offset+=n;train.flush()
  print('DOMAIN_READY',domain,n,flush=True)
 dev=np.stack([part[i] for i in range(args.dev_each) for part in dev]);confirm=np.stack([part[i] for i in range(args.dev_each) for part in confirm])
 np.save(out/'val_blocks.npy',dev,allow_pickle=False);np.save(out/'confirmation_blocks.npy',confirm,allow_pickle=False)
 dev_hash={fingerprint(row.tobytes().hex()) for row in dev};confirm_hash={fingerprint(row.tobytes().hex()) for row in confirm}
 if dev_hash&confirm_hash:raise ValueError('heldout block collision')
 for row in train:
  if fingerprint(row.tobytes().hex()) in dev_hash|confirm_hash:raise ValueError('training/heldout block collision')
 del train
 meta={'schema':'brain3-foundation-core-corpus/v2','source_root':str(source),'mix_seed':args.seed,'quality2_required':True,'quality_contract':'explicit owner-approved source files and per-family token budgets; no extra quality ranking or training deduplication','document_partition':'stable legacy normalized text buckets; new Gutenberg grouped by book title/authors; train12..99/dev0..5/confirm6..11','train_blocks':total,'val_blocks':len(dev),'confirmation_blocks':len(confirm),'train_tokens':total*BLOCK,'block':BLOCK,'vocab_size':tok.get_vocab_size(),'val_blocks_interleaved_across':domains,'quota_train_blocks':quotas,'train_layout':'contiguous domain ranges in metadata order; runtime shuffles full course each epoch','competency_groups':GROUPS,'tokenizer_sha256':file_sha(args.tokenizer),'train_sha256':file_sha(out/'train_blocks.npy'),'val_sha256':file_sha(out/'val_blocks.npy'),'confirmation_sha256':file_sha(out/'confirmation_blocks.npy'),'sources':sources,'limits':'Source family budgets are explicit. Manual samples emitted at most once into this corpus. Use one epoch; Chinese priority sampling visits a packed Chinese block at most four times. No official dev/test/candidate files are training inputs.'}
 meta['source_manifest_corpus_id']=previous['corpus_id'] if previous else (SOURCE_MANIFEST['corpus_id'] if SOURCE_MANIFEST else None)
 meta['storage_dtype']='int32';meta['record_extraction']='input+content included; reasoning_content excluded from ordinary language text'
 if RECIPE:meta['source_recipe']=RECIPE
 if base:meta['transfer']={'base_corpus_id':previous['corpus_id'],'replaced_domains':replaced,'base_train_sha256':previous['train_sha256']}
 meta['corpus_id']=json_sha(meta);(out/'tok_meta.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2)+chr(10),encoding='utf-8')
 print('CORPUS_READY',meta['corpus_id'],total,total*BLOCK,flush=True)
 if args.archive:
  archive=out.with_suffix('.tar.gz');names=['tok_meta.json','val_blocks.npy','confirmation_blocks.npy']+(['replacement_'+d+'.npy' for d in replaced] if base else ['train_blocks.npy'])
  with tarfile.open(archive,'w:gz',compresslevel=1) as tar:
   for name in names:tar.add(out/name,arcname=out.name+'/'+name)
  print('ARCHIVE_READY',str(archive),archive.stat().st_size,file_sha(archive),flush=True)

if __name__=='__main__':main()
