from pathlib import Path
import json,time
helper=Path('../brain3_cloud_migration/deploy_time_priority_lr.py')
ns={}
exec(helper.read_text(encoding='utf-8').split('try:\n',1)[0],ns)
run_py=ns['run_py']; trainer_state=ns['trainer_state']; c=ns['c']
try:
    before=trainer_state(); print('BEFORE',json.dumps(before,ensure_ascii=False),flush=True)
    run_py("from pathlib import Path; Path('experiments/pretraining/stop_requested').touch(); print('STOP_REQUESTED')")
    deadline=time.time()+360
    while time.time()<deadline:
        stopped=trainer_state()
        if not stopped['pids']: break
        time.sleep(1)
    else: raise RuntimeError('safe stop timeout')
    print('STOPPED',json.dumps(stopped,ensure_ascii=False),flush=True)
    code="""import torch,json,pathlib
from brain3.checkpoint import save_ckpt
cp=pathlib.Path('checkpoints/brain3.pt')
s=torch.load(cp,map_location='cpu',weights_only=False)
p=(s.get('extra') or {}).get('clean_pretraining') or {}
p['selected_lr']=6e-6
p['lr_transition']=None
p.pop('adaptive_lr',None)
for g in s['optimizer']['param_groups']: g['lr']=6e-6
save_ckpt(s,str(cp),stream_tensors=True)
pp=pathlib.Path('experiments/pretraining/plan.json')
plan=json.loads(pp.read_text(encoding='utf-8'))
plan['runtime_lr']=6e-6
pp.write_text(json.dumps(plan,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'global_step':s['global_step'],'cursor':p.get('cursor'),'selected_lr':p['selected_lr'],'optimizer_lr':s['optimizer']['param_groups'][0]['lr']}))
"""
    run_py(code,timeout=300)
    run_py("""import os,subprocess,json,pathlib
pathlib.Path('experiments/pretraining/stop_requested').unlink(missing_ok=True)
e=os.environ.copy();e.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',PYTHONUNBUFFERED='1')
f=open('experiments/pretraining/full_exposure_resume.log','ab')
p=subprocess.Popen(['/root/miniconda3/bin/python','-u','-B','-m','brain3.pretraining','train','--max-updates','0'],stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,env=e,start_new_session=True)
f.close();print(json.dumps({'pid':p.pid}))""")
    deadline=time.time()+300
    while time.time()<deadline:
        st=trainer_state(); last=st.get('last') or {}
        if st['pids'] and last.get('event')=='step' and float(last.get('lr') or 0)>=5.9e-6:
            print('RESUMED_6E6',json.dumps(st,ensure_ascii=False),flush=True); break
        if last.get('event')=='failure': raise RuntimeError('trainer failure during 6e-6 resume')
        time.sleep(1)
    else: raise RuntimeError('resume 6e-6 timeout')
finally:
    c.close()
