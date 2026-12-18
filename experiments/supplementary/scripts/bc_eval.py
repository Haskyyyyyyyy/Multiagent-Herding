from pathlib import Path
import sys,os,time,random,multiprocessing as mp
import herding_classifier_router_eval as e
import run_v2_eval_suite as v
import numpy as np, pandas as pd, torch
from dataclasses import asdict
save=Path('drive_eval');save.mkdir(exist_ok=True)
workers=int(sys.argv[1]); budgets=list(map(int,sys.argv[2:]))
sys.argv=v.common(save,'drive_only',20,6800200)[2:]
args=e.parse_args()
torch.set_num_threads(1)
cases=e.build_eval_cases(range(10,51,10),[1,2,3],[0],20,6800200,1,5,True)
assert len(cases)==300
def point(name,budget):
 return Path('models',name,f'{budget}.pt') if budget else Path('bc',name+'.pt')
def run(j):
 name,budget,start=j
 path=save/f'{name}_{budget}_{start}.csv'
 if path.exists():return
 ckpt=point(name,budget)
 p=e.DriveOnlyPolicy(str(ckpt),'cpu',mask_outlier_inputs=True)
 rows=[]
 for c in cases[start:start+5]:
  r=asdict(e.run_checkpoint_episode('drive_only_learned',p,c,args,False))
  r.update(arm=name.split('_')[0],train_seed=int(name.split('_')[1]),budget=budget)
  rows.append(r)
 out=pd.DataFrame(rows); out.to_csv(path.with_suffix('.tmp'),index=False);path.with_suffix('.tmp').replace(path)
names=[f'{a}_{s}' for a in ('real','sim','relabel','scratch') for s in (7121,7122,7123)]
if __name__=='__main__':
 for budget in budgets:
  for name in names:
   if not point(name,budget).is_file():
    raise FileNotFoundError(f'Missing {point(name,budget)}. Check PPO logs before evaluation.')
  jobs=[(n,budget,c) for n in names for c in range(0,len(cases),5)]
  random.Random(86238).shuffle(jobs)
  print('start',budget,time.ctime(),flush=True)
  with mp.get_context('fork').Pool(workers) as pool:
   for i,r in enumerate(pool.imap_unordered(run,jobs)):
    if (i+1)%50==0:print(budget,i+1,len(jobs),time.ctime(),flush=True)
  print('done',budget,time.ctime(),flush=True)
