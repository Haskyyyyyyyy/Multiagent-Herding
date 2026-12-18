from pathlib import Path
import os,sys,json
from itertools import product
import numpy as np,pandas as pd,torch
import herding_classifier_router_eval as e
from summarize import save,export
V=Path(os.environ['V'])
def audit():
 models=json.loads((V/'configs/router_config.json').read_text())['models']
 assert len(models)==4
 for file in models.values():
  state=torch.load(V/file,map_location='cpu',weights_only=False)
  assert isinstance(state,dict) and state, file
 path=Path(os.environ['DRIVE_SAMPLES'])
 d=pd.read_csv(path).query('behavior=="drive" and split=="train"')
 assert len(d)==4673 and len(d.drop_duplicates())==4027
 demos=pd.read_csv('bc/demos.csv')
 assert demos.success.sum()==143
 a,b,z=[np.load('bc/'+arm+'.npz') for arm in ('real','relabel','sim')]
 for k in a.files:
  assert a[k].shape==b[k].shape==z[k].shape and len(a[k])==4673
  assert np.array_equal(a[k],b[k])==(k!='arr_6')
 assert set(demos.seed).isdisjoint(w['episode_seed'] for w in e.build_eval_cases(range(10,51,10),[1,2,3],[0],20,6800200,1,5,True))
def checkpoints():
 rows=[]
 for arm,seed in product(('real','scratch','sim','relabel'),[7121,7122,7123]):
  name=f'{arm}_{seed}'
  for stage,budget in [('init',0)]+list(product(('early','mixed'),(65536,262144))):
   root=Path('early' if stage=='early' else '.')
   f=root/'models'/name/f'{budget}.pt' if budget else Path('bc',name+'.pt')
   init=torch.load(Path('bc',name+'.pt'),map_location='cpu',weights_only=False)
   assert init['seed']==seed and init['arm']==arm
   model=torch.load(f,map_location='cpu',weights_only=False)
   if budget:
    assert model['step']==budget and model['task']=='drive' and model['train_cfg']['reward_profile']=='counterfactual'
    assert bool(model['train_cfg'].get('drive_random_cases',False))==(stage=='mixed')
    if stage=='early':assert model['train_cfg']['drive_level']==0
    assert any(not torch.equal(init['actor'][k],v) for k,v in model['actor'].items() if k!='log_std')
   policy=e.DriveOnlyPolicy(str(f),'cpu')
   sd=policy.drive.actor.state_dict()
   assert sd.keys()==model['actor'].keys()
   assert all(torch.equal(sd[k],v) and torch.isfinite(v).all() for k,v in model['actor'].items() if k!='log_std')
   steps=[]
   if budget:steps=[l for l in (root/'logs'/(name+'.txt')).read_text().splitlines() if l.startswith('UPDATE') and int(l.split()[1])<=budget]
   rows.append(dict(arm=arm,seed=seed,stage=stage,environment_steps=budget,updates=len(steps),episodes=model.get('ep'),file=str(f)))
 assert len(rows)==60
 export(pd.DataFrame(rows),'training_checkpoints')
def final():
 for tag,n in (('compatible',18000),('current',18000),('fresh',3600),('mixed',10800),('early',10800)):
  d=pd.read_csv(save/f'{tag}_episodes.csv')
  assert len(d)==n
  if tag in ('mixed','early'):
   assert d.groupby(['arm','train_seed','budget']).size().eq(300).all()
  else:
   assert d.groupby(['arm','num_herders','num_sheep','num_outliers']).size().eq(n//360).all()
 r=pd.read_csv(save/'compatible_reproduction.csv')
 assert r[['success_same','steps_same','drive_steps_same','collect_steps_same','first_mode_same','switches_same']].eq(3000).all().all()
 print('PASS',6000,'frozen reference episodes,',61200,'total new episodes, 144 CV fits, 60 policy files')
if __name__=='__main__':
 audit()
 if 'full' in sys.argv:checkpoints();final()
