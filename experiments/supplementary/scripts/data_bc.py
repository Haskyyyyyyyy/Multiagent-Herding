import os,sys,random,multiprocessing as mp
import numpy as np,pandas as pd,torch
from pathlib import Path
import herding_classifier_router_eval as e
sys.path.append(os.environ['V']+'/training/skills')
import run_target_conditioned_bc_stage as stage
sample_file=Path(os.environ['DRIVE_SAMPLES'])
root=Path('bc');root.mkdir(exist_ok=True)
df=pd.read_csv(sample_file).query('behavior=="drive" and split=="train"')
n=len(df)
assert n==4673
def pack(rows,name):
 out=[np.stack(z) for z in zip(*[(o['self'],o['sheep'],o['outliers'].reshape(-1),o['cage'],np.zeros((1,4)),np.zeros(1),a) for o,a in rows])]
 print(name,[a.shape for a in out],flush=True)
 assert len(rows)==n and all(np.isfinite(x).all() for x in out)
 np.savez(root/f'{name}.npz',*[x.astype('float32') for x in out])
def real():
 cache=None
 for name,mode in [('real','real'),('relabel','task_reference')]:
  mod=stage.load_target_bc_module(Path(os.environ['TRAJECTORY_ROOT'])/'real_imitation_skills/target_conditioned_imitation.py','endpoint','core',.35,mode,.5)
  if cache is None: cache=mod.load_corpus()
  en=mod.Encoder(*cache)
  rows=[en.encode(mod.Sample(**row),True,20260814+i)[:2] for i,row in enumerate(df.to_dict('records'))]
  pack(rows,name)
 a,b=[np.load(root/(name+'.npz')) for name in ('real','relabel')]
 for k in a.files[:-1]:assert np.array_equal(a[k],b[k])
 print('diff in labels',np.mean(np.abs(a['arr_6']-b['arr_6'])))
def demo(i):
 seed=44000001+i
 e.set_seed(seed)
 s=(i%5+1)*10
 scale=max(1.,(s/20)**.5)
 arena=15.*scale;radius=3.*max(1.,(s/20)**.6)
 env=e.skill.HerdingSkillEnv(task='drive',num_herders=1,arena_size=arena,max_steps=1000)
 obs=env.reset(num_herders=1,num_sheep=s,arena_size=arena,goal_radius=radius,num_outliers=0,cluster_std=.65)
 r=e.RulePolicies()
 rows=[];done=False
 while not done:
  a,_=r.outmost_push(env)
  rows.append((obs[0],a[0].copy()))
  obs,_,done,info=env.step(a)
 return [seed,s,len(rows),int(env.success)], [rows[j] for j in np.linspace(0,len(rows)-1,min(len(rows),64)).round().astype(int)] if env.success else []
def sim():
 with mp.get_context('fork').Pool(int(os.environ.get('WORKERS', '4'))) as pool:
  results=pool.map(demo,range(150),chunksize=1)
 res=pd.DataFrame([x[0] for x in results],columns=['seed','sheep','steps','success'])
 print(res.groupby('sheep').mean());res.to_csv(root/'demos.csv',index=False)
 samples=[z for x in results for z in x[1]]
 print(len(samples))
 pack(random.Random(20260814).sample(samples,n),'sim')
if __name__=='__main__':globals()[sys.argv[1]]()
