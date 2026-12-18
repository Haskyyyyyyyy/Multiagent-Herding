import os,sys,time,multiprocessing as mp,warnings,random
from pathlib import Path
import numpy as np,pandas as pd
import run_v2_eval_suite as v
import herding_classifier_router_eval as e
warnings.filterwarnings("ignore",message="enable_nested_tensor.*")
save=Path('compatible'); save.mkdir(exist_ok=True)
args0=sys.argv[1:]; sys.argv=v.common(save,'classifier_topk',50,99150)[2:]
args=e.parse_args()
spec,=e.build_method_specs(args)
assert spec['kind']=='classifier_topk_target'
cases=e.build_eval_cases(range(10,51,10),[1,2,3],[0,1,2,3],50,99150,1,5,True)
ref=pd.read_csv(v.PKG/'evaluation/data/ablation_episode_results_r50.csv').query('variant_key=="full"').sort_values('case_id')
for col in 'case_id num_sheep num_herders num_outliers episode_seed repeat_idx num_outlier_sheep'.split():
 assert [c[col] for c in cases]==ref[col].tolist(),col
original_tokens=e.build_real_entity_tokens_for_herder
original_owners=e.predict_visibility_owners
router=e.ClassifierTopKTargetRouterPolicy
original_switch=router._p_collect
def all_inputs(*p,**kw):
 assert kw['outlier_visibility_mode']=='learned_owner'
 kw['outlier_visibility_mode']='all'
 return original_tokens(*p,**kw)
def nearest(summary,*p,**kw):
 dogs=np.asarray(summary["dog_positions"],dtype=np.float32).reshape(-1,2)
 part=summary["partition"]
 groups=np.asarray(part.get("outlier_group_centroids",[]),dtype=np.float32).reshape(-1,2)
 if len(groups)==0: groups=np.asarray(part.get("outlier_positions",[]),dtype=np.float32).reshape(-1,2)
 return np.argmin(np.linalg.norm(groups[:,None,:]-dogs[None,:,:],axis=2),axis=1)
def geometric(self,env,obs):
 self._observe_classifier_only(env,obs)
 owners=self.role_encoder.latest_visibility_owners(env)
 assert owners is not None
 self.last_p_collect=np.isin(np.arange(len(obs)),owners).astype(np.float32)
 self.last_p_collect_step=int(env.step_count)
 return self.last_p_collect
class Result:
 def put(self,m): self.msg=m
def run(t):
 variant,start,size=t
 path=save/f'{variant}_{start:04d}_{size}.csv'
 if path.exists(): return
 e.build_real_entity_tokens_for_herder=all_inputs if variant=='all' else original_tokens
 e.predict_visibility_owners=nearest if variant in ('near','both') else original_owners
 router._p_collect=geometric if variant in ('geom','both') else original_switch
 q=Result()
 current=vars(args).copy()
 if variant=="legacy": current.update(classifier_topk_real_classifier_outlier_visibility_mode="all",classifier_topk_budget_mode="independent_raw_target")
 e.worker_run_method(spec,current,cases[start:start+size],q)
 if 'error' in q.msg: raise RuntimeError(q.msg['error'])
 d=pd.DataFrame(q.msg['rows']); d['arm']=variant
 assert len(d)==size
 if "test" in args0: print(variant,start,d[["steps","success"]]); return
 d.to_csv(path.with_suffix('.tmp'),index=False)
 path.with_suffix('.tmp').replace(path)
if __name__=='__main__':
 start=time.time()
 if 'test' in args0:
  for t in [('full',0,1),('geom',2001,1),('near',2350,1),('all',2350,1)]: run(t);print(t,time.time()-start)
 else:
  jobs=[(a,i,10) for a in ['full','legacy','near','geom','all','both'] for i in range(0,3000,10)]
  random.Random(4141).shuffle(jobs)
  jobs.sort(key=lambda j:j[0] not in ["full","legacy"])
  jobs=[j for j in jobs if not (save/f"{j[0]}_{j[1]:04d}_{j[2]}.csv").exists()]
  jobs=[j for j in jobs if (j[1]//10)%10 in map(int,args0[1])]
  with mp.get_context('fork').Pool(int(args0[0])) as pool:
   for i,_ in enumerate(pool.imap_unordered(run,jobs)):
    if (i+1)%20==0:print('PROGRESS',i+1,len(jobs),time.time()-start,flush=True)
