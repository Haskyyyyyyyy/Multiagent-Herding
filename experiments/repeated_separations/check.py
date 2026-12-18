import pandas as pd,numpy as np,os,json
from pathlib import Path
from scipy.stats import binomtest
def load(n):
 return pd.read_csv('results/'+n+'.csv')
ep=load('episodes');w=load('events');q=load('paired')
cases=pd.read_csv('cases.csv')
assert len(cases)==cases.episode_seed.nunique()==1440
assert not set(cases.episode_seed)&set(pd.read_csv(os.environ['W']+'/results/compatible_episodes.csv').episode_seed)
assert cases.groupby(['cohort','num_herders','num_sheep','groups','waves']).size().eq(30).all()
key=['case_id','episode_seed','num_herders','num_sheep','waves','groups','repeat_idx','cohort']
assert ep.merge(cases[key],on=key,validate='m:1').shape[0]==11520
assert ep.groupby('case_id').arm.nunique().eq(8).all()
assert ep.groupby('case_id').init_hash.nunique().eq(1).all()
assert (w.groupby(['case_id','wave']).shock.nunique()==1).all()
assert len(ep)==11520 and len(w)==46080
assert w.groupby('arm').size().eq(5760).all()
assert w.loc[w.placed>0].apply(lambda h:len(set(str(h.ids).split(',')))==h.requested,axis=1).all()
assert w.t.le(280).all() and w.t.ge(40).all() and w.outlier_sum.ge(0).all()
assert w.outlier_sum.le(w.num_sheep*60).all()
assert ep.query("arm in ['Both','Learn','Threshold','Nearest','Drive','Persist']").spent_at.eq(-1).all()
assert w.query("arm=='Drive'").collect60.eq(0).all()
assert ep.loc[ep.success==0].steps.eq(1000).all()
assert ep.query('success==1 and first_goal>280').eval('steps==first_goal').all()
audit=pd.read_csv('audit.csv')
assert len(audit)==48 and audit.reference_steps.equals(audit.observed_steps) and audit.reference_success.eq(audit.observed_success).all()
assert audit.groupby('arm').size().eq(24).all()
target={'success':100,'steps':-1,'stable':100,'recovery':-1,'outfrac':-100}
for prefix in ('','_later'):
 for metric in ['stable','recovery','outfrac']:
  z=w if not prefix else w[w.wave>1]
  a=z.groupby(['case_id','arm'])[metric].mean()
  b=ep.set_index(['case_id','arm'])[metric+prefix].sort_index()
  assert np.allclose(a,b)
  target[metric+prefix]=target[metric]
for row in q.itertuples():
 d=ep if row.waves==0 else ep[(ep.waves==row.waves)&(ep.groups==row.groups)]
 dif=d.pivot(index='case_id',columns='arm',values=row.metric)
 dif=(dif[row.first]-dif[row.second])*target[row.metric]
 assert np.isclose(dif.mean(),row.benefit,atol=1e-7)
 assert len(dif)==row.n
 if row.metric=='success':
  assert np.isclose(row.p,binomtest(int((dif>0).sum()),int((dif!=0).sum())).pvalue)
print('PASS: 48 controls, 1440 initial conditions, 11520 episodes, 46080 scheduled events, 520 paired contrasts')
print('valid',w.valid.sum(),'exact',w.exact.sum(),'unplaced',(w.placed==0).sum(),'preliminary arrival',ep.pre_goal.sum())
print('changes in skill phases for later waves',ep.groupby('arm').multi.mean().round(4).to_dict())
