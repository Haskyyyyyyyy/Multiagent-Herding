import os,json,sys,glob,hashlib,itertools
from pathlib import Path
import pandas as pd,numpy as np
from math import comb
save=Path("results");save.mkdir(exist_ok=True)
def concat(pattern):
 files=sorted(glob.glob(pattern))
 assert files,pattern
 return pd.concat([pd.read_csv(f,dtype={'outlier_group_sizes':'str'}) for f in files],ignore_index=True)
def export(df,name):
 df.to_csv(save/(name+'.csv'),index=False,float_format='%.10g')
def summary_cv():
 w=pd.read_csv('windows.csv')
 x=concat("cv/*.csv")
 assert len(x)==(2482*3+1042)*3
 r=[]; detail=[]
 for (mode,seed),d in x.groupby(['mode','seed']):
  expected=w.index[w.orig_id.notna()] if mode=='subset' else w.index
  assert set(d.row)==set(expected) and d.row.is_unique and d.fold.nunique()==12
  for fold,g in d.groupby("fold"):
   js=json.load(open(f"cv/{mode}_{fold}_{seed}.json"))
   assert set(g.row)==set(js['te'])
   assert set(js['train']).isdisjoint(js['val']+[js['test']]) and js['test'] not in js['val']
   for key,trials in [('te',[js['test']]),('va',js['val']),('tr',js['train'])]:
    z=w.iloc[js[key]]
    assert set(z.dataset+':'+z.trial_id)==set(trials)
   assert z.behavior.value_counts().nunique()==1
   assert g.epoch.nunique()==1
   assert np.array_equal((g.p>.5).astype(int),g.pred)
   detail.append(dict(mode=mode,seed=seed,test=js['test'],val=','.join(js['val']),train=','.join(js['train']),ntrain=len(js['tr']),nval=len(js['va']),ntest=len(js['te']),epoch=g.epoch.iloc[0],n_drive=(g.truth==0).sum(),n_collect=(g.truth==1).sum(),drive_recall=(g.loc[g.truth==0,'pred']==0).mean(),collect_recall=(g.loc[g.truth==1,'pred']==1).mean()))
  m=pd.crosstab(d.truth,d.pred).values
  rec=m.diagonal()/m.sum(1)
  r.append(dict(mode=mode,seed=seed,n=len(d),ba=rec.mean(),macro_f1=(2*m.diagonal()/(m.sum(0)+m.sum(1))).mean(),drive_recall=rec[0],collect_recall=rec[1],tn=m[0,0],fp=m[0,1],fn=m[1,0],tp=m[1,1]))
 r=pd.DataFrame(r)
 export(r,'cv_seed');export(pd.DataFrame(detail),'cv_split');export(x,'cv_predictions')
 print(r.groupby('mode')[['ba','macro_f1','drive_recall','collect_recall']].mean().round(5))
 print(r.groupby('mode').ba.std())
def binom(a,b):
 n=int(a+b);return min(1.,sum(comb(n,i) for i in range(int(min(a,b))+1))*2/(2**n))
def ci(arr):
 return np.quantile(np.random.default_rng(60183).choice(arr,size=(20000,len(arr)),replace=True).mean(axis=1),[.025,.975])
def checkarm(a,ref):
 r=a.merge(ref,on=['case_id','arm'],suffixes=['','_ref'],validate='one_to_one')
 assert len(r)==len(a)
 for k in ['episode_seed','num_sheep','num_herders','num_outliers','num_outlier_sheep','outlier_group_sizes','repeat_idx']:
  assert r[k].fillna('-').equals(r[k+'_ref'].fillna('-')),k
 return r
def compare(mode):
 if mode=='current':
  d=pd.concat([concat('paired/*.csv'),concat('both/*.csv')],ignore_index=True)
 else:d=concat(mode+'/*.csv')
 n=600 if mode=='fresh' else 3000
 assert len(d)==n*6 and len(d.drop_duplicates(['case_id','arm']))==n*6
 assert (d.steps.between(1,1000)&(d.success|(d.steps==1000))).all()
 full=d[d.arm=='full'].sort_values('case_id')
 assert full.episode_seed.is_unique and len(full)==n
 ref=pd.read_csv(os.environ['V']+'/evaluation/data/ablation_episode_results_r50.csv')
 ref=ref[ref.variant_key.isin(['full','assignment_head_removed_all_visible'])].copy()
 ref['arm']=ref.variant_key.replace({'assignment_head_removed_all_visible':'legacy'})
 if mode!='fresh':
  match=checkarm(d[d.arm.isin(['full','legacy'])],ref)
  summary=[]
  for arm,g in match.groupby('arm'):
   z={'arm':arm,'cases':len(g)}
   for k in ('success','steps','drive_steps','collect_steps','first_mode','switches'):
    z[k+'_same']=(g[k]==g[k+'_ref']).sum()
   summary.append(z)
  export(pd.DataFrame(summary),mode+'_reproduction')
  print(mode,'reproduction',summary)
 else:assert set(ref.episode_seed).isdisjoint(full.episode_seed)
 rows=[]
 for arm,z in d.groupby('arm'):
  a=checkarm(z,full.assign(arm=arm))
  if arm in ('near','all','both'):
   other=full if arm!='both' else d[d.arm=='geom']
   m=checkarm(z,other.assign(arm=arm))
   for k in ('success','steps','drive_steps','collect_steps','switches','first_mode'):
    assert (m[m.num_herders==1][k]==m[m.num_herders==1][k+'_ref']).all(),(mode,arm,k)
  a['saved']=a.steps-a.steps_ref
  a['gain']=a.success_ref.astype(int)-a.success.astype(int)
  for h in (0,1,2,3):
   b=a[a.num_herders==h] if h else a
   blocks=b.groupby(['num_herders','num_sheep','num_outliers'])[['saved','gain']].mean()
   assert len(blocks)==(20 if h else 60)
   lo,hi=ci(blocks.saved.values);cl,ch=ci(blocks.gain.values)
   wins=(b.gain==1).sum();losses=(b.gain==-1).sum()
   rows.append(dict(arm=arm,H=h,N=len(b),success=b.success.sum(),sr=b.success.mean(),mean_steps=b.steps.mean(),saved=b.saved.mean(),step_lo=lo,step_hi=hi,sr_gain=b.gain.mean(),sr_lo=cl,sr_hi=ch,full_only=wins,control_only=losses,mcnemar_p=binom(wins,losses),step_diff_pairs=(b.saved!=0).sum(),within500=(b.success&(b.steps<=500)).mean()))
 out=pd.DataFrame(rows)
 print(mode,out.query('H==0')[['arm','success','sr','mean_steps','step_lo','step_hi','mcnemar_p']].round(4).to_string(index=False))
 export(d.sort_values(['arm','case_id']),mode+'_episodes')
 export(out,mode+'_summary')
def drive(stage):
 base=Path('early' if stage=='early' else '.')
 d=concat(str(base/'drive_eval/*.csv'))
 assert len(d)==10800
 assert d[['budget','train_seed','arm','case_id']].duplicated().sum()==0
 assert d.groupby('case_id').episode_seed.nunique().max()==1
 assert d.episode_seed.nunique()==300 and d.groupby(['budget','train_seed','arm','num_herders','num_sheep']).size().eq(20).all()
 assert (d.steps.between(1,1000)&(d.success|(d.steps==1000))).all()
 for p in sorted((base/'logs').glob('*.txt')):
  lines=p.read_text().splitlines()
  assert [int(l.split()[1]) for l in lines if l.startswith('SAVED')]==[65536,262144]
 g=d.groupby(['budget','arm','train_seed']).agg(n=('success','size'),success=('success','sum'),sr=('success','mean'),steps=('steps','mean')).reset_index()
 h=g.groupby(['budget','arm']).agg(success=('success','sum'),sr=('sr','mean'),seed_sd=('sr','std'),steps=('steps','mean')).reset_index()
 print(stage,h.round(4).to_string(index=False))
 export(g,stage+'_seed');export(h,stage+'_summary')
 export(d.sort_values(['budget','arm','train_seed','case_id']),stage+'_episodes')
 export(d.groupby(['budget','arm','train_seed','num_herders','num_sheep']).agg(n=('success','size'),sr=('success','mean'),steps=('steps','mean')).reset_index(),stage+'_condition')
if __name__=='__main__':
 for item in sys.argv[1:]:
  if item=='cv':summary_cv()
  elif item in ('early','mixed'):drive(item)
  else:compare(item)
