import itertools,glob,json,os
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import binomtest

root=Path('results');root.mkdir(exist_ok=True)
arms=['V2','Rule','Learn','Nearest','Threshold','Both','Persist','Drive']
dims=['cohort','num_herders','num_sheep','waves','groups']
def export(d,name):d.to_csv(root/(name+'.csv'),index=False,float_format='%.10g')
def ingest():
 eps=[];events=[]
 for file in sorted(glob.glob('chunks/*.json')):
  for x in json.load(open(file)):
   row=x['episode'];events.extend([dict(case_id=row['case_id'],arm=row['arm'],**e) for e in x['events']])
   eps.append(row)
 d=pd.DataFrame(eps).sort_values(['arm','case_id']).reset_index(drop=True)
 assert set(d.arm)==set(arms) and len(d)==11520 and not d.duplicated(['case_id','arm']).any()
 assert d.groupby('case_id').init_hash.nunique().eq(1).all() and d.groupby('case_id').episode_seed.nunique().eq(1).all()
 assert d.episode_seed.nunique()==1440 and d.groupby(dims+['arm']).size().eq(30).all()
 assert d.steps.between(281,1000).all() and d[d.success==0].steps.eq(1000).all()
 assert d.query("arm=='Drive'").collect_steps.eq(0).all() and d.query("arm not in ['V2','Rule']").spent_at.eq(-1).all()
 assert d.query("arm=='Rule'").starts.max()<=1
 assert d.loc[d.success==1,'first_goal'].ge(0).all()
 for col in ['success','steps','collect_steps','starts','spent_at']:
  assert d[col].notna().all()
 e=pd.DataFrame(events).merge(d[['case_id','arm','num_sheep','steps','success']+dims[:2]+dims[3:]],on=['arm','case_id'],validate='m:1')
 assert len(e)==46080 and not e.duplicated(['case_id','arm','wave']).any()
 assert e.groupby(['case_id','wave']).shock.nunique().eq(1).all()
 assert (e.groupby(['case_id','arm']).size()==e.groupby(['case_id','arm']).waves.first()).all()
 assert ((e.t==40+(e.wave-1)*np.where(e.waves==3,120,60))&(e.t<e.steps)).all()
 assert e.query('valid==1').eval('placed==requested and placed==outside').all()
 assert e.duplicated(['case_id','t','arm']).sum()==0
 assert e.recovery.between(1,61).all()
 assert (e.query('placed==0').recovery==61).all()
 e['stable']=(e.recovery<=60).astype(int)
 e['outfrac']=e.outlier_sum/(60*e.num_sheep)
 e['active60']=(e.collect60>0).astype(int)
 e['restarted60']=(e.starts60>0).astype(int)
 e['exact']=(e.radii==np.where(e.groups==1,'4.5','6.0,6.0')).astype(int)
 e['early_goal']=(e.steps<e.t+60).astype(int)
 metrics=['stable','recovery','outfrac','active60','restarted60','spent_pre','valid','exact','goal_absorbed','early_goal']
 for h,suffix in [(e,''),(e[e.wave>1],'_later'),(e[e.wave==1],'_first')]:
  d=d.merge(h.groupby(['arm','case_id'])[metrics].mean().add_suffix(suffix).reset_index(),on=['arm','case_id'],validate='1:1')
 d['multi']=(d.starts>1).astype(int)
 d['pre_goal']=d.first_goal.between(0,280).astype(int)
 d['post_final']=d.steps-280
 assert len(d)==11520
 export(d,'episodes');export(e,'events')
 export(e.groupby('arm').agg(scheduled=('valid','size'),valid=('valid','sum'),exact=('exact','sum'),absorbed=('goal_absorbed','sum'),early=('early_goal','sum'),moved=('placed','sum'),unplaced=('placed',lambda x:(x==0).sum())).reset_index(),'exposure')
 export(e.groupby(['arm','waves','groups','wave'])[metrics].mean().reset_index(),'by_wave')
 return d,e
def stats(d):
 ms=['success','steps','collect_steps','multi','starts','rolechanges','stable','outfrac','recovery','stable_later','outfrac_later','recovery_later','active60_later','restarted60_later','spent_pre_later','pre_goal','exact','valid']
 for keys,name in [([], 'overall'),(['cohort'],'cohorts'),(['waves','groups'],'schedule'),(dims,'cells'),(['num_herders'],'herders')]:
  g=d.groupby(['arm']+keys)
  export(g[ms].mean().assign(n=g.size(),wins=g.success.sum()).reset_index(),name)
def exact(w,l):
 return binomtest(int(w),int(w+l)).pvalue if w+l else 1.
def holm(p):
 z=np.asarray(p);k=np.argsort(z);res=np.empty(len(z))
 res[k]=np.minimum(1,np.maximum.accumulate(z[k]*np.arange(len(z),0,-1)))
 return res
def compare(d):
 # Benefit contrasts positive if the first method does better.
 keys=['success','steps','stable','outfrac','recovery','stable_later','outfrac_later','recovery_later']
 scale=np.array([100,-1,100,-100,-1,100,-100,-1])
 contrasts=[('Learn','Both'),('V2','Rule'),('Learn','Nearest'),('Learn','Threshold'),('Learn','Persist'),('Learn','Drive'),('Learn','V2'),('Both','Rule'),('V2','Drive'),('V2','Both'),('Rule','Both'),('Threshold','Both'),('Nearest','Both')]
 ds={arm:d[d.arm==arm].sort_values('case_id').reset_index(drop=True) for arm in arms}
 blocks=ds['Learn'][dims]
 rows=[];rng=np.random.default_rng(7662)
 for w,g in [(0,0),(3,1),(3,2),(5,1),(5,2)]:
  idx=blocks.index[(blocks.waves==w)&(blocks.groups==g)] if w else blocks.index
  assert (blocks.iloc[idx].groupby(dims).size()==30).all()
  b=np.array([list(x.index) for _,x in blocks.loc[idx].groupby(dims)])
  # Paired 20,000 bootstrap replicates, resampling cases within each cohort x configuration.
  diffs=np.column_stack([(ds[a][keys].values[idx]-ds[c][keys].values[idx])*scale for a,c in contrasts])
  boot=[]
  for _ in range(40):
   counts=rng.multinomial(30,np.full(30,1/30),size=(500,len(b))).reshape(500,-1)
   boot.append((counts@diffs)/len(idx))
  # Cases are stored in cohort x configuration x repeat order.
  assert np.array_equal(b.ravel(),idx.to_numpy())
  ci=np.quantile(np.vstack(boot),[.025,.975],axis=0)
  for j,(a,c) in enumerate(contrasts):
   left=ds[a].iloc[idx];right=ds[c].iloc[idx]
   swing=left.success-right.success
   wins=int((swing>0).sum());loss=int((swing<0).sum())
   for k,m in enumerate(keys):
    off=j*len(keys)+k
    diff=diffs[:,off]
    rows.append(dict(first=a,second=c,waves=w,groups=g,n=len(idx),metric=m,first_mean=left[m].mean(),second_mean=right[m].mean(),benefit=diff.mean(),low=ci[0,off],high=ci[1,off],A=diff[left.cohort.values=='A'].mean(),B=diff[left.cohort.values=='B'].mean(),win=wins if k==0 else np.nan,loss=loss if k==0 else np.nan,p=exact(wins,loss) if k==0 else np.nan))
 x=pd.DataFrame(rows)
 # Two-sided paired sign-flip tests on secondary metrics for both main contrasts. Use shared sign vectors.
 for (a,c),g in x.groupby(['first','second']):
  if (a,c) not in contrasts[:2]:continue
  for w,gg in [(0,0),(3,1),(3,2),(5,1),(5,2)]:
   mask=(blocks.waves==w)&(blocks.groups==gg) if w else blocks.waves>0
   dif=(ds[a][keys].values-ds[c][keys].values)[mask]*scale
   val=np.abs(dif.sum(0))
   count=np.zeros(len(keys))
   for _ in range(40):
    S=rng.integers(0,2,size=(500,len(dif)),dtype=np.int8).astype(float)*2-1
    count+=(np.abs(S@dif)>=val-1e-8).sum(0)
   for m,ct in zip(keys[1:],count[1:]):
    x.loc[(x['first']==a)&(x.second==c)&(x.waves==w)&(x.groups==gg)&(x.metric==m),'p']=(1+ct)/20001
 for _,grp in x[(x.waves>0)&x.p.notna()].groupby(['first','second','metric']):
  x.loc[grp.index,'p_holm4']=holm(grp.p)
 export(x,'paired')
 common=[]
 for a,c in contrasts:
  for attr in ('valid','exact'):
   mask=(ds[a][attr]==1)&(ds[c][attr]==1)
   first=ds[a].loc[mask];second=ds[c].loc[mask]
   common.append(dict(first=a,second=c,criterion=attr,n=len(first),**dict(zip(keys,((first[keys]-second[keys]).mean()*scale).values))))
 export(pd.DataFrame(common),'sensitivity')
if __name__=='__main__':
 d,e=ingest();stats(d);compare(d)
 print('PASS',len(d),'episodes',len(e),'events',d.case_id.nunique(),'paired scenarios')
