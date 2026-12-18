import pandas as pd,numpy as np,os,json,glob
from pathlib import Path
from scipy.stats import binomtest
from analyze import holm
def load(folder):
 eps=[];ev=[]
 for f in sorted(glob.glob(folder+'/chunks/*.json')):
  for x in json.load(open(f)):
   row=x['episode'];eps.append(row)
   for w in x['events']:ev.append(dict(**w,arm=row['arm'],case_id=row['case_id'],episode_seed=row['episode_seed'],num_sheep=row['num_sheep'],groups=row['groups'],waves=row['waves']))
 d=pd.DataFrame(eps)
 z=pd.DataFrame(ev)
 assert not d.duplicated(['arm','case_id']).any()
 assert d.groupby('case_id').arm.nunique().eq(5).all() and d.groupby('episode_seed').init_hash.nunique().eq(1).all()
 assert z.groupby(['episode_seed','wave']).shock.nunique().eq(1).all()
 assert z.groupby(['arm','case_id']).size().equals(z.groupby(['arm','case_id']).waves.first())
 assert (d.loc[d.success==0].steps==1000).all() and d.steps.between(281,1000).all()
 assert d[d.arm=='Drive'].collect_steps.eq(0).all()
 assert z.groupby(['arm','case_id','wave']).size().eq(1).all() and z.groupby('arm').size().nunique()==1
 assert (z.requested[z.valid==1]==z.outside[z.valid==1]).all()
 assert z.placed[z.valid==1].eq(z.requested[z.valid==1]).all()
 z['exact']=z.radii.eq('6.0,6.0')|z.radii.eq('6.0' if folder=='confirm' else '4.5')
 z['stable']=z.recovery<=60
 z['outfrac']=z.outlier_sum/(60*z.num_sheep)
 for sub,end in [(z,''),(z[z.wave>1],'_later')]:
  d=d.merge(sub.groupby(['arm','case_id'])[['valid','exact','stable','outfrac','recovery','spent_pre']].mean().add_suffix(end).reset_index(),on=['arm','case_id'],validate='1:1')
 if folder=='confirm':
  assert len(d)==4800 and len(z)==19200 and d.episode_seed.nunique()==480
  assert d.groupby(['arm','episode_seed'])['groups'].nunique().eq(2).all()
  assert d.groupby(['arm','num_herders','num_sheep','waves','groups']).size().eq(40).all()
  assert set(d.episode_seed).isdisjoint(pd.read_csv('cases.csv').episode_seed)
  assert z.requested.eq(4).all()
 else:
  assert len(d)==2160 and len(z)==8640 and d.episode_seed.nunique()==432
  assert d.groupby(['arm','num_herders','num_sheep','num_outliers','waves','groups']).size().eq(6).all()
  h=pd.read_csv(os.environ['W']+'/results/compatible_episodes.csv',dtype={'outlier_group_sizes':str},keep_default_na=False)
  h=h[h.arm.isin(['full','both'])].copy()
  h['arm']=h.arm.replace({'full':'V2','both':'Rule'})
  d0=d[d.arm.isin(['V2','Rule'])]
  m=d0.merge(h,on=['case_id','episode_seed','num_herders','num_sheep','num_outliers','num_outlier_sheep','outlier_group_sizes','arm'],validate='1:1',suffixes=['','_static'])
  assert len(m)==864
  m[['arm','case_id','episode_seed','success','steps','success_static','steps_static']].to_csv('results/initial_static.csv',index=False)
 d.to_csv('results/'+folder+'_episodes.csv',index=False)
 z.to_csv('results/'+folder+'_events.csv',index=False)
 print(folder,'episodes',len(d),'scheduled',len(z),'realized',z.valid.sum(),'nominal',z.exact.sum(),'not placed',(z.placed==0).sum())
 return d
rng=np.random.default_rng(121884)
def compute(folder,d):
 metrics=['success','steps','stable_later','outfrac_later','collect_steps','starts','recovery_later']
 factor=np.array([100,-1,100,-100,-1,-1,-1])
 rows=[];summ=[]
 controls=[('Learn','Both'),('V2','Rule'),('V2','Drive'),('Learn','Drive'),('Learn','V2')]
 diffs={}
 for k in ([1,2] if folder=='confirm' else [0]):
  cells=['num_herders','num_sheep','waves'] if k else ['num_herders','num_sheep','num_outliers','waves','groups']
  q=d[d.groups==k] if k else d
  blocks={a:g.sort_values(cells+['episode_seed']).reset_index(drop=True) for a,g in q.groupby('arm')}
  n=len(blocks['V2']);nb=40 if k else 6
  for a,g in blocks.items():
   assert g.episode_seed.equals(blocks['V2'].episode_seed)
   assert g.groupby(cells).size().eq(nb).all()
   summ.append(dict(arm=a,groups=k,n=n,win=g.success.sum(),**g[metrics].mean().to_dict()))
  diffs[k]=[]
  for a,b in controls:
   left=blocks[a];right=blocks[b]
   delta=(left[metrics].values-right[metrics].values)*factor
   diffs[k].append(delta)
   weights=rng.multinomial(nb,np.repeat(1/nb,nb),size=(20000,n//nb)).reshape(20000,n)
   boot=(weights@delta)/n
   low,high=np.quantile(boot,[.025,.975],axis=0)
   wins=(delta[:,0]>0).sum();losses=(delta[:,0]<0).sum()
   strict=(left.exact==1)&(right.exact==1)&(left.valid==1)&(right.valid==1)
   valid=(left.valid==1)&(right.valid==1)
   for j,m in enumerate(metrics):
    p=binomtest(wins,wins+losses).pvalue if j==0 and wins+losses else np.nan
    rows.append(dict(first=a,second=b,groups=k,n=n,metric=m,benefit=delta[:,j].mean(),low=low[j],high=high[j],p=p,only_first=wins if j==0 else None,only_second=losses if j==0 else None,exact_n=strict.sum(),exact_benefit=delta[strict,j].mean(),valid_n=valid.sum(),valid_benefit=delta[valid,j].mean()))
  if k:
   if k==1:seeds=blocks['V2'].episode_seed
   else:assert seeds.equals(blocks['V2'].episode_seed)
 if folder=='confirm':
  for j,(a,b) in enumerate(controls):
   delta=diffs[2][j][:,0]-diffs[1][j][:,0]
   w=rng.multinomial(40,np.repeat(1/40,40),size=(20000,12)).reshape(20000,480)
   lo,hi=np.quantile((w@delta)/480,[.025,.975])
   p=((np.abs((rng.integers(0,2,size=(20000,480),dtype=np.int16)*2-1)@delta)>=abs(delta.sum())-1e-7).sum()+1)/20001
   rows.append(dict(first=a,second=b,groups=0,n=480,metric='two_minus_one',benefit=delta.mean(),low=lo,high=hi,p=p))
 tab=pd.DataFrame(rows)
 if folder=='confirm':
  for k,g in tab.query('metric=="success"').groupby(['first','second']):
   tab.loc[g.index,'p_holm2']=holm(g.p)
 ag=pd.DataFrame(summ)
 print(ag[['arm','groups','n','win','success','steps','stable_later','collect_steps']].round(4).to_string(index=False))
 print(tab[tab.metric.isin(['success','two_minus_one'])][['first','second','groups','benefit','low','high','p','exact_n','exact_benefit']].round(5).to_string(index=False))
 ag.to_csv('results/'+folder+'_overall.csv',index=False)
 tab.to_csv('results/'+folder+'_pairs.csv',index=False)
 d.groupby(['arm']+cells+(['groups'] if folder=='confirm' else []))[metrics].mean().reset_index().to_csv('results/'+folder+'_cells.csv',index=False)
if __name__=='__main__':
 for name in ['initial','confirm']:compute(name,load(name))
