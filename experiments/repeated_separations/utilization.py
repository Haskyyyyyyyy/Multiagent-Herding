"""Exploratory descriptions of switching intensity. Positive differences mean more for Learn."""
from pathlib import Path
import numpy as np,pandas as pd
from analyze import holm
out=Path('results')
d=pd.read_csv(out/'episodes.csv')
w=pd.read_csv(out/'events.csv')
d['active_fraction']=d.collect_steps/d.steps
s=w[w.wave>1].groupby(['case_id','arm']).collect60.mean().rename('later_collect60')
d=d.merge(s.reset_index(),on=['case_id','arm'],validate='1:1')
cols=['active_fraction','collect_steps','starts','rolechanges','active60_later','later_collect60','stable_later','outfrac_later']
d.groupby('arm')[cols].mean().to_csv(out/'usage.csv')
a=d[d.arm=='Learn'].set_index('case_id').sort_index()
b=d[d.arm=='Both'].set_index('case_id').sort_index()
assert a.index.equals(b.index)
rng=np.random.default_rng(864)
D=(a[cols]-b[cols]).values
z=[]
for j in range(40):
 n=rng.multinomial(30,np.repeat(1/30,30),size=(500,48)).reshape(500,-1)
 z.append(n@D/len(D))
l,h=np.quantile(np.vstack(z),[.025,.975],axis=0)
r=pd.DataFrame({'mean_learn':a[cols].mean(),'mean_geometry':b[cols].mean(),'difference':D.mean(0),'lo':l,'hi':h})
print(r.round(4).to_string());r.to_csv(out/'usage_differences.csv')
p=pd.read_csv(out/'paired.csv')
aux=p[(p['first']=='Learn')&p.second.isin(['Persist','Nearest','Threshold'])&(p.metric=='success')&(p.waves==0)].copy()
aux['holm3']=holm(aux.p)
aux.to_csv(out/'auxiliary_success.csv',index=False)
print(aux[['second','p','holm3']].to_string(index=False))
