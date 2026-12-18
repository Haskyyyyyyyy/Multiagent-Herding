from summarize import *
x=pd.read_csv(save/'cv_predictions.csv')
base=pd.read_csv(save/'simple_predictions.csv')
h=x.merge(base,on=['row','fold','mode','seed'],validate='1:1',how='left')
r=[]
for mode,g in h.groupby('mode'):
 rng=np.random.default_rng(4086)
 group=g.groupby(['fold','truth']).size().unstack(fill_value=0).values
 draw=rng.integers(12,size=(20000,12))
 den=group[draw].sum(1)
 draw=draw[(den>0).all(1)];den=group[draw].sum(1)
 estimates={}
 for pred in (['pred','linear16','last_lr','presence'] if mode in ('tokens','subset') else ['pred']):
  z=g.assign(right=(g[pred]==g.truth)).groupby(['fold','truth']).right.sum().unstack(fill_value=0).values
  boot=(z[draw].sum(1)/den).mean(1)
  point=(z.sum(0)/group.sum(0)).mean()
  estimates[pred]=(point,boot)
  lo,hi=np.quantile(boot,[.025,.975])
  r.append([mode,pred,point,lo,hi,len(draw)])
  if pred!='pred':
   lo,hi=np.quantile(estimates['pred'][1]-boot,[.025,.975])
   r.append([mode,'net_minus_'+pred,estimates['pred'][0]-point,lo,hi,len(draw)])
o=pd.DataFrame(r,columns=['mode','comparison','estimate','lo','hi','valid_draws']);export(o,'cv_trial_bootstrap')
print(o.round(4).to_string(index=False))
