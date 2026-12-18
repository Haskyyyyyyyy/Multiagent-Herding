from pathlib import Path
import numpy as np,pandas as pd,torch,os,json
import train_entity_relation_classifier as t
d=pd.read_csv('windows.csv')
w=d.dropna(subset=['orig_id']).sort_values('orig_id').reset_index(names='id')
X=np.load('tokens.npy')
ck=torch.load(os.environ['V']+'/models/ours/real_behavior_classifier_v2.pt',map_location='cpu',weights_only=False)
train,val,test=t.split_windows(w,.7,.15,20260710)
z=X[train.id].astype('float64')
norm=ck["metadata"]["feature_normalizer"]
mean,std=[np.array(norm[key],dtype='float32') for key in ['mean','std']]
print('Normalization error',abs(z.mean((0,1,2))-mean).max(),abs(z.std((0,1,2),ddof=1).clip(.001)-std).max())
m=t.EntityRelationClassifier(16,6,8)
m.load_state_dict(ck['model']);m.eval()
with torch.no_grad():
 p=m(torch.from_numpy((X[test.id]-mean)/std))['logits'].softmax(-1).numpy()[:,1]
def ticks(a):
 return np.linspace(a.start_idx,a.end_idx-1,16).round().astype(int)
def stats(a):
 b=train[(train.trial_id==a.trial_id)&(train.dataset==a.dataset)&(train.start_idx<a.end_idx)&(train.end_idx>a.start_idx)]
 return (len(b),len(set(ticks(a)) & {i for row in b.itertuples() for i in ticks(row)}))
test[['overlap','sampled']]=[stats(a) for a in test.itertuples()]
test['p']=p
test['correct']=((test.behavior=='collect')==(p>.5))
print(test.groupby(test.overlap>0).correct.agg(['sum','size']))
print('test matched',test.correct.sum(),'overlap',(test.overlap>0).sum(),'shared',(test.sampled>0).sum())
test.to_csv('frozen_windows.csv',index=False)
print('trivial detection')
for ix in [d.index,w.id]:
 y=d.loc[ix].behavior=='collect'
 for stat in [X[ix,-1,2:5,-1].max(1)>0,X[ix,:,2:5,-1].max((1,2))>0]:
  print(len(ix),t.confusion_stats(y.to_numpy().astype(int),stat.astype(int))['balanced_acc'])
