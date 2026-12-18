import numpy as np, pandas as pd, torch, sys,os,copy,time,warnings,json
from pathlib import Path
from torch.nn import functional as F
import train_entity_relation_classifier as t
torch.set_num_threads(1)
warnings.filterwarnings('ignore',message='enable_nested_tensor.*')
root=Path("cv"); root.mkdir(exist_ok=True)
data=pd.read_csv('windows.csv')
ids=data.dataset+':'+data.trial_id
groups=sorted(set(ids)); assert len(groups)==12
idx=data.index[data.orig_id.notna()].to_numpy()
Y=(data.behavior=='collect').astype(int).to_numpy()
device='cuda'
def run(mode,fold,seed):
 stem=root/f'{mode}_{fold}_{seed}'
 if stem.with_suffix('.csv').exists(): return
 t.set_seed(seed)
 test=groups[fold]
 val=[groups[(fold+j)%12] for j in (1,2)]
 if not len(set(Y[ids.isin(val)]))==2: val.append(groups[(fold+3)%12])
 tr=np.where(~ids.isin(val+[test]))[0]; va=np.where(ids.isin(val))[0]; te=np.where(ids==test)[0]
 assert len(set(Y[va]))==2 and set(ids[tr]).isdisjoint(set(ids[va])|set(ids[te]))
 if mode=='subset':
  tr,va,te=[np.intersect1d(z,idx) for z in [tr,va,te]]
 rng=np.random.default_rng(seed)
 m=np.bincount(Y[tr]).min()
 tr=np.sort(np.concatenate([rng.choice(tr[Y[tr]==j],m,replace=False) for j in range(2)]))
 raw=np.load(('tokens' if mode=='subset' else mode)+'.npy')
 mean=raw[tr].astype('float64').mean((0,1,2)).astype('float32')
 std=raw[tr].astype('float64').std((0,1,2),ddof=1).clip(.001).astype('float32')
 X=torch.tensor((raw-mean)/std,device=device)
 y=torch.tensor(Y,device=device)
 model=t.EntityRelationClassifier(16,6,8).to(device)
 opt=torch.optim.AdamW(model.parameters(),lr=.0008,weight_decay=.0001)
 best=-1e10
 with open(str(stem)+'.json','w') as fp:json.dump(dict(test=test,val=val,train=sorted(set(ids[tr])),tr=tr.tolist(),va=va.tolist(),te=te.tolist(),mean=mean.tolist(),std=std.tolist()),fp)
 def predict(indices):
  model.eval()
  with torch.inference_mode():return torch.cat([model(z)['logits'] for z in X[indices].split(96)])
 trace=[]
 for epoch in range(1,91):
  model.train()
  for b in torch.as_tensor(tr,device=device)[torch.randperm(len(tr),device=device)].split(96):
   opt.zero_grad(set_to_none=True)
   z=model(t.augment_tokens(X[b],.015,.02))['logits']
   F.cross_entropy(z,y[b]).backward()
   torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
   opt.step()
  logits=predict(va)
  pred=logits.argmax(-1).cpu().numpy()
  ba=np.mean([(pred[Y[va]==c]==c).mean() for c in (0,1)])
  loss=F.cross_entropy(logits,y[va]).item()
  trace.append([epoch,ba,loss])
  if ba-.015*loss>best:
   best=ba-.015*loss; state=copy.deepcopy(model.state_dict()); ep=epoch
 model.load_state_dict(state)
 p=predict(te).softmax(-1)[:,1].cpu().numpy()
 assert np.isfinite(p).all()
 d=data.iloc[te].copy()
 d['row']=te; d['p']=p; d['truth']=Y[te]; d['pred']=(p>.5).astype(int)
 d['seed']=seed;d['fold']=fold;d['mode']=mode;d['epoch']=ep
 np.savetxt(str(stem)+'.log',trace)
 torch.save({k:v.cpu() for k,v in state.items()},str(stem)+'.pt')
 d.to_csv(str(stem)+'.tmp',index=False);os.replace(str(stem)+'.tmp',str(stem)+'.csv')
 print(time.strftime('%T'),mode,seed,fold,test,ep,len(tr),len(te),round((d.pred==d.truth).mean(),4),flush=True)
for seed in (20260710,20260711,20260712):
 for fold in range(12):
  run(sys.argv[1],fold,seed)
