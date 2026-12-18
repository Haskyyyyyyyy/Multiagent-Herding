"""No fitting for presence rule. Logistic baselines use only each fold's training rows."""
import torch,json
from summarize import *
torch.set_num_threads(1)
def model_fit(f,tr,te,y):
 x=f[tr]
 avg=x.mean(0);std=x.std(0).clip(1e-6)
 a=torch.tensor((x-avg)/std,dtype=torch.float64)
 b=torch.tensor(y[tr],dtype=a.dtype)
 w=torch.zeros(a.size(1)+1,dtype=a.dtype,requires_grad=True)
 opt=torch.optim.LBFGS([w],max_iter=200,line_search_fn="strong_wolfe")
 def closure():
  opt.zero_grad()
  loss=torch.nn.functional.binary_cross_entropy_with_logits(a@w[:-1]+w[-1],b,reduction='sum')+.5*w[:-1].square().sum()
  loss.backward();return loss
 opt.step(closure)
 coeff=w.detach().numpy()
 p=((f[te]-avg)/std)@coeff[:-1]+coeff[-1]
 return p>0
d=pd.read_csv('windows.csv')
x=np.load('tokens.npy').astype(float)
y=(d.behavior=='collect').to_numpy()
rows=[]; preds=[]
for mode in ('tokens','subset'):
 for seed in (20260710,20260711,20260712):
  g=[]
  for fold in range(12):
   m=json.load(open(f'cv/{mode}_{fold}_{seed}.json'));tr,te=m['tr'],m['te']
   z=pd.DataFrame(dict(row=te,fold=fold,mode=mode,seed=seed,y=y[te].astype(int),presence=(x[te,-1,2:5,-1].max(1)>0).astype(int)))
   for name,feature in [('last_lr',x[:,-1]),('linear16',x)]:
    z[name]=model_fit(feature.reshape(len(x),-1),tr,te,y).astype(int)
   g.append(z)
  g=pd.concat(g);preds.append(g)
  for name in ('presence','last_lr','linear16'):
   cm=pd.crosstab(g.y,g[name]).to_numpy()
   rows.append(dict(mode=mode,seed=seed,n=len(g),method=name,ba=np.mean(cm.diagonal()/cm.sum(1)),macro_f1=np.mean(2*cm.diagonal()/(cm.sum(1)+cm.sum(0)))))
o=pd.DataFrame(rows)
print(o.groupby(['mode','method'])[['ba','macro_f1']].mean())
export(o,'simple_classifiers');export(pd.concat(preds),'simple_predictions')
