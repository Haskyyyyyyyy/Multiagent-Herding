import sys,os,torch,random,numpy as np
from pathlib import Path
from torch.nn import functional as F
import herding_marl_sb3_skill as s
from multiprocessing import get_context
def train(job):
 arm,seed=job
 torch.set_num_threads(1)
 torch.manual_seed(seed);random.seed(seed);np.random.seed(seed)
 actor=s.BranchedActor()
 if arm!='scratch':
  d=np.load('bc/'+arm+'.npz')
  tensors=[torch.from_numpy(d[k]) for k in d.files]
  assert len(tensors[0])==4673
  opt=torch.optim.AdamW(actor.parameters(),lr=.0003,weight_decay=1e-4)
  for ep in range(120):
   losses=[]
   for ind in torch.randperm(4673).split(384):
    obs=[t[ind] for t in tensors]
    pred=actor(*obs[:6])[0]; label=obs[6]
    cos=F.cosine_similarity(pred-obs[0][:,:2],label-obs[0][:,:2],dim=1)
    loss=F.smooth_l1_loss(pred,label)+.25*(1.-cos).mean()
    opt.zero_grad(set_to_none=True);loss.backward()
    torch.nn.utils.clip_grad_norm_(actor.parameters(),1.)
    opt.step(); losses.append(loss.item())
   if ep in (0,59,119):print(arm,seed,ep+1,np.mean(losses),flush=True)
   assert np.isfinite(losses).all()
 torch.save({'actor':actor.state_dict(),'arm':arm,'seed':seed},f'bc/{arm}_{seed}.pt')
if __name__=='__main__':
 with get_context('fork').Pool(int(os.environ.get('TRAIN_JOBS', '1'))) as pool:
  pool.map(train,[(a,b) for a in ('real','relabel','sim','scratch') for b in (7121,7122,7123)])
