from pathlib import Path
import os
import numpy as np,pandas as pd
import train_entity_relation_classifier as t,relabel_highlevel_real as h
R=Path(os.environ['TRAJECTORY_ROOT'])
trials=h.load_shoal_trials(R)+h.load_ovis_trials(R)
print('Loaded',len(trials))
sums={f"{x.dataset}:{x.trial_id}":t.summarize_trial(x) for x in trials}
a=pd.read_csv('highconf.csv')
def velocity(points,i,dt):
 if i<=0 or not (t.finite2(points[i]) and t.finite2(points[i-1])): return np.zeros(2,dtype=np.float32)
 return (np.asarray(points[i],dtype=np.float32)-np.asarray(points[i-1],dtype=np.float32))/max(dt,1e-8)
t.velocity=velocity
idx={(x.dataset,x.trial_id):x for x in trials}
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
def build(frame):
 return np.stack([s['tokens'] for s in t.build_sequences(frame,idx,sums,16,'trial_final')])
with ProcessPoolExecutor(int(os.environ.get('WORKERS', '4')),mp_context=mp.get_context('fork')) as ex:
 x=np.concatenate(list(ex.map(build,[a.iloc[i:i+32] for i in range(0,len(a),32)])))
print(x.shape,np.isfinite(x).all())
assert len(x)==len(a) and np.isfinite(x).all()
x[:,:,-1,:]=0; np.save('backward.npy',x)
