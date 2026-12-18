from pathlib import Path
import os
import numpy as np,pandas as pd
import train_entity_relation_classifier as t,relabel_highlevel_real as h
R=Path(os.environ['TRAJECTORY_ROOT'])
trials=h.load_shoal_trials(R)+h.load_ovis_trials(R)
print('Loaded',len(trials))
windows,sums=h.extract_windows(trials)
print('Extracted',len(windows))
events={f"{x.dataset}:{x.trial_id}":h.collect_events_for_trial(x,sums[f"{x.dataset}:{x.trial_id}"])[0] for x in trials}
a=h.add_highlevel_labels(windows,events)
a=a[a.active & a.behavior.isin(['drive','collect'])].reset_index(drop=True)
a.to_csv('highconf.csv',index=False)
b=pd.read_csv(R/'trajectory_behavior_analysis/highlevel_real_only_bundle/clustering/balanced_highlevel_labeled_windows.csv')
k=['dataset','trial_id','start_idx','end_idx','behavior']
print(a.groupby(k[:2]+['behavior']).size(),len(a),len(b))
assert len(b.merge(a,on=k))==len(b)==1042
a[k].merge(b[k].assign(orig_id=range(len(b))),how='left',on=k,validate='1:1').to_csv('windows.csv',index=False)
idx={(x.dataset,x.trial_id):x for x in trials}
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
def build(frame):
 return np.stack([s['tokens'] for s in t.build_sequences(frame,idx,sums,16,'trial_final')])
with ProcessPoolExecutor(int(os.environ.get('WORKERS', '4')),mp_context=mp.get_context('fork')) as ex:
 x=np.concatenate(list(ex.map(build,[a.iloc[i:i+32] for i in range(0,len(a),32)])))
print(x.shape,np.isfinite(x).all())
assert len(x)==len(a) and np.isfinite(x).all()
np.save('tokens.npy',x)
