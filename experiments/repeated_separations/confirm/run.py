from v2 import *
from itertools import product
from hashlib import sha256
import json, torch
assert np.__version__=='1.26.2'
assert args.max_steps==1000
torch.set_num_threads(1)
arms=['V2','Rule','Learn','Both','Drive']
cases=[]
for cohort,H,N,waves,groups,rep in product('C',(2,3),(20,30,50),(3,5),(1,2),range(40)):
 i=len(cases)
 cases.append(dict(case_id=i,cohort=cohort,num_herders=H,num_sheep=N,waves=waves,groups=groups,repeat_idx=rep,
   episode_seed=321800013+10007*((i//80)*40+rep),num_outliers=0,num_outlier_sheep=0,num_outlier_groups=0,outlier_group_sizes=''))
def never(self,env,obs):
 self._observe_classifier_only(env,obs)
 self.last_p_collect=np.zeros(len(obs),dtype=np.float32)
 self.last_p_collect_step=env.step_count
 return self.last_p_collect
def set_arm(policy,arm):
 e.predict_visibility_owners=nearest if arm in ('Rule','Nearest','Both') else original_owners
 router._p_collect=never if arm=='Drive' else geometric if arm in ('Rule','Threshold','Both') else original_switch
 policy.collect_once_after_complete=arm in ('V2','Rule')
 assert policy.hold_until_complete and policy.max_lock_steps==90 and policy.target_conditioned_collect and policy.mask_drive_outlier_inputs
 assert policy.budget_mode=='independent_owner_target' and policy.role_decode=='p_collect'
def init(policy,c):
 e.set_seed(c['episode_seed'])
 scale,side,radius=e.compute_scaled_params_from_args(c['num_sheep'],args)
 env=e.create_skill_env(c['num_herders'],arena_size=side,max_steps=args.max_steps)
 obs=e.reset_env_for_case(env,c)
 e.apply_scaled_env_post_reset(env,arena_size=side,goal_radius=radius)
 e.apply_sheep_dynamics_overrides(env,args)
 policy.reset(env)
 _,mode=policy.act(env,obs) # identical warm call as release run_hybrid_episode
 return env,obs,mode
def fingerprint(env):
 return sha256(np.array([r.get_state()[:3] for r in env.env.robots],dtype=float).tobytes()+np.array(env.env.goal_point).tobytes()).hexdigest()[:20]
def split(env,c,t):
 s=e.get_summary(env);p=s['partition']; k=c['groups']; n=c['num_sheep']
 rng=np.random.default_rng([c['episode_seed'],t,20261218])
 ids=np.asarray(p['sheep_ids']);assert len(ids)==n
 order=rng.permutation(np.sort(ids)); angles=rng.uniform(-np.pi,np.pi,2)
 ranking=rng.permutation(96)
 sig=sha256(order.tobytes()+angles.tobytes()+ranking.tobytes()).hexdigest()[:18]
 core=set(p['core_ids']); chosen=[int(i) for i in order if i in core][:4]
 dist=6.0
 rec=dict(t=t,shock=sig,before=len(p['outlier_ids']),core_n=len(core),placed=0,valid=0,ids='',radii='',outside=0,requested=4,after=len(p['outlier_ids']),angles='')
 if len(core)<7:return rec,[]
 # Select separated directions about the pre-intervention centroid. Avoid collisions and edges.
 ctr=p['core_centroid']; old=p['sheep_positions'][~np.isin(ids,chosen)]
 side=env.env.arena_length
 pts=[];used=[];rs=[]
 for j in range(k):
  offset=.28*np.array([np.cos(angles[j]),np.sin(angles[j])])
  for radius in (dist,dist+.5,dist+1.,dist+1.5,dist+2.,dist+2.5):
   phi=ranking*np.pi/48.
   xy=ctr+radius*np.stack([np.cos(phi),np.sin(phi)],1)
   feasible=(xy.min(1) >=.91)&(xy.max(1)<=side-.91)
   feasible &= (((xy[:,None]-old[None])**2).sum(-1).min(1) > 2.14**2)
   feasible &= (((xy[:,None]-s['dog_positions'][None])**2).sum(-1).min(1) > 1.14**2)
   if j:feasible &= (((xy-used[0])**2).sum(1)> (dist*.90)**2)
   if feasible.any():
    center=xy[np.where(feasible)[0][0]]
    used.append(center);rs.append(radius)
    if k==2:pts.extend([center+offset,center-offset])
    else:
     ortho=np.array([-offset[1],offset[0]])
     pts.extend([center+offset+ortho,center+offset-ortho,center-offset+ortho,center-offset-ortho])
    break
  else:return rec,[]
 for u,(i,pt) in enumerate(zip(chosen,pts)):
  r=env.env.robots[i];r.x=float(pt[0]);r.y=float(pt[1])
  r.theta=float((angles[u//2]+(u%2)*np.pi+np.pi)%(2*np.pi)-np.pi) # same ID headings under both topologies
  env.env.sheep_velocities[i-env.num_herders]=0.
 env.env.gcm=env.env._get_center_of_mass()
 post=e.get_summary(env)['partition'];outside=set(post['outlier_ids'])
 groups=[set(v) for v in post['outlier_group_ids']]
 valid=(set(chosen) in groups) if k==1 else all(set(chosen[j:j+2]) in groups for j in range(0,len(chosen),2))
 rec.update(placed=len(chosen),ids=','.join(map(str,chosen)),outside=len(outside.intersection(chosen)),valid=int(valid),after=len(outside),
   radii=','.join(map(str,rs)),angles=','.join(f'{np.arctan2((point-ctr)[1],(point-ctr)[0]):.5f}' for point in used))
 return rec,chosen
def run_one(policy,c,arm,control=False):
 set_arm(policy,arm)
 env,obs,prev=init(policy,c); stamp=fingerprint(env)
 times=[] if control else ([40,160,280] if c['waves']==3 else [40,100,160,220,280])
 events=[];active=None;first_goal=-1;collect_steps=0;starts=0;switches=0;rolechanges=0
 ever=False;slot=0;poststarts=0;last=np.zeros(c['num_herders'],bool);spent_at=-1
 for t in range(1000):
  if t in times:
   rec,selected=split(env,c,t)
   obs=env._get_observations()
   rec.update(wave=len(events)+1,spent_pre=int(policy.collect_phase_spent),active_pre=int(last.any()),outlier_sum=0,collect60=0,starts60=0,recovery=61,first_collect=61,goal_absorbed=0)
   active=rec;events.append(active);stable=0
  action,mode=policy.act(env,obs)
  if policy.collect_phase_spent and spent_at<0:spent_at=t
  cur=policy.last_skill_ids>0
  iscollect=bool(cur.any());start=int(iscollect and not last.any())
  starts+=start;poststarts+=int(start and t>=100);rolechanges+=int((cur!=last).sum())
  last=cur;collect_steps+=int(iscollect);switches+=int(mode!=prev);prev=mode
  obs,_,done,info=env.step(action)
  hit=bool(info['goal_event'])
  if hit and first_goal<0:first_goal=t+1
  success=hit and (not times or t>=times[-1])
  if active is not None:
   dt=t+1-active['t']
   active['collect60']+=int(iscollect);active['starts60']+=start
   if iscollect and active['first_collect']==61:active['first_collect']=dt
   pos,ids=env._get_active_sheep_positions()
   part=env._partition_flock(pos,ids)
   active['outlier_sum']+=len(part['outlier_ids'])
   stable=stable+1 if selected and set(selected).issubset(part['core_ids']) else 0
   if active['recovery']==61 and (stable>=5 or (success and selected)):
    active['recovery']=dt if stable<5 else dt-4
    active['goal_absorbed']=int(stable<5)
   if dt==60 or success:active=None
  if success:break
  # Prior arrival is not terminal during the scheduled challenge. goal_event is per-step.
  if hit:env.success=False
 assert len(events)==len(times)
 result=dict(**c,arm=arm,init_hash=stamp,success=int(success),steps=t+1,collect_steps=collect_steps,starts=starts,poststarts=poststarts,rolechanges=rolechanges,switches=switches,spent_at=spent_at,first_goal=first_goal)
 return dict(episode=result,events=events)
P=None
def job(job):
 global P
 arm,idx=job
 out=save/f'{arm}_{idx:04}.json'
 if out.exists():return
 if P is None:P=build()
 rows=[run_one(P,x,arm) for x in cases[idx:idx+3]]
 out.with_suffix('.tmp').write_text(json.dumps(rows,allow_nan=False))
 out.with_suffix('.tmp').replace(out)
if __name__=='__main__':
 if args0[0]=='pilot':
  p=build()
  for arm in ('Learn','Both'):
   r=run_one(p,cases[719],arm)
   print(arm,len(r['events']),[(w['placed'],w['valid'],w['radii']) for w in r['events']])
 else:
  pd.DataFrame(cases).to_csv('cases.csv',index=False)
  jobs=list(product(arms,range(0,len(cases),3)));random.Random(39487).shuffle(jobs)
  with mp.get_context('fork').Pool(int(args0[0])) as pool:
   for i,_ in enumerate(pool.imap_unordered(job,jobs),1):
    if i%30==0:print('progress',i,len(jobs),time.ctime(),flush=True)
  print('COMPLETE',flush=True)
