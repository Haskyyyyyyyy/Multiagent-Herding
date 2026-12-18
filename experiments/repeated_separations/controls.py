import run as r
from run import *
def never(self,env,obs):
 self._observe_classifier_only(env,obs)
 self.last_p_collect=np.zeros(len(obs),dtype=np.float32)
 self.last_p_collect_step=env.step_count
 return self.last_p_collect
def delayed(self,env,obs):
 self._observe_classifier_only(env,obs)
 assert np.array_equal(self.role_encoder.latest_visibility_owners(env),self._visible)
 self.last_p_collect=(self._counts>=5).astype(np.float32)
 self.last_p_collect_step=env.step_count
 return self.last_p_collect
oldact=router.act
def act(self,env,obs):
 if env.step_count==0 and getattr(self,'_prev_env',None) is not env:
  self._prev_env=env; self._previous_t=-1;self._counts=np.zeros(len(obs),int)
 if env.step_count!=self._previous_t:
  self._previous_t=env.step_count
  self._visible=nearest(e.get_summary(env))
  self._counts=(self._counts+1)*np.isin(np.arange(len(obs)),self._visible)
 return oldact(self,env,obs)
def custom(policy,arm):
 set_arm(policy,'Both')
 router.act=act if arm=='Persist' else oldact
 router._p_collect=delayed if arm=='Persist' else never
if __name__=='__main__':
 r.set_arm=custom
 jobs=list(product(('Drive','Persist'),range(0,len(cases),3)));random.Random(561).shuffle(jobs)
 with mp.get_context('fork').Pool(int(args0[0])) as pool:
  for i,_ in enumerate(pool.imap_unordered(job,jobs),1):
   if i%20==0:print('progress',i,len(jobs),time.ctime(),flush=True)
 print('COMPLETE',flush=True)
