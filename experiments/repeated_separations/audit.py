from run import *
import inspect,ast,textwrap
src=ast.parse(textwrap.dedent(inspect.getsource(e.worker_run_method)))
node,=[n for n in ast.walk(src) if isinstance(n,ast.Call) and ast.unparse(n.func)=='ClassifierTopKTargetRouterPolicy']
factory=ast.parse(textwrap.dedent(inspect.getsource(build)))
new,=[n for n in ast.walk(factory) if isinstance(n,ast.Call) and ast.unparse(n.func)=='e.ClassifierTopKTargetRouterPolicy']
assert ast.unparse(new)=='e.'+ast.unparse(node)
data=pd.read_csv(os.environ['W']+'/results/compatible_episodes.csv',keep_default_na=False,dtype={'outlier_group_sizes':str})
data=data.query("num_herders>=2 and num_sheep in [20,30,50] and arm in ['full','both'] and repeat_idx==0")
assert len(data)==48
def check(c):
 p=build()
 cfg={k:c[k] for k in cases[0] if k in c}
 r=run_one(p,cfg,'V2' if c['arm']=='full' else 'Rule',True)['episode']
 for k in ('steps','success','collect_steps','switches'):
  assert c[k]==r[k],(c['case_id'],c['arm'],k,c[k],r[k])
 return [c['case_id'],c['episode_seed'],c['arm'],c['steps'],r['steps'],c['success'],r['success'],r['collect_steps'],r['switches']]
if __name__=='__main__':
 with mp.get_context('fork').Pool(int(os.environ.get('WORKERS', '4'))) as pool:out=pool.map(check,data.to_dict('records'))
 pd.DataFrame(out,columns=['case','seed','arm','reference_steps','observed_steps','reference_success','observed_success','collect_steps','switches']).to_csv('audit.csv',index=False)
 print('PASS',len(out),'episode-level tests with no interventions, policy constructor identical to V2')
