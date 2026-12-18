from pathlib import Path
import os,sys,multiprocessing as mp,random,torch,numpy as np
from concurrent.futures import ThreadPoolExecutor
import subprocess
# Apply the archived PPO workflow in memory. Seed process-local streams
# and save checkpoints at exactly matched environment-step budgets.
def child(name,seed):
 import herding_marl_sb3_skill as s
 torch.set_num_threads(1); mp.set_start_method('fork',force=True)
 def init(i):
  random.seed(i);np.random.seed(i);torch.manual_seed(i)
 init(seed)
 worker=s.worker
 def seeded(*p):
  init(seed*100+mp.current_process()._identity[-1])
  worker(*p)
 s.worker=seeded
 src=Path(s.__file__).read_text()
 body=src[src.index('def run_training():'):src.index('if __name__ == "__main__":')]
 marker='    envs.close()'
 assert body.count(marker)==1
 body=body.replace(marker,'''        if global_step in (65536,262144):
            save_checkpoint(agent, os.path.join(model_dir, str(global_step)+".pt"), ep, global_step, args.task, train_cfg)
            print("SAVED",global_step,ep,time.time(),flush=True)
    envs.close()''')
 body=body.replace('            buffer.clear()','            print("UPDATE",global_step,len(buffer),time.time(),flush=True)\n            buffer.clear()')
 exec(compile(body,'seeded_ppo','exec'),s.__dict__)
 sys.argv=['ppo', '--load_model',f'bc/{name}.pt','--run_name',name]+'''--task drive --skip_optimizer_load --init_log_std -0.45 --lr 0.00020 --num_envs 8 --buffer_size 8192 --max_steps 262144 --eval_every 99999 --log_every 20 --max_episode_steps 1000 --drive_level 0 --curriculum_success_threshold 0.85 --curriculum_window 120 --scale_env_by_sheep --base_sheep 20 --base_arena_size 15.0 --base_goal_radius 3.0 --arena_scale_power 0.5 --goal_scale_power 0.6 --drive_spread_reward 105.0 --drive_mean_goal_progress_reward 95.0 --drive_tail_goal_progress_reward 45.0 --drive_outside_goal_progress_reward 95.0 --entropy_coef_start 0.010 --entropy_coef_min 0.002 --entropy_decay_steps 2000000 --disable_train_videos'''.split()
 print(sys.argv,flush=True)
 s.run_training()
def launch(p):
 name=p.stem
 if Path('models',name,'262144.pt').exists():return
 with open('logs/'+name+'.txt','w') as fp:
  x=subprocess.run([sys.executable,'-u',__file__,name],stdout=fp,stderr=subprocess.STDOUT)
 x.check_returncode()
 print(name,x.returncode,flush=True)
if len(sys.argv)==1:
 Path('logs').mkdir(exist_ok=True)
 with ThreadPoolExecutor(int(os.environ.get('TRAIN_JOBS', '1'))) as pool:list(pool.map(launch,sorted(Path('bc').glob('*.pt'))))
else:child(sys.argv[1],int(sys.argv[1].split('_')[-1]))
