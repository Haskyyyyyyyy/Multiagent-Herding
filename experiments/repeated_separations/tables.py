import pandas as pd,numpy as np
from pathlib import Path
def read(t):return pd.read_csv('results/'+t+'.csv')
ov=read('overall').set_index('arm')
pr=read('paired')
labels={'V2':'原版学习策略','Rule':'原开关 + 几何规则','Learn':'重复收集 + 全学习','Nearest':'最近分配 + 学习切换','Threshold':'学习分配 + 规则切换','Both':'重复收集 + 全规则','Persist':'最近分配 + 连续 5 帧触发','Drive':'仅 Drive'}
pct=lambda x:f'{100*x:.2f}%'
def pv(x):return '—' if not np.isfinite(x) else ('<0.001' if x<.001 else f'{x:.3f}')
rows=['## 全部策略','', '| 高层决策 | 成功数 / 1,440 | 成功率 | 平均步数 | 后续分离归群率 | 后续平均离群比例 | 多次启动收集的回合 |','|---|---:|---:|---:|---:|---:|---:|']
for a,l in labels.items():
 z=ov.loc[a]
 rows.append(f'| {l} | {int(z.wins)} | {pct(z.success)} | {z.steps:.1f} | {pct(z.stable_later)} | {pct(z.outfrac_later)} | {pct(z.multi)} |')
rows+=['','“全规则”仅指高层分配和切换。各方法沿用相同的低层网络。原版收集完成或超时后，满足置信度阈值时会关闭本回合后续收集。重复收集版关闭这一限制，保留 90 步锁定上限，无需告知事件时刻，不重新训练。','',
'## 配对比较','',
'所有差值以正数表示左侧方法更好。成功率和归群率按百分点计，步数取右侧减左侧，包含超时回合。方括号内为分层配对重采样的 95% 区间。A、B 为两批独立的 720 个场景。','',
'| 左侧与右侧 | 指标 | 总体差值 [95% 区间] | A | B | p |','|---|---|---:|---:|---:|---:|']
for a,b,tag in [('Learn','Both','重复收集，学习 vs. 规则'),('V2','Rule','原开关，学习 vs. 规则'),('Learn','Nearest','仅替换分配头'),('Learn','Threshold','仅替换分类器'),('Learn','Persist','学习 vs. 5 帧规则'),('Learn','Drive','学习 vs. 仅 Drive'),('Learn','V2','允许重复收集 vs. 原版')]:
 for key,desc in [('success','成功率'),('steps','节省步数'),('stable_later','后续归群率')]:
  z=pr[(pr['first']==a)&(pr.second==b)&(pr.metric==key)&(pr.waves==0)].iloc[0]
  rows.append(f'| {tag} | {desc} | {z.benefit:+.2f} [{z.low:+.2f}, {z.high:+.2f}] | {z.A:+.2f} | {z.B:+.2f} | {pv(z.p)} |')
rows+=['','## 不同分离强度下的主对照','',
'两种方法均允许重复收集。每行 360 个配对场景，p 值在每个指标的四个分组内做 Holm 校正。分组结果属于探索性分析。','',
'| 分离安排 | 学习成功率 | 规则成功率 | 差值（百分点） | 校正 p | 节省步数 | 后续归群率差（百分点） |','|---|---:|---:|---:|---:|---:|---:|']
for w in (3,5):
 for g in (1,2):
  sub=pr[(pr['first']=='Learn')&(pr.second=='Both')&(pr.waves==w)&(pr.groups==g)].set_index('metric')
  z=sub.loc['success']
  rows.append(f"| {w} 次，每次 {g} 群 | {pct(z.first_mean)} | {pct(z.second_mean)} | {z.benefit:+.2f} | {pv(z.p_holm4)} | {sub.loc['steps'].benefit:+.2f} | {sub.loc['stable_later'].benefit:+.2f} |")
Path('tables.md').write_text('\n'.join(rows)+'\n')
