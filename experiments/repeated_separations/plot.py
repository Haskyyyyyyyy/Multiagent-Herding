import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd,numpy as np
from matplotlib.ticker import MaxNLocator
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'svg.fonttype':'none','axes.unicode_minus':True})
rows=pd.read_csv('results/paired.csv')
fig,axes=plt.subplots(1,3,figsize=(12.3,5.15))
fig.subplots_adjust(left=.232,right=.974,bottom=.18,top=.78,wspace=.24)
fig.text(.022,.915,'Repeated flock separations',fontsize=19,weight='bold',color='#172e45')
fig.text(.022,.85,'Positive differences favor learning. Repeated collection is enabled except in the original V2 comparison.',fontsize=11,color='#354d62')
labels=['Original V2 vs. geometry','Learned vs. geometry','Learned vs. 5-frame rule','Learned vs. Drive only','3 events, one pair each','3 events, two pairs each','5 events, one pair each','5 events, two pairs each']
pos=[8.5,7.5,6.5,5.5,3.6,2.6,1.6,.6]
blue='#125b92';green='#067467';ink='#19334a'
for i,(metric,title) in enumerate([('success','Success gain (pp)'),('steps','Steps saved'),('stable_later','Later recovery gain (pp)')]):
 ax=axes[i]
 data=[]
 for a,b,w,g in [('V2','Rule',0,0),('Learn','Both',0,0),('Learn','Persist',0,0),('Learn','Drive',0,0),('Learn','Both',3,1),('Learn','Both',3,2),('Learn','Both',5,1),('Learn','Both',5,2)]:
  t=rows[(rows.metric==metric)&(rows['first']==a)&(rows.second==b)&(rows.waves==w)&(rows.groups==g)].iloc[0]
  data.append(t)
 ax.set_ylim(-.05,9.1)
 ax.set_axisbelow(True)
 ax.grid(axis='x',c='#dde4e8',lw=.65)
 ax.axvline(0,c='#344d60',lw=1,ls='--',zorder=0)
 ax.axhspan(7.08,7.92,color='#ebf4f9',zorder=-1)
 ax.set_title(title,fontsize=11.5,pad=10,color=ink,fontweight='bold')
 for j,(y,t) in enumerate(zip(pos,data)):
  c=green if j>=4 else blue
  ax.plot([t.low,t.high],[y,y],c=c,lw=2,solid_capstyle='round')
  ax.scatter([t.benefit],[y],s=36 if j==1 else 28,marker='D' if j==1 else 'o',color=c,zorder=4)
  if i==0:ax.text(-.07,y,labels[j],va='center',ha='right',transform=ax.get_yaxis_transform(),fontsize=9.4,weight='bold' if j==1 else 'normal',color=ink)
 if i==0:ax.text(-.89,4.52,'Learned vs. rule by schedule',transform=ax.get_yaxis_transform(),weight='bold',color=green,fontsize=9.8)
 ax.set_yticks([])
 ax.margins(x=.1)
 ax.xaxis.set_major_locator(MaxNLocator(nbins=5,integer=True))
 ax.tick_params(axis='x',labelsize=9.5,length=0,pad=6,labelcolor='#344d60')
 for s in ax.spines.values():s.set_visible(False)
fig.text(.022,.063,'95% paired bootstrap intervals, 1,440 scenarios overall, 360 per schedule. Recovery is assessed over 60 steps from the second event onward.',fontsize=8.9,color='#354d62')
for ext in ['svg','png','pdf']:fig.savefig('dynamic_effects.'+ext,dpi=160,facecolor='white')
