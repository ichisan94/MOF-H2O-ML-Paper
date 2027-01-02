from pathlib import Path
import numpy as np,pandas as pd
import matplotlib.pyplot as plt
base=Path(__file__).resolve().parent
w=pd.read_csv(base/'within_family.csv')
a=pd.read_csv(base/'allocation_curve.csv')
blue='#153952';teal='#00746c';rust='#b34418'
plt.rcParams.update({'axes.spines.right':False,'axes.spines.top':False,'axes.titleweight':'bold','font.size':11,'axes.labelcolor':blue,'text.color':blue,'axes.edgecolor':'#8d9faa','xtick.color':blue,'ytick.color':blue})
fig=plt.figure(figsize=(9,7.1));gs=fig.add_gridspec(2,2,left=.09,bottom=.09,top=.92,right=.965,hspace=.59,wspace=.28)
for ix,key in enumerate(['Source','Component']):
 ax=fig.add_subplot(gs[0,ix])
 for m,col,mkr in [('CatBoost',blue,'o'),('Expanded stack',rust,'s')]:
  z=w[(w.Grouping==key)&(w.Rule=='Matched')&(w.Model==m)]
  ax.plot(z.Places,z.Hits,color=col,marker=mkr,label=m,lw=2)
 ax.set(xticks=[5,10,20,30],ylim=(0,6.6),yticks=range(7),xlabel='Nonlanthanide nominations')
 if ix==0:ax.set_ylabel('Hits among 19 leaders')
 ax.set_title(['a   Source groups','b   Connected components'][ix],loc='left')
 ax.legend(loc='lower right',frameon=False,fontsize=9,ncol=2,columnspacing=.9,handlelength=1.6)
ax=fig.add_subplot(gs[1,:])
for key,lab,c,ls in [('tune','Source groups',teal,'-'),('strict','Connected components',rust,'--')]:
 d=a[a.scheme==key]
 ax.plot(d.other_places,d.total,color=c,ls=ls,lw=2,label=lab)
ax.scatter([20],[61],color=blue,zorder=4,s=35)
ax.annotate('20 places, 61 hits in both rankings',xy=(20,61),xytext=(31,68),arrowprops={'arrowstyle':'-','color':blue},fontsize=10)
ax.set_title('c   Expanded stack at 87 total nominations',loc='left')
ax.set(xlabel='Places allocated to frameworks without lanthanides',ylabel='Hits among 87 leaders',xlim=(0,87),ylim=(0,76),xticks=[0,10,20,30,40,50,60,70,80,87])
ax.legend(frameon=False,loc='lower left')
fig.savefig(base/'coverage.png',dpi=300)
