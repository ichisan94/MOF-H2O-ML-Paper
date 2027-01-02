from analysis import *
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
fig,axes=plt.subplots(1,3,figsize=(12,4.3))
fig.subplots_adjust(left=.06,bottom=.17,top=.84,right=.99,wspace=.3)
plt.rcParams.update({'font.size':11})
curves=[]
for i,folder in enumerate(['tune','strict']):
 pred=pd.read_csv(folder+'/predictions_tuned.csv')
 scores=pred.Expanded_stack.values
 ranking=top(scores,len(y))
 axis=axes[i]
 axis.plot([-9,5],[-9,5],ls='--',color='#738091',zorder=0)
 for idx,clr,lab in [(~tag,'#146975','Untagged'),(tag,'#b14817','High loading')]:
  axis.scatter(y[idx],scores[idx],s=8,color=clr,alpha=.53,linewidths=0,label=lab)
 axis.set(xlim=(-9,5),ylim=(-9,5),xticks=range(-8,5,2),yticks=range(-8,5,2),xlabel='Reported y',ylabel='Predicted y')
 axis.set_aspect('equal');axis.legend(loc='lower right',frameon=False,markerscale=2,fontsize=9)
 axis.set_title(['a   Source groups','b   Connected components'][i],loc='left',weight='bold')
 hits=[]
 for n in range(88):
  sel=np.r_[ranking[ln[ranking]][:87-n],ranking[~ln[ranking]][:n]]
  v=info(sel);hits.append(v[5]);curves.append([folder,n,*v])
 axes[2].plot(range(88),hits,label=['Source','Component'][i],lw=2,color=['#146975','#b14817'][i],linestyle=['-','--'][i])
 axes[2].scatter([20],[hits[20]],marker=['s','o'][i],s=35,color=['#146975','#b14817'][i])
axes[2].set(xlabel='Places without lanthanides',ylabel='Total leaders recovered',xlim=(-1,88),ylim=(0,70),xticks=[0,20,40,60,87])
axes[2].set_title('c   Fixed budget of 87',loc='left',weight='bold')
axes[2].legend(loc='lower left',frameon=False)
for ax in axes:ax.spines[['top','right']].set_visible(False)
fig.savefig('component.png',dpi=240)
pd.DataFrame(curves,columns='scheme other_places groups Ln_selected tagged Ln_hits other_hits total balanced_pct'.split()).to_csv('allocation_curve.csv',index=False)
