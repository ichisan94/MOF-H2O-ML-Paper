from refits import *
import matplotlib.pyplot as plt
z=pd.read_csv('new/strata.csv');w=z.iloc[:20]
print(w.agg(['min','median','max']).T.assign(primary=z.iloc[20]))
print(w.tagged.sum(),w.k.sum(),(w.tagged==w.k).sum())
q=pd.read_csv('new/primary_ranks.csv')
for k in ['regRank','tailRank','OMRank','cat9Rank','ETRank']:
 print(k,q[(q.refRank<=21)&(q[k]<=21)&(q.regRank>21)].ref.tolist())
print(q.loc[q.tagged].groupby('Ln').error.describe())
fig,(a,b)=plt.subplots(1,2,figsize=(8.3,4.1),layout='constrained')
for x,c,l,mark in [('reg','#245479','Regression','o'),('hyd','#b54c21','Hydrophilicity','^'),('upper','#097669','Upper 5%','s')]:
 for j,p in enumerate(['Full','Filtered','Refit']):
  v=w[p+'_'+x];y=2-j+{'reg':.19,'hyd':0,'upper':-.19}[x]
  a.plot([v.min(),v.max()],[y,y],lw=1.5,c=c)
  a.scatter(v.median(),y,c=c,s=35,marker=mark,label=l if j==0 else None)
a.set(xlim=(-.02,1),ylim=(-.5,3.3),yticks=[0,1,2],yticklabels=['Refit','Filtered','Full'],xlabel='Strong-binder recall',title='a   High-loading exclusion')
a.legend(fontsize=8,frameon=False,loc='upper left')
for j,(h,l,c,m) in enumerate([(False,'Other','#245479','o'),(True,'Lanthanide','#b54c21','^')]):
 t=q[q.Ln==h];b.scatter(t.actual,t.pred,marker=m,facecolors='none',edgecolors=c,s=20,alpha=.65,label=l)
 t=t[t.tagged];b.scatter(t.actual,t.pred,marker=m,c=c,s=23)
b.plot([-7,5],[-7,5],'k:',lw=.9);b.set(xlabel='Reference y',ylabel='Predicted y',title='b   Primary test set',ylim=(-7,5));b.legend(frameon=False,fontsize=8,loc='upper left')
for ax in (a,b):ax.spines[['top','right']].set_visible(False);ax.grid(alpha=.12)
fig.savefig('figures/loading.png',dpi=300)
