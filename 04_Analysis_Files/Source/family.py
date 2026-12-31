from pathlib import Path
Path("figures").mkdir(exist_ok=True)
import pandas as pd,numpy as np
from scipy.stats import hypergeom
from sklearn.metrics import roc_auc_score
rows=[]
for k in range(21):
 d=pd.read_csv(f'matched/{k}.csv');n=len(d);m=int(np.ceil(n*.05));t=d.nlargest(m,'ref');w=d.nlargest(m,'reg')
 r=dict(seed=k,N=n,budget=m,positives=int(t.lan.sum()),selected=int(w.lan.sum()))
 for nm,val in [('ln',True),('other',False)]:
  j=d[d.lan==val];x=j.index.isin(t.index);a=j.index.isin(w.index);hits=(x&a).sum();r[nm+'hits']=hits;r[nm+'mean']=a.sum()*x.mean();r[nm+'auc']=roc_auc_score(x,j.reg) if 0<x.sum()<len(j) else np.nan
 r['expectation']=r['lnmean']+r['othermean'];r['excess']=r['lnhits']+r['otherhits']-r['expectation'];r['elementRule']=m*t.lan.sum()/d.lan.sum()
 rows.append(r)
out=pd.DataFrame(rows);print(out.tail(1).T);print(out.iloc[:20].median(),(out.iloc[:20].excess>0).sum())
out.to_csv('stats/family.csv',index=False)
import matplotlib.pyplot as plt
fig,axes=plt.subplots(1,2,figsize=(8,3.6),layout='constrained')
a,b=axes;w=out.iloc[:20];m=pd.read_csv('stats/matched.csv').iloc[:20];i=np.arange(1,21)
for x,l,c in [(m.reg,'Regression','#255278'),(m.cat9,'Hydrophilicity','#C04F24'),(m['tail'],'Upper 5%','#008176')]:a.plot(i,x/m.k,{'#255278':'o-','#C04F24':'^--','#008176':'s:'}[c],ms=3,label=l,c=c)
for x,l,c in [(m.reg,'Regression','#255278'),(w.expectation,'Family-matched mean','#C04F24')]:b.plot(i,x,{'#255278':'o-','#C04F24':'^--','#008176':'s:'}[c],ms=3,label=l,c=c)
for ax,title,lab in [(a,'a   Same tree depth','Recall'),(b,'b   Chemical composition','Upper-tail hits')]:
 ax.spines[['top','right']].set_visible(False);ax.legend(fontsize=8,frameon=False,ncol=1,loc='upper right');ax.set(xlabel='Partition',ylabel=lab,title=title,xticks=[1,5,10,15,20]);ax.set_ylim(0,1.15 if ax==a else 24)
fig.savefig('figures/family.png',dpi=280)
