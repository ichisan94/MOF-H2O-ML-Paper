from refits import *
from scipy.stats import rankdata
def order(x):return np.argsort(-x,kind='stable')
def metrics(t,v):
 k=int(np.ceil(.05*len(t)));b=t>=-3
 def end(d):
  hit=np.isin(order(d*v),order(d*t)[:k])
  return [hit[:k].mean(),hit[:k].mean()*len(t)/k,np.where(hit)[0][(k-1)//2]+1]
 return end(1)+end(-1)+[(rankdata(v)[b].mean()-(b.sum()+1)/2)/(~b).sum()]
a=pd.read_csv('matched/20.csv');j=a.row.values;u=g[j];idx=[np.where(u==c)[0] for c in np.unique(u)]
rng=np.random.default_rng(130)
scores=[a[c].values for c in ['reg','cat9','tail','ET']]
om=pd.read_csv('new/full20.csv').set_index('row').loc[j,'OM'].values
def delta(ii):
 r=np.array([metrics(y[j[ii]],v[ii]) for v in scores]);return np.vstack([r[0]-r[1:],r[2]-r[1],r[0]-metrics(y[j[ii]],om[ii])])
base=delta(np.arange(len(j)))
diff=np.array([delta(rng.permutation(np.concatenate([idx[k] for k in rng.integers(len(idx),size=len(idx))]))) for _ in range(2000)])
out=[]
for h,n in enumerate(['Hydrophilicity','Upper 5%','Extra Trees','Upper minus hydro','Reg. minus OM']):
 for l,k in enumerate(['Strong recall','Strong enrichment','Strong checks','Weak recall','Weak enrichment','Weak checks','Class AUC']):
  if h>=3 and l>0:continue
  if h==1 and l>=3:continue
  out.append([n,k,base[h,l],*np.quantile(diff[:,h,l],[.025,.975])])
pd.DataFrame(out,columns=['Comparator','Metric','Δ','2.5%','97.5%']).to_csv('new/paired.csv',index=False)
out=[]
for name,ids,sd in [('Ln',L[j],.5),('OMS',X.OMS.values[j],.5),('Group',g[j],.5),('Metal',M.iloc[j].astype(str).agg(''.join,axis=1),.5),('Tag',np.arange(len(j)),np.where(H[j],1,.25))]:
 z=np.unique(ids,return_inverse=True)[1]
 hits=[]
 for _ in range(500):
  t=y[j]+rng.normal(size=z.max()+1)[z]*sd
  hits.append([np.isin(order(v)[:21],order(t)[:21]).sum() for v in [y[j],*scores[:3]]])
 out.append([name,*['%g [%g, %g]'%tuple(np.percentile(c,[50,5,95])) for c in np.array(hits).T]])
pd.DataFrame(out,columns=['Shift','Retained','Regression','Hydrophilicity','Upper 5%']).to_csv('new/shifts.csv',index=False)
