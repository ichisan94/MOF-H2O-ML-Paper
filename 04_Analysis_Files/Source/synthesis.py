from run import *
import glob
from math import factorial as fact
from scipy.stats import pearsonr
def save(k,data):
 df=pd.DataFrame(data);df.to_csv('stats/'+k+'.csv',index=False);return df
def score(j,p,q):
 t=y[j];z=b[j];n=len(t);k=int(np.ceil(n*.05))
 def hits(d,w):
  return len(set(np.argsort(-d*t,kind='stable')[:k])&set(np.argsort(-d*w,kind='stable')[:k]))
 return dict(n=n,pos=z.sum(),R2=r2_score(t,p),MAE=mean_absolute_error(t,p),RMSE=root_mean_squared_error(t,p),rho=spearmanr(t,p).statistic,AUC=roc_auc_score(z,q),MCC=matthews_corrcoef(z,q>=.5),regMCC=matthews_corrcoef(z,p>=-3),Brier=brier_score_loss(z,q),k=k,high=hits(1,p),low=hits(-1,p),highq=hits(1,q),lowq=hits(-1,q),tailbias=np.mean((p-t)[t>=0]) if (t>=0).any() else np.nan)
rows=[]
for f in sorted(glob.glob('extra/*.csv')):
 h=pd.read_csv(f);j=h.row.values
 rows.append(dict(key=f[6:-4],train=h.ntrain.iloc[0],**score(j,h.p.values,h.q.values)))
for nm in ['cross','union']:
 h=pd.concat([pd.read_csv(f'extra/{nm}{i}.csv') for i in range(5)]).sort_values('row')
 assert (h.row.values==np.arange(len(y))).all()
 rows.append(dict(key=nm+'All',train=np.nan,**score(h.row.values,h.p.values,h.q.values)))
save('experiments',rows)
pred=pd.read_csv('predictions.csv');p=pred.CatBoost.values;q=pred.C_ET.values
rows=[]
for nm in models():
 w=pred[nm].values
 for part,j in [('train',tr),('test',te)]:
  u=score(j,w[j],w[j] if nm.startswith("C_") else 1/(1+np.exp(-w[j])));rows.append(dict(model=nm,set=part,**{k:u[k] for k in ['high','low','k','AUC']}))
save('retrieval',rows)
rows=[]
for kind,sub in [('metal',d.CMoNet_metal_types),('net',d.CMoNet_topology_database),('both',d.CMoNet_metal_types+'_'+d.CMoNet_topology_database)]:
 for val,idx in sub.groupby(sub).groups.items():
  j=np.array(idx);c=A[j,11]==1
  if min(c.sum(),(~c).sum())<3:continue
  rows.append(dict(type=kind,category=val,yes=c.sum(),no=(~c).sum(),openrate=b[j][c].mean(),closedrate=b[j][~c].mean(),diff=b[j][c].mean()-b[j][~c].mean(),meanDiff=y[j][c].mean()-y[j][~c].mean(),weight=c.sum()*(~c).sum()/len(c)))
f=save('strata',rows)
for k,w in f.groupby('type'):print(k,len(w),w.yes.sum()+w.no.sum(),(w['diff']>0).sum(),np.average(w['diff'],weights=w.weight))
rows=[]
for label,j in [('all',np.arange(len(y))),('train',tr),('test',te)]+[('fold'+str(i+1),v) for i,(u,v) in enumerate(cv)]:
 rows.append(dict(set=label,n=len(j),groups=len(set(g[j])),pos=b[j].sum(),oms=int(A[j,11].sum()),unknown=int(A[j,-1].sum()),mean=y[j].mean(),std=y[j].std(ddof=1),median=np.median(y[j]),tail=(y[j]>=0).sum()))
save('population',rows)
rows=[]
for k,j in d.groupby('CMoNet_group_id_withOMS').groups.items():
 j=np.array(j);rows.append(dict(group=k,n=len(j),pos=b[j].sum(),span=np.ptp(y[j]),conflict=len(set(b[j]))>1,split='test' if j[0] in te else 'train'))
save('groups',rows)
rows=[]
for k,j in d.groupby('CMoNet_metal_types').groups.items():
 if len(j)<10:continue
 j=np.asarray(j);rows.append(dict(metal=k,n=len(j),pos=b[j].sum(),rate=b[j].mean(),oms=A[j,11].mean(),median=np.median(y[j]),tail=sum(y[j]>=0)))
save('metals',pd.DataFrame(rows).sort_values('n',ascending=False))
rng=np.random.default_rng(42);rows=[]
for sd in [.05,.1,.25,.5,1]:
 for i in range(500):
  w=y[te]+rng.normal(0,sd,len(te));k=21
  high=lambda u:set(np.argsort(-u,kind='stable')[:k])
  rows.append(dict(sd=sd,rep=i,flips=((w>=-3)!=b[te]).sum(),retained=len(high(w)&high(y[te])),hits=len(high(w)&high(p[te])),weak=len(high(-w)&high(-p[te])),correct=((w>=-3)==(q[te]>=.5)).sum()))
save('perturb',rows)
rows=[]
for f in X.columns:
 x=X[f].values;rows.append(dict(name=f,nonzero=np.count_nonzero(x),distinct=len(set(x)),minimum=x.min(),maximum=x.max(),rho=spearmanr(x,y).statistic,rtrain=spearmanr(x[tr],y[tr]).statistic if np.ptp(x[tr]) else np.nan))
save('variables',rows)
rows=[]
for name,j in [('train',tr),('test',te)]:
 for i in j:
  rows.append(dict(ref=d.CSD_refcode[i],split=name,group=g[i],metal=d.CMoNet_metal_types[i],net=d.CMoNet_topology_database[i],OMS=int(A[i,11]),actual=y[i],pred=p[i],prob=q[i],error=p[i]-y[i],positive=b[i],rankY=0,rankP=0))
h=pd.DataFrame(rows);h['rankY']=h.groupby('split').actual.rank(ascending=False,method='first').astype(int);h['rankP']=h.groupby('split').pred.rank(ascending=False,method='first').astype(int)
save('cases',h)
print('duplicates',X.duplicated().sum(),'mismatch metal',sum(d.CoRE2019_All_Metals!=d.CMoNet_metal_types),'nonagree',sum(d.CoRE2019_Has_OMS!=d.CMoNet_has_OMS))
print('identities',abs(A[:,3]*A[:,5]-A[:,4]).max(),abs(A[:,3]*A[:,9]-A[:,8]).max())
