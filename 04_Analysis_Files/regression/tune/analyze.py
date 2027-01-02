from fit import parts,splits
from base import *
from scipy.optimize import minimize
from scipy.stats import spearmanr
from sklearn.metrics import r2_score
import json
assert dev.sum()==1726 and p.group[dev].nunique()==1164
files=Path('fits')
names=sorted(f.name[:-6] for f in files.glob('*_1.npy'))
assert len(names)==44
def load(key):
 key=tuple(sorted(key));tr,va=splits[parts.index(key)]
 tag=''.join(map(str,key))
 arr=np.column_stack([np.load(files/(name+'_'+tag+'.npy')) for name in names])
 assert len(arr)==len(va) and np.isfinite(arr).all()
 return tr,va,arr
def estimate(a,t):
 err=a-t[:,None]
 mat=err.T@err/len(t)+.08*np.eye(a.shape[1])
 w=minimize(lambda w:w@mat@w,np.ones(len(names))/len(names),jac=lambda w:2*mat@w,bounds=[(0,1)]*len(names),constraints={'type':'eq','fun':lambda w:w.sum()-1},method='SLSQP',options={'ftol':1e-10})
 assert w.success and abs(w.x.sum()-1)<1e-8 and w.x.min()>-1e-8
 return w.x
def metrics(t,v):
 n=int(np.ceil(.05*len(t)))
 hits=len(set(np.argsort(-t,kind='stable')[:n])&set(np.argsort(-v,kind='stable')[:n]))
 return [len(t),r2_score(t,v),np.mean((t-v)**2)**.5,np.abs(t-v).mean(),spearmanr(t,v).statistic,hits,n,hits/n]
folds_out=[];weights=[];audit=[];predictions=[];inner=[];selections=[]
for i in range(1,6):
 tr,va,out=load((i,))
 A=np.full((len(y),len(names)),np.nan)
 outer_groups=set(p.group[va])
 assert not outer_groups&set(p.group[tr])
 for j in range(1,6):
  if i==j:continue
  ti,both,mat=load((i,j))
  index=p.split.values[both]=='fold'+str(j)
  vi=both[index]
  assert not np.isfinite(A[vi]).any()
  assert set(ti)|set(vi)==set(tr)
  assert not (outer_groups&set(p.group[ti]) or outer_groups&set(p.group[vi]) or set(p.group[ti])&set(p.group[vi]))
  assert not test[np.r_[ti,vi,va]].any()
  A[vi]=mat[index]
  audit.append((i,j,len(ti),len(vi),len(va),p.group[ti].nunique(),p.group[vi].nunique(),len(outer_groups),0,0))
 assert np.isfinite(A[tr]).all() and np.isnan(A[va]).all()
 w=estimate(A[tr],y[tr])
 losses=((A[tr]-y[tr,None])**2).mean(axis=0)
 win=np.argmin(losses)
 selections.append((i,names[win],np.sqrt(losses[win])))
 weights.extend(zip([i]*len(w),names,w,np.sqrt(losses)))
 inner.append(pd.DataFrame(A[tr],columns=names).assign(outer=i,refcode=p.CSD_refcode.values[tr]))
 pred=pd.DataFrame(out,columns=names,index=va)
 pred['Inner_winner']=out[:,win]
 pred['Nested_stack']=out@w
 pred['outer_fold']=i
 predictions.append(pred)
pred=pd.concat(predictions).sort_index()
assert np.array_equal(pred.index,np.flatnonzero(dev))
df=pd.concat([p.loc[dev,['CSD_refcode','group','H2O_log10_KH']],pred],axis=1)
df.to_csv('outer_predictions.csv',index=False)
pd.concat(inner).to_csv('inner_predictions.csv.gz',index=False)
pd.DataFrame(weights,columns=['outer','model','weight','inner_RMSE']).to_csv('weights.csv',index=False)
pd.DataFrame(selections,columns=['outer','chosen','inner_RMSE']).to_csv('choices.csv',index=False)
pd.DataFrame(audit,columns=['outer','inner','fit_rows','inner_rows','outer_rows','fit_groups','inner_groups','outer_groups','shared_groups','original_test_rows']).to_csv('audit.csv',index=False)
for fold in range(6):
 d1=df if fold==0 else df[df.outer_fold==fold]
 for name in names+['Inner_winner','Nested_stack']:
  folds_out.append(['pooled' if not fold else str(fold),name,*metrics(d1.H2O_log10_KH.values,d1[name].values)])
res=pd.DataFrame(folds_out,columns=['fold','model','N','R2','RMSE','MAE','Spearman','hits','budget','recall'])
res.to_csv('metrics.csv',index=False)
show=['Original_CatBoost','Nested_stack','CB_chem7','Inner_winner']
print(res[res.model.isin(show)].round(4).to_string(index=False))
print(selections)
g=pd.factorize(df.group)[0]
t=df.H2O_log10_KH.values
b=df.Original_CatBoost.values
rng=np.random.default_rng(20270101)
delta=[]
for _ in range(5000):
 freq=np.bincount(rng.integers(g.max()+1,size=g.max()+1),minlength=g.max()+1)[g]
 denom=freq@((t-np.average(t,weights=freq))**2)
 delta.append([freq@((t-b)**2-(t-df[n].values)**2)/denom for n in show[1:]])
ci=pd.DataFrame(np.percentile(delta,[2.5,97.5],axis=0).T,columns=['lower','upper'],index=show[1:])
ci.to_csv('paired_delta_R2.csv')
print(ci)
