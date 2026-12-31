from run import *
from sklearn.inspection import permutation_importance
out=pd.read_csv('benchmark.csv')
o=out[out.split=='OOF'].set_index('model')
r=o.RMSE.idxmin();c=o.loc[o.RMSE.isna(),'MCC'].idxmax()
def importance(name):
 m=models()[name]
 m.fit(A[tr],(y if name==r else b)[tr],**({'groups':g[tr]} if name.endswith('search') else {}))
 blocks={key:[i] for i,key in enumerate(X)}
 blocks.update({'ALL_geometry':list(range(11)),'ALL_metals':list(range(12,A.shape[1]-10)),'ALL_fragments':list(range(A.shape[1]-10,A.shape[1]))})
 def loss(a):
  if name==r:return root_mean_squared_error(y[te],m.predict(a))
  return 1-roc_auc_score(b[te],m.predict_proba(a)[:,1])
 base=loss(A[te]);rng=np.random.default_rng(42);rows=[]
 for k,cols in blocks.items():
  vals=[]
  for _ in range(15):
   a=A[te].copy();a[:,cols]=a[rng.permutation(len(a))][:,cols];vals.append(loss(a)-base)
  rows.append(dict(feature=k,mean=np.mean(vals),sd=np.std(vals,ddof=1)))
 tab=pd.DataFrame(rows).sort_values('mean',ascending=False)
 tab.to_csv(name+'_importance.csv',index=False)
 print(name,tab.head(9))
with warnings.catch_warnings():
 warnings.simplefilter('ignore',UserWarning)
 for key in [r,c]:importance(key)
