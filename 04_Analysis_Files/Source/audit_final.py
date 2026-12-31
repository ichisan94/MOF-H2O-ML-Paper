from run import *
from pathlib import Path
pred=pd.read_csv('predictions.csv')
exp=pd.read_csv('stats/experiments.csv')
assert len(exp)==109 and len(set(g))==1455 and len(X)==2142 and not X.duplicated().any()
assert all(set(a.split(','))==set(b.split(',')) for a,b in zip(d.CMoNet_metal_types,d.CoRE2019_All_Metals))
assert not set(g[tr])&set(g[te])
assert (d.CMoNet_in_withOMS_dataset==1).all()
for n,(i,j) in enumerate(cv+[(tr,te)]):
 assert not set(g[i])&set(g[j])
 m=models()['MLP'];m.set_params(mlpregressor__max_iter=2147483647);m.fit(A[i],y[i]);a=m.predict(A[j]);assert np.allclose(a,pred.MLP.values[j]);print('fold',n+1,'epochs',m[-1].n_iter_)
for file in Path('extra').glob('*.csv'):
 w=pd.read_csv(file);x=exp[exp.key==file.stem].iloc[0];t=y[w.row];z=b[w.row]
 assert len(w)==x.n and np.allclose([r2_score(t,w.p),root_mean_squared_error(t,w.p),roc_auc_score(z,w.q),matthews_corrcoef(z,w.q>=.5)],[x.R2,x.RMSE,x.AUC,x.MCC])
for nm in models():
 for split,j in [('OOF',tr),('test',te)]:
  met=pd.read_csv('benchmark.csv');v=met[(met.model==nm)&(met.split==split)&(met.part=='eval')].iloc[0]
  for k,x in scores(j,pred[nm].values[j],nm.startswith('C_')).items():assert np.allclose(v[k],x), (nm,k,v[k],x)
m=pd.read_csv('stats/matched.csv')
for row in m.itertuples():
 df=pd.read_csv('matched/'+str(row.seed)+'.csv')
 assert len(df)==row.n and (df.lan.sum()==row.nlan) and np.allclose(df.ref,y[df.row])
 for col in ['reg','ET','cat6','cat9','tail']:
  assert len(set(df.nlargest(row.k,'ref').index)&set(df.nlargest(row.k,col).index))==getattr(row,col)
print('Verified 29 pooled and test evaluations, 107 paired refits and 23 matched comparisons.')
