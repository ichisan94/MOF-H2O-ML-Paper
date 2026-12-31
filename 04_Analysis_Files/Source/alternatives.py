from run import *
from scipy.special import expit
from scipy.stats import rankdata
def trial(f,i,j):
 result=pd.DataFrame(dict(row=j,fold=f,actual=y[j]))
 for key in ['MAE','Huber:delta=1','Quantile:alpha=0.9','Quantile:alpha=0.1','rank','weighted','balanced','trim','tailhigh','taillow','hydro','compact','nonredundant']:
  target=y[i].copy();weight=None;opts=dict(depth=9,iterations=150,learning_rate=.1,verbose=False,random_seed=42,thread_count=1,allow_writing_files=False)
  loss='RMSE';a=A
  if key=='rank':target=rankdata(target)/(len(target)+1)
  elif key=='weighted':weight=np.where((target>=0)|(target< -5),4.,1.)
  elif key=='balanced':weight=1/pd.Series(g[i]).map(pd.Series(g[i]).value_counts()).values;weight/=weight.mean()
  elif key=='trim':target=np.clip(target,-6,0)
  elif key in ['tailhigh','taillow','hydro']:
   target=(target>=np.quantile(target,.95)) if key=='tailhigh' else ((target<=np.quantile(target,.05)) if key=='taillow' else target>=-3)
   m=CatBoostClassifier(**opts);m.fit(a[i],target.astype(int));result[key]=m.predict_proba(a[j])[:,1];continue
  elif key=='compact':
   cols=np.argsort(-np.nan_to_num(abs(pd.DataFrame(A[i]).corrwith(pd.Series(y[i]),method="spearman").values)))[:5];a=A[:,cols];print(f,X.columns[cols].tolist(),flush=True)
  elif key=='nonredundant':a=np.delete(A,[4,6,9],axis=1)
  else:loss=key
  m=CatBoostRegressor(loss_function=loss,**opts);m.fit(a[i],target,sample_weight=weight);pred=m.predict(a[j])
  if key=='rank':pred=np.quantile(y[i],np.clip(pred,0,1))
  result[key]=pred
 result.to_csv('stats/alt'+str(f)+'.csv',index=False)
if __name__=='__main__':
 Parallel(n_jobs=3)(delayed(trial)(f,i,j) for f,(i,j) in enumerate(cv+[(tr,te)]))
