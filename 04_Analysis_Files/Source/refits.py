import pandas as pd,numpy as np
from catboost import CatBoostRegressor,CatBoostClassifier
from joblib import Parallel, delayed
D=pd.read_csv('predictions.csv');X=pd.read_csv('features.csv');y=D.H2O_log10_KH.values;g=D.group.values
M=X.filter(regex='^metal_');L=M.filter(regex='_(La|Ce|Pr|Nd|Sm|Eu|Gd|Tb|Dy|Ho|Er|Tm|Yb|Lu)$').sum(axis=1).values>0
H=D.KH_Classes.str.contains('high_loading').values
opts=dict(depth=9,iterations=150,random_seed=42,learning_rate=.1,verbose=False,thread_count=1,allow_writing_files=False)
def fit(i,j,x,mode):
 if mode=='reg':return CatBoostRegressor(**opts).fit(x[i],y[i]).predict(x[j])
 z=y[i];b={'hyd':z>=-3,'upper':z>=np.quantile(z,.95),'lower':z<=np.quantile(z,.05)}[mode]
 return CatBoostClassifier(**opts).fit(x[i],b).predict_proba(x[j])[:,1]
def run(seed):
 j=pd.read_csv(f'matched/{seed}.csv').row.values
 i=np.setdiff1d(np.arange(len(y)),j)
 a=pd.DataFrame(dict(row=j,OM=fit(i,j,X[['OMS',*M]].values,'reg'),lower=fit(i,j,X.values,'lower')))
 a.to_csv(f'new/full{seed}.csv',index=False)
 for name,mask in [('other',~L),('clean',~H)]:
  if name=='clean' and seed!=20:continue
  u,v=i[mask[i]],j[mask[j]]
  pd.DataFrame(dict(row=v,**{k:fit(u,v,X.values,k) for k in ['reg','hyd','upper']})).to_csv(f'new/{name}{seed}.csv',index=False)
if __name__=='__main__':
 import os
 os.makedirs('new',exist_ok=True)
 Parallel(n_jobs=4)(delayed(run)(s) for s in [20,*range(20)])
