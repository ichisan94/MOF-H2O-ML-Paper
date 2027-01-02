import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import pandas as pd,numpy as np,warnings,time
from scipy.linalg import solve
from sklearn.metrics.pairwise import cosine_similarity,rbf_kernel
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.exceptions import ConvergenceWarning
from catboost import CatBoostRegressor
warnings.filterwarnings('ignore',category=ConvergenceWarning)
C=np.load('tune/chem.npy');P=np.load('tune/bits.npy');d=pd.read_csv('tune/splits.csv');y=d.H2O_log10_KH.values
ref=pd.read_csv('tune/outer_predictions.csv')
assert d.CSD_refcode.equals(ref.CSD_refcode)
out=d.copy()
for name in ['64','109','133','133+FP','133+FP+flag']:
 X=C[:,:int(name.split('+')[0])]
 if 'flag' in name:X=np.c_[X,C[:,109]>0]
 for i in range(1,6):
  t=np.flatnonzero(d.split!='fold'+str(i));v=np.flatnonzero(d.split=='fold'+str(i));mu=y[t].mean()
  z=StandardScaler().fit(X[t]).transform(X).clip(-3,3)
  K=rbf_kernel(z[t],z,gamma=.2/z.shape[1])
  if 'FP' in name:K*=1+.5*cosine_similarity(P[t],P)
  a=mu+K[:,v].T@solve(K[:,t]+.2*np.eye(len(t)),y[t]-mu,assume_a='pos')
  out.loc[v,name+' KRR']=a
  key={'64':'raw','109':'eng','133':'chem','133+FP':'chem'}.get(name)
  if key:
   cb=ref['CB_'+key+'7'].values[v];et=ref['ET_'+key].values[v]
  else:
   cb=CatBoostRegressor(depth=7,learning_rate=.07,iterations=340,l2_leaf_reg=2,random_seed=42,thread_count=1,verbose=False,allow_writing_files=False,border_count=64).fit(X[t],y[t],sample_weight=np.ones(len(t))).predict(X[v])
   et=ExtraTreesRegressor(n_estimators=260,max_features=.75,random_state=123,n_jobs=1).fit(X[t],y[t]).predict(X[v])
  if key=='chem':mlp=ref.MLP_chem.values[v]
  else:mlp=mu+np.mean([MLPRegressor(hidden_layer_sizes=(96,48,24),early_stopping=False,random_state=s,alpha=.5,max_iter=65,batch_size=64).fit(z[t],y[t]-mu).predict(z[v]) for s in range(4)],axis=0)
  out.loc[v,name+' CB']=cb;out.loc[v,name+' Mean']=(cb+et+mlp+a)/4
 print(name,flush=True)
out.to_csv('ablation.csv',index=False)
