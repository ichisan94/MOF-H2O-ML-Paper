import os
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
import numpy as np,pandas as pd,re,warnings
from sklearn.model_selection import GroupShuffleSplit,GroupKFold,train_test_split,GridSearchCV,KFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline as pipe
from sklearn.linear_model import LinearRegression,Ridge,Lasso,ElasticNet,HuberRegressor,LogisticRegression
from sklearn.kernel_approximation import RBFSampler
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern
from sklearn.svm import SVR,SVC
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import ExtraTreesRegressor,ExtraTreesClassifier,GradientBoostingRegressor,HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from lightgbm import LGBMRegressor,LGBMClassifier
from catboost import CatBoostRegressor,CatBoostClassifier
from xgboost import XGBRegressor,XGBClassifier
from ngboost import NGBRegressor
from sklearn.metrics import *
from scipy.stats import spearmanr
from joblib import Parallel,delayed
from sklearn.exceptions import ConvergenceWarning
raw=pd.read_csv('data.csv')
d=raw.dropna(subset=['H2O_log10_KH']).reset_index(drop=True)
y=d.H2O_log10_KH.values;b=d.CMoNet_hydrophilic.values;g=d.CMoNet_group_id_withOMS.values
assert np.all((y>=-3)==b) and np.allclose(y,np.log10(d.H2O_KH_mmol_g_Pa))
X=d.iloc[:,8:19].copy()
X['OMS']=d.CMoNet_has_OMS.eq('Yes').astype(int)
X=X.join(d.CMoNet_metal_types.str.get_dummies(',').add_prefix('metal_'))
s=d['CMoNet_mofid-v1'].str.split().str[0]
tokens=s.map(lambda v:[a or b for a,b in re.findall(r'\[(\w[a-z]?)[^\]]*\]|(Cl|Br|[A-Zcnosp])',v) ] if v!='unknown' else [])
for a in ['C','N','O','S','P','F','Cl','Br','I']:
 X['fragment_'+a]=tokens.map(lambda z:sum(t.upper()==a.upper() for t in z)/max(1,len(z)))
X['fragment_missing']=s.eq('unknown').astype(int)
A=X.to_numpy(float)
tr,te=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=42).split(A,b,g))
cv=[(tr[i],tr[j]) for i,j in GroupKFold(5,shuffle=True,random_state=43).split(A[tr],b[tr],g[tr])]
assert not set(g[tr])&set(g[te])
def models():
 r=dict(random_state=42);l=dict(**r,n_jobs=1,verbosity=-1,n_estimators=120,num_leaves=63)
 x=dict(**r,n_jobs=1,n_estimators=100,tree_method='hist',max_bin=128,learning_rate=.1,colsample_bytree=.7)
 c=dict(random_seed=42,iterations=150,learning_rate=.1,verbose=False,thread_count=1,allow_writing_files=False)
 def z(m):return pipe(StandardScaler(),m)
 h=lambda k,depth=None:HistGradientBoostingRegressor(max_leaf_nodes=k,max_depth=depth,max_iter=100,**r)
 return dict(OLS=z(LinearRegression()),Ridge=z(Ridge()),Lasso=z(Lasso(.01)),ElasticNet=z(ElasticNet(.01)),Huber=z(HuberRegressor(max_iter=1500)),RFF=pipe(StandardScaler(),RBFSampler(gamma=1/A.shape[1],n_components=384,**r),Ridge()),GP=z(GaussianProcessRegressor(kernel=Matern(np.sqrt(A.shape[1]),nu=1.5),alpha=.001,optimizer=None,normalize_y=True)),SVR=z(SVR()),SVRsearch=GridSearchCV(z(SVR()),dict(svr__C=[1,10,100],svr__epsilon=[.05,.2],svr__gamma=['scale',.003]),cv=GroupKFold(3),scoring='neg_mean_squared_error'),MLP=z(MLPRegressor(hidden_layer_sizes=(64,32),early_stopping=True,max_iter=1000,**r)),Tree=DecisionTreeRegressor(max_features='sqrt',min_samples_leaf=.05,**r),ET=ExtraTreesRegressor(n_estimators=200,max_features='sqrt',min_samples_leaf=2,bootstrap=True,**r),ETsearch=GridSearchCV(ExtraTreesRegressor(n_estimators=45,**r),dict(max_features=[.4,1.],min_samples_leaf=[1,2,5]),cv=GroupKFold(3),scoring='neg_mean_squared_error'),SGB=GradientBoostingRegressor(subsample=.1,**r),XGB=XGBRegressor(max_depth=8,**x),DART=XGBRegressor(max_depth=7,booster='dart',rate_drop=.05,skip_drop=.9,**x),LGBM=LGBMRegressor(**l),GOSS=LGBMRegressor(data_sample_strategy='goss',**l),CatBoost=CatBoostRegressor(depth=9,**c),NGB=NGBRegressor(n_estimators=100,learning_rate=.05,verbose=False,**r),LSBoost=h(21),Boosted63=h(63),PairBoost=h(4,2),C_Logistic=z(LogisticRegression(max_iter=2000)),C_SVC=z(SVC(probability=True,**r)),C_ET=ExtraTreesClassifier(n_estimators=300,**r),C_XGB=XGBClassifier(max_depth=5,**x),C_LGBM=LGBMClassifier(**l),C_CatBoost=CatBoostClassifier(depth=6,**c))
def fit(name,i,j,a=A):
 m=models()[name];cl=name.startswith('C_')
 with warnings.catch_warnings(record=True) as w:
  warnings.simplefilter('ignore',UserWarning);warnings.simplefilter('always',ConvergenceWarning)
  m.fit(a[i],(b if cl else y)[i],**({'groups':g[i]} if name.endswith('search') else {}))
  pred=lambda v:m.predict_proba(v)[:,1] if cl else m.predict(v)
  p=pred(a[j]);q=pred(a[i])
  if w:print(name,str(w[0].message)[:100],flush=True)
 return p,q,str(getattr(m,'best_params_',''))
def scores(j,p,cl):
 t=b[j];u=p>=(.5 if cl else -3)
 v=dict(n=len(j),AUC=roc_auc_score(t,p),AP=average_precision_score(t,p),F1=f1_score(t,u),MCC=matthews_corrcoef(t,u),BA=balanced_accuracy_score(t,u),precision=precision_score(t,u,zero_division=0),recall=recall_score(t,u),accuracy=accuracy_score(t,u))
 if cl:v.update(Brier=brier_score_loss(t,p))
 else:
  v.update(R2=r2_score(y[j],p),RMSE=root_mean_squared_error(y[j],p),MAE=mean_absolute_error(y[j],p),rho=spearmanr(y[j],p).statistic)
  for k in [1,5,10]:
   n=int(np.ceil(len(j)*k/100));v['hits'+str(k)]=len(set(np.argsort(-p,kind='stable')[:n])&set(np.argsort(-y[j],kind='stable')[:n]))
 return v
def bench(name):
 rows=[];out=np.zeros(len(y));cl=name.startswith('C_')
 for f,(i,j) in enumerate(cv+[(tr,te)]):
  out[j],q,hp=fit(name,i,j)
  for part,k,p in [('fit',i,q),('eval',j,out[j])]:rows.append(dict(model=name,split='test' if f==5 else str(f+1),part=part,params=hp,**scores(k,p,cl)))
 rows.append(dict(model=name,split='OOF',part='eval',**scores(tr,out[tr],cl)))
 pd.DataFrame(rows).to_csv('tmp/'+name+'.csv',index=False);np.save('tmp/'+name,out);print(name,flush=True)
if __name__=='__main__':
 os.makedirs('tmp',exist_ok=True)
 print(len(tr),len(te),A.shape,flush=True)
 Parallel(n_jobs=4)(delayed(bench)(m) for m in ['ETsearch','CatBoost','NGB']+[m for m in models() if m not in ['ETsearch','CatBoost','NGB']])
