from base import *
import warnings,json,time
from concurrent.futures import ProcessPoolExecutor,as_completed
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor,ExtraTreesRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics.pairwise import cosine_similarity,euclidean_distances
from sklearn.svm import SVR
from scipy.linalg import solve
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
import optuna
warnings.filterwarnings("ignore",category=ConvergenceWarning)
warnings.filterwarnings('ignore',message='X does not have valid feature names.*')
optuna.logging.set_verbosity(optuna.logging.ERROR)
C=np.load('chem.npy');F=p.split.str[-1].astype(int).values
assert not test.any() and len(y)==1726
budget=dict(CatBoost=40,RF=30,DNN=40,ET=30,XGB=40,LGBM=40,SVR=30,KRR=30)
Path('results').mkdir(exist_ok=True)
def parts(i):
 a=np.flatnonzero(F!=i);b=np.flatnonzero(F==i)
 inner=[(a[F[a]!=j],a[F[a]==j]) for j in range(1,6) if j!=i]
 for t,v in inner:
  assert not set(p.group[t])&set(p.group[v]) and not set(p.group[a])&set(p.group[b])
 return a,b,inner
def run(job):
 name,i=job
 path=Path('results')/f'{name}_{i}'
 if path.with_suffix('.npz').exists():return
 start=time.time()
 a,b,inner=parts(i);cache={};isK=name in ['SVR','KRR']
 if isK:bits=np.load('bits.npy')
 def pred(par,t,v,h):
  target=y[t]
  if isK:
   if h not in cache:
    ids=np.r_[t,v]
    def dist(X):
     z=StandardScaler().fit(X[t]).transform(X[ids]).clip(-3,3)
     return euclidean_distances(z,z,squared=True)[:len(t)]/X.shape[1]
    cache[h]=dist(C),dist(C[:,:12]),dist(C[:,[11,64,65]]),cosine_similarity(bits[t],bits[ids])
   dc,dg,ds,sim=cache[h]
   K=np.exp(-par['chem']*dc-par['geom']*dg-par['site']*ds)*(1+par['fp']*sim)
   n=len(t);m=target.mean()
   if name=='KRR':return m+K[:,n:].T@solve(K[:,:n]+par['alpha']*np.eye(n),target-m,assume_a='pos')
   return SVR(kernel='precomputed',C=par['cost'],epsilon=par['epsilon']).fit(K[:,:n],target).predict(K[:,n:].T)
  if name=='DNN':
   if h not in cache:cache[h]=StandardScaler().fit(C[t]).transform(C).clip(-3,3)
   z=cache[h];w=par['width'];layers=tuple(max(12,w//(2**j)) for j in range(par['depth']))
   m=MLPRegressor(hidden_layer_sizes=layers,activation=par['activation'],learning_rate_init=par['lr'],alpha=par['l2'],max_iter=par['epochs'],batch_size=64,random_state=42)
   return m.fit(z[t],target-target.mean()).predict(z[v])+target.mean()
  if name=='CatBoost':m=CatBoostRegressor(**par,thread_count=1,random_seed=42,allow_writing_files=False,verbose=False,border_count=48)
  if name in ['RF','ET']:m=(RandomForestRegressor if name=='RF' else ExtraTreesRegressor)(**par,random_state=42,n_jobs=1)
  if name=='LGBM':m=LGBMRegressor(**par,max_bin=63,n_jobs=1,random_state=42,verbosity=-1,force_col_wise=True)
  if name=='XGB':m=XGBRegressor(**par,max_bin=64,n_jobs=1,random_state=42,tree_method='hist')
  return m.fit(C[t],target).predict(C[v])
 def objective(r):
  f=r.suggest_float;j=r.suggest_int;cat=r.suggest_categorical
  def log(k,l,h):return f(k,l,h,log=True)
  if name=='CatBoost':
   j('depth',4,8);j('iterations',100,300,step=25);log('learning_rate',.035,.17);log('l2_leaf_reg',.4,15);f('random_strength',0,2);f('rsm',.35,1)
  if name in ('ET','RF'):
   j('n_estimators',40,100,step=10);f('max_features',.18,.95);j('min_samples_leaf',1,5);j('max_depth',8,30);cat('bootstrap',[True,False])
  if name in ('XGB','LGBM'):
   j('n_estimators',80,250,step=10);log('learning_rate',.025,.18);f('colsample_bytree',.35,1);log('reg_lambda',.2,20);log('reg_alpha',.001,2)
   if name=='XGB':j('max_depth',3,8);f('subsample',.6,1);log('min_child_weight',1,18)
   else:j('num_leaves',8,42);j('min_child_samples',4,40)
  if name=='DNN':
   cat('width',[48,80,112]);j('depth',2,4);cat('activation',['relu','tanh']);log('lr',.0004,.008);log('l2',.03,4);j('epochs',25,85,step=10)
  if isK:
   log('chem',.005,1);log('geom',.01,1);log('site',.02,3);log('fp',.02,3)
   if name=='KRR':log('alpha',.01,2)
   else:log('cost',.3,30);log('epsilon',.02,.6)
  arr=np.zeros(len(y));ids=[]
  for h,(t,v) in enumerate(inner):
   arr[v]=pred(r.params,t,v,h);ids.extend(v)
   loss=np.mean((y[ids]-arr[ids])**2)**.5
   r.report(loss,h)
   if h<3 and r.should_prune():raise optuna.TrialPruned()
  cache[('oof',r.number)]=arr[a]
  return loss
 st=optuna.create_study(sampler=optuna.samplers.TPESampler(seed=2027+100*i+list(budget).index(name),n_startup_trials=7),pruner=optuna.pruners.MedianPruner(n_startup_trials=6))
 st.optimize(objective,n_trials=budget[name])
 st.trials_dataframe().to_csv(str(path)+'.csv',index=False)
 r=st.best_trial
 z=pred(r.params,a,b,4)
 np.savez(str(path)+'.npz',oof=cache['oof',r.number],outer=z,rmse=r.value)
 print(name,i,len(cache)-sum(isinstance(k,int) for k in cache),round(r.value,4),round(time.time()-start,1),flush=True)
if __name__=='__main__':
 with ProcessPoolExecutor(8) as pool:
  tasks=[pool.submit(run,(name,i)) for name in budget for i in range(1,6)]
  for t in as_completed(tasks):t.result()
