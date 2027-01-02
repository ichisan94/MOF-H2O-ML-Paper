from base import *
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from catboost import CatBoostRegressor
import warnings
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings('ignore',category=ConvergenceWarning)
Path('fits').mkdir(exist_ok=True)
labels=p.split.to_numpy()
parts=list(combinations(range(1,6),2))+[(i,) for i in range(1,6)]
splits=[]
for excluded in parts:
 mask=np.isin(labels,['fold%d'%k for k in excluded])
 tr=np.flatnonzero(dev&~mask);va=np.flatnonzero(mask)
 assert not set(p.group[tr])&set(p.group[va]) and not test[tr].any() and not test[va].any()
 splits.append((tr,va))
def save(name,a):
 assert np.isfinite(a).all()
 np.save('fits/'+name+'_'+tag,a[va])
from catboost import CatBoostRegressor
from sklearn.ensemble import ExtraTreesRegressor
from concurrent.futures import ProcessPoolExecutor
def train(config):
 name,depth,eta,it,l2,kind=config
 features={'raw':x.values,'eng':X,'short':X[:,:68]}.get(kind)
 if features is None:features=np.load('chem.npy')
 pred=np.zeros(len(y))
 for tr,va in folds:
  weights=np.ones(len(tr))
  if 'tail' in name:weights+=.5*((y[tr]>=0)|(y[tr]<-5))
  if depth==0:model=ExtraTreesRegressor(n_estimators=260,min_samples_leaf=it,max_features=eta,random_state=123,n_jobs=1)
  else:model=CatBoostRegressor(depth=depth,learning_rate=eta,iterations=it,l2_leaf_reg=l2,random_seed=42,thread_count=1,verbose=False,allow_writing_files=False,border_count=64)
  model.fit(features[tr],y[tr],sample_weight=weights)
  pred[va]=model.predict(features[va])
 save(name,pred)
from sklearn.metrics.pairwise import rbf_kernel,cosine_similarity
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from scipy.linalg import solve
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.ensemble import ExtraTreesClassifier,ExtraTreesRegressor
from concurrent.futures import ProcessPoolExecutor
def fit(mode):
 c=np.load('chem.npy')
 if mode=='mixture':
  pred=y*0
  for tr,va in folds:
   label=np.digitize(y[tr],[-5,-3,0])
   clf=ExtraTreesClassifier(n_estimators=200,random_state=52,max_features=.65).fit(X[tr],label)
   for j,prob in enumerate(clf.predict_proba(X[va]).T):
    ids=tr[label==j]
    pred[va]+=prob*ExtraTreesRegressor(n_estimators=100,random_state=52,max_features=.7).fit(X[ids],y[ids]).predict(X[va])
  save(mode,pred);return
 if mode=='kernel':
  from sklearn.metrics.pairwise import linear_kernel
  tok=HashingVectorizer(analyzer='char',ngram_range=(2,5),lowercase=False,n_features=65536).transform(strings.replace('','missing'))
  sim=linear_kernel(tok)+cosine_similarity(np.load('bits.npy'))
  top=d.CMoNet_topology_database.fillna('unknown').values
  mat=cosine_similarity(X[:,12:54])+np.equal.outer(top,top)*.25
  grid={(l,w,h):y*0 for l in [.05,.2,.5] for w in [0,.5,1] for h in [.3,1]}
  for tr,va in folds:
   ids=np.r_[tr,va];z=StandardScaler().fit(X[tr,:12]).transform(X[ids,:12]).clip(-4,4)
   o=X[ids][:,[11,64,65]]
   k=rbf_kernel(o,gamma=1)
   g=rbf_kernel(z,gamma=.05)
   a=mat[np.ix_(ids,ids)];b=sim[np.ix_(ids,ids)]
   for (l,w,h),pred in grid.items():
    K=(.5+k)*(.5+g)*(.3+a+w*b+h*k)
    n=len(tr);mu=y[tr].mean()
    pred[va]=mu+K[n:,:n]@solve(K[:n,:n]+l*np.eye(n),y[tr]-mu,assume_a='pos')
  for key,pred in grid.items():save('kernel_'+'_'.join(map(str,key)),pred)
  return
 v=X[:,:68] if mode=='compact' else c
 pred=y*0
 for tr,va in folds:
  z=StandardScaler().fit(v[tr]).transform(v).clip(-3,3)
  for seed in range(4):
   model=MLPRegressor(hidden_layer_sizes=(96,48,24),early_stopping=False,random_state=seed,alpha=.5,max_iter=65,batch_size=64)
   model.fit(z[tr],y[tr]-y[tr].mean())
   pred[va]+=(model.predict(z[va])+y[tr].mean())/4
 save('MLP_'+mode,pred)
def ablate():
 for name,cols in [('Ln',[64]),('OMS',[65]),('LnOMS',[64,67]),('omitLn',[i for i in range(64,109) if i not in (64,67)]),('omitOMS',[i for i in range(64,109) if i not in (65,66,67)])]:
  z=X[:,list(range(64))+cols]
  pred=y*0
  for tr,va in folds:
   model=CatBoostRegressor(depth=5,learning_rate=.06,iterations=370,l2_leaf_reg=2,random_seed=42,thread_count=1,verbose=False,allow_writing_files=False,border_count=64)
   pred[va]=model.fit(z[tr],y[tr]).predict(z[va])
  save('ablate_'+name,pred)
def run(i):
 global tag,folds,va
 tag=''.join(map(str,parts[i]))
 tr,va=splits[i];folds=[(tr,va)]
 if len(list(Path('fits').glob('*_'+tag+'.npy')))==44:return
 baseline=CatBoostRegressor(depth=9,iterations=150,learning_rate=.1,random_seed=42,thread_count=1,verbose=False,allow_writing_files=False)
 baseline.fit(x.values[tr],y[tr])
 v=np.zeros(len(y));v[va]=baseline.predict(x.values[va]);save('Original_CatBoost',v)
 jobs=[('CB_'+kind+str(dep),dep,lr,n,l,kind) for kind in ['raw','eng','short','chem'] for dep,lr,n,l in [(5,.06,370,2),(7,.07,340,2),(9,.08,310,3)]]
 jobs+=[('ET_'+k,0,.75,1,0,k) for k in ['raw','eng','short','chem']]
 jobs+=[('CB_tail',6,.07,350,2,'eng')]
 for job in jobs:train(job)
 ablate()
 for mode in ['compact','chem','kernel','mixture']:fit(mode)
 assert len(list(Path('fits').glob('*_'+tag+'.npy')))==44
 print(tag,len(tr),len(va),flush=True)
if __name__=='__main__':
 with ProcessPoolExecutor(8) as ex:list(ex.map(run,range(15)))
