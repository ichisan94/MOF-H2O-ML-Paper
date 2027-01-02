from search import *
from catboost import CatBoostClassifier
from sklearn.linear_model import Ridge
from scipy.special import expit
from itertools import combinations
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.feature_extraction.text import HashingVectorizer
from scipy.special import ndtr
from scipy.optimize import minimize
old=pd.read_csv('outer_predictions.csv')
inn=pd.read_csv('inner_predictions.csv.gz')
assert old.CSD_refcode.equals(p.CSD_refcode)
def cb(**args):
 return CatBoostRegressor(random_seed=42,thread_count=1,allow_writing_files=False,verbose=False,border_count=64,**args)
def fit_special(exc):
 key=''.join(map(str,exc))
 path='results/spec_'+key+'.npz'
 if Path(path).exists():return
 t=np.where(~np.isin(F,exc))[0];v=np.where(np.isin(F,exc))[0]
 assert not (set(p.group[t])&set(p.group[v]))
 out={}
 train=C[t];val=C[v];yt=y[t]
 tail=np.select([yt< -5,yt>=0],[1.8,2.2],default=1.)
 out['Tail_weighted']=cb(depth=6,iterations=240,learning_rate=.075,l2_leaf_reg=3).fit(train,yt,sample_weight=tail).predict(val)
 cuts=[-5,-3,0]
 label=np.digitize(yt,cuts)
 gate=CatBoostClassifier(depth=5,iterations=170,learning_rate=.08,thread_count=1,allow_writing_files=False,random_seed=42,verbose=False,border_count=48).fit(train,label)
 prob=gate.predict_proba(val)
 assert list(gate.classes_)==[0,1,2,3]
 ex=[]
 for j in range(4):
  r=label==j
  ex.append(ExtraTreesRegressor(n_estimators=85,min_samples_leaf=2,max_features=.6,random_state=42,n_jobs=1).fit(train[r],yt[r]).predict(val))
 out['Soft_experts']=(prob*np.array(ex).T).sum(1)
 out['Ordinal_mean']=prob@np.array([yt[label==j].mean() for j in range(4)])
 q=cb(depth=5,iterations=200,learning_rate=.09,loss_function='MultiQuantile:alpha=0.05,0.2,0.5,0.8,0.95').fit(train,yt).predict(val)
 out['Quantile_mean']=np.sort(q,axis=1)@np.array([.125,.225,.30,.225,.125])
 z=StandardScaler().fit(train).transform(C).clip(-3,3)
 target=np.c_[(yt-yt.mean())/yt.std(),(yt[:,None]>=cuts)*.7]
 joint=[]
 for seed in (26,72,141):
  net=MLPRegressor(hidden_layer_sizes=(96,48,24),alpha=.5,learning_rate_init=.002,max_iter=50,batch_size=64,random_state=seed)
  joint.append(net.fit(z[t],target).predict(z[v])[:,0]*yt.std()+yt.mean())
 out['Multitask_MLP']=np.mean(joint,axis=0)
 # An additive GP-style kernel with separate site, geometry and chemical terms.
 ids=np.r_[t,v];n=len(t)
 def ker(a,s):return rbf_kernel(StandardScaler().fit(a[t]).transform(a[ids]).clip(-3,3),gamma=s/a.shape[1])[:n]
 g=ker(C[:,:11],.36);m=ker(C[:,[11,64,65]],.65);chem=ker(C[:,68:],.15)
 sim=cosine_similarity(np.load('bits.npy')[t],np.load('bits.npy')[ids])
 met=cosine_similarity(C[t,12:54],C[ids,12:54])
 K=(1+m)*(.3+g)*(.5+met+.5*chem+.45*sim)
 def kr(target,l):return K[:,n:].T@solve(K[:,:n]+np.eye(n)*l,target,assume_a='pos')
 out['Additive_kernel']=kr(yt-yt.mean(),.9)+yt.mean()
 assert all(np.isfinite(a).all() for a in out.values())
 np.savez(path,**out)
 print('done',key,flush=True)
def correct(i):
 a,b,_=parts(i)
 ins=inn[inn.outer==i].set_index('refcode').loc[p.CSD_refcode[a]]
 cols=['CB_chem7','ET_chem','MLP_chem','kernel_0.5_0.5_0.3']
 M=ins[cols].to_numpy();N=old.loc[b,cols].to_numpy()
 mu=M.mean(1);nu=N.mean(1)
 err=y[a]-mu
 X1=np.c_[M,mu,M.std(1),C[a]];X2=np.c_[N,nu,N.std(1),C[b]]
 residual=cb(depth=4,iterations=110,learning_rate=.045,l2_leaf_reg=6).fit(X1,err).predict(X2)
 scale=StandardScaler().fit(X1)
 lin=Ridge(alpha=500).fit(scale.transform(X1),err).predict(scale.transform(X2))
 return dict(Fixed_average=nu,Residual_CB=nu+residual,Residual_ridge=nu+lin)
if __name__=='__main__':
 with ProcessPoolExecutor(3) as pool:
  tasks=[pool.submit(fit_special,exc) for n in [1,2] for exc in combinations(range(1,6),n)]
  for task in as_completed(tasks):task.result()
 for i in range(1,6):np.savez('results/corr%d.npz'%i,**correct(i))
