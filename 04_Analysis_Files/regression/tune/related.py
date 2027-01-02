from base import *
from sklearn.model_selection import GroupKFold
from catboost import CatBoostRegressor
from concurrent.futures import ProcessPoolExecutor
from sklearn.metrics import r2_score,mean_absolute_error
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
a=[];b=[]
for key in [p.group,strings.replace('',np.nan),p.CSD_refcode.str[:6],pd.util.hash_pandas_object(x,index=False)]:
 for ids in key.groupby(key).groups.values():
  a.extend([ids[0]]*len(ids));b.extend(ids)
cc=connected_components(coo_matrix((np.ones(len(a)),(a,b)),shape=(len(p),len(p))),directed=False)[1]
strata=pd.Series(cc)
cross=strata.map(p.groupby(strata).split.nunique())>1
sets=list(GroupKFold(5,shuffle=True,random_state=20270101).split(X,groups=cc))
def train(k):
 tr,va=sets[k]
 assert not set(cc[tr])&set(cc[va])
 c=np.load('chem.npy')
 df=p.iloc[va].copy();df['component']=cc[va];df['strict_fold']=k+1;df['crossed_source_folds']=cross.values[va]
 for model,z,params in [('Original_CatBoost',x.values,dict(depth=9,iterations=150,learning_rate=.1)),('CB_chem7',c,dict(depth=7,iterations=340,learning_rate=.07,l2_leaf_reg=2,border_count=64))]:
  df[model]=CatBoostRegressor(**params,random_seed=42,thread_count=1,verbose=False,allow_writing_files=False).fit(z[tr],y[tr]).predict(z[va])
 return df
if __name__=='__main__':
 with ProcessPoolExecutor(5) as pool:f=pd.concat(pool.map(train,range(5))).sort_index()
 assert f.index.equals(p.index)
 f.to_csv('component_predictions.csv',index=False)
 print(len(set(cc)),len(set(cc[cross])),cross.sum())
 for n in ['Original_CatBoost','CB_chem7']:print(n,r2_score(y,f[n]),mean_absolute_error(y,f[n]))
