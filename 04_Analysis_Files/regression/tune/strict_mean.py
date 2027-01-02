from base import *
import fit
from sklearn.metrics import r2_score
from concurrent.futures import ProcessPoolExecutor
d1=pd.read_csv('component_predictions.csv')
assert d1.CSD_refcode.equals(p.CSD_refcode) and d1.groupby('component').strict_fold.nunique().max()==1
def compute(i):
 tr=np.flatnonzero(d1.strict_fold!=i);va=np.flatnonzero(d1.strict_fold==i)
 store={}
 def save(name,a): store[name]=a[va]
 fit.save=save;fit.folds=[(tr,va)]
 fit.train(('ET_chem',0,.75,1,0,'chem'))
 fit.fit('chem');fit.fit('kernel')
 temp=pd.DataFrame({name:store[name] for name in ['ET_chem','MLP_chem','kernel_0.5_0.5_0.3']},index=va)
 temp['CB_chem7']=d1.CB_chem7.values[va]
 temp['Fixed_average']=temp.mean(axis=1)
 return temp
if __name__=='__main__':
 with ProcessPoolExecutor(2) as pool:r=pd.concat(pool.map(compute,range(1,6))).sort_index()
 r=pd.concat([d1.drop(columns=['CB_chem7']),r],axis=1)
 assert len(r)==1726 and r.index.equals(p.index)
 r.to_csv('strict_mean.csv',index=False)
 for name in ['Fixed_average','CB_chem7','Original_CatBoost']:
  z=r[name].to_numpy();print(name,r2_score(y,z),len(set(np.argsort(-y)[:87])&set(np.argsort(-z)[:87])))
