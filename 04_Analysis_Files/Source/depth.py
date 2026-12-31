from run import *
from itertools import combinations
from pathlib import Path
from scipy.sparse.csgraph import connected_components
from scipy.sparse import coo_matrix
Path('extra').mkdir(exist_ok=True)
blocks={'G':list(range(11)),'O':[11],'M':list(range(12,54)),'F':list(range(54,64))}
jobs=[]
def add(k,i,j,a=A):
 i=np.asarray(i);j=np.asarray(j)
 assert not set(i)&set(j)
 jobs.append((k,i,j,a))
def hold(k,mask,allowed=None):
 i=~np.isin(g,g[mask])
 if allowed is not None:i&=allowed
 add(k,np.where(i)[0],np.where(mask)[0])
for seed in range(20):
 i,j=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=100+seed).split(A,b,g));add('repeat'+str(seed),i,j)
for k in range(1,5):
 for sub in combinations(blocks,k):
  add('block'+''.join(sub),tr,te,A[:,sum([blocks[u] for u in sub],[])])
for seed in range(5):
 order=np.random.default_rng(seed).permutation(np.unique(g[tr]))
 for f in [10,25,50,75]:
  add(f'learn{f}_{seed}',tr[np.isin(g[tr],order[:round(f*len(order)/100)])],te)
for z in ['Zn','Cu','Co','Cd','Mn','Ni','Fe','Mg']:hold('metal'+z,X['metal_'+z].eq(1).values)
for z in d.CMoNet_topology_database.value_counts().drop('unnamed').head(12).index:hold('top'+z,(d.CMoNet_topology_database==z).values)
yr=pd.to_numeric(d.CMoNet_year,errors='coerce').values
for z in [2014,2015,2016]:hold('year'+str(z),yr>=z,yr<z)
for z in ['Yes','No']:hold('oms'+z,(d.CMoNet_has_OMS==z).values)
for z in range(5):add('cross'+str(z),*list(GroupKFold(5,shuffle=True,random_state=2027).split(A,b,g))[z])
agree=(d.CMoNet_has_OMS==d.CoRE2019_Has_OMS).values
known=(s!='unknown').values
for label,mask in [('agree',agree),('known',known),('low',y<0),('nohigh',~d.KH_Classes.str.contains('high_loading').values)]:
 add(label,tr[mask[tr]],te[mask[te]])
B=A.copy();B[:,11]=d.CoRE2019_Has_OMS.eq('Yes');add('oldOMS',tr,te,B)
add('uniform',tr,te,A[:,:54])
links=[]
for key in [pd.Series(g),s.where(known),d.CSD_refcode.str[:6],pd.util.hash_pandas_object(X,index=False)]:
 for ids in key.groupby(key).groups.values():
  links.extend([(ids[0],v) for v in ids])
u,v=zip(*links);gg=connected_components(coo_matrix((np.ones(len(u)),(u,v)),shape=(len(g),len(g))),directed=False)[1]
np.savetxt('extra/unions.txt',gg,fmt='%d')
add('purge',tr[~np.isin(gg[tr],gg[te])],te)
for z,(i,j) in enumerate(GroupKFold(5,shuffle=True,random_state=2027).split(A,b,gg)):add('union'+str(z),i,j)
for z in range(10):
 add('null'+str(z),tr,te)
def calc(k,i,j,a):
 path='extra/'+k+'.csv'
 if os.path.exists(path):return
 yy=y.copy()
 if k.startswith('null'):yy[i]=np.random.default_rng(int(k[4:])).permutation(y[i])
 m=models()['CatBoost'];m.fit(a[i],yy[i]);p=m.predict(a[j]);m=models()['C_ET'];m.fit(a[i],yy[i]>=-3);q=m.predict_proba(a[j])[:,1]
 pd.DataFrame(dict(row=j,ntrain=len(i),p=p,q=q)).to_csv(path,index=False)
 print(k,flush=True)
if __name__=='__main__':Parallel(n_jobs=4)(delayed(calc)(*v) for v in jobs)
