from refits import *
from ase.data import atomic_numbers,atomic_masses,covalent_radii
from sklearn.metrics import r2_score
z=np.array([atomic_numbers[c[6:]] for c in M])
a=np.c_[z,atomic_masses[z],covalent_radii[z]]
pd.DataFrame(a,index=M.columns,columns=['Z','mass','radius']).to_csv('new/properties.csv')
B=np.c_[X.drop(columns=M.columns),M.values@a/M.sum(axis=1).values[:,None]]
def one(c,h):
 j=np.where(h)[0];i=np.where(~np.isin(g,g[j]))[0];r=[c,len(j),len(i)]
 for x in [X.values,B]:
  v=fit(i,j,x,'reg');r.extend([r2_score(y[j],v),abs(y[j]-v).mean()])
 return r
out=Parallel(n_jobs=3)(delayed(one)(c,h) for c,h in [('Ln',L)]+[(c[6:],M[c].values>0) for c in M if M[c].sum()>=10])
pd.DataFrame(out,columns=['Metal','Test','Train','ID R²','ID MAE','Prop. R²','Prop. MAE']).to_csv('new/elements.csv',index=False)
