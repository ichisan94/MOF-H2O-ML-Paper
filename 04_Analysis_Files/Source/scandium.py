from refits import *
from sklearn.metrics import r2_score
h=M.metal_Sc.eq(1).values
j=np.flatnonzero(h)
i=np.flatnonzero(~np.isin(g,g[j]))
a=pd.read_csv('new/properties.csv',index_col=0).loc[M.columns].values
B=np.c_[X.drop(columns=M.columns),M.values@a/M.sum(axis=1).values[:,None]]
s=pd.read_csv('new/elements.csv').set_index('Metal').loc['Sc']
rows=pd.DataFrame(dict(row=j,refcode=D.CSD_refcode.values[j],reference=y[j]))
for label,x in [('ID',X.values),('Prop.',B)]:
 v=fit(i,j,x,'reg');rows[label]=v
 assert np.allclose([r2_score(y[j],v),abs(y[j]-v).mean()],s[[label+' R²',label+' MAE']].values)
 print(label,r2_score(y[j],v),abs(y[j]-v).mean(),(v-y[j]).mean(),np.mean((v-y[j])**2)**.5)
rows.to_csv('new/scandium.csv',index=False)
for name,t in [('Sc',y[j]),('full',y),('primary',y[D.split=='test']),('bcu',y[pd.read_csv('extra/topbcu.csv').row])]:
 print(name,len(t),t.mean(),t.std(),t.var(),((t-t.mean())**2).sum(),t.min(),t.max())
