from refits import *
from scipy.stats import spearmanr
def top(v,k):return np.argsort(-np.array(v),kind='stable')[:k]
def hits(t,v,k):return len(set(top(t,k))&set(top(v,k)))
j=np.where(D.split=='test')[0];i=np.where(D.split!='test')[0]
out=[]
for c in D.columns[10:33]:
 a=D[c].values
 out.append([c,np.mean((a[i]-y[i])**2)**.5,spearmanr(a[i],y[i]).statistic,hits(y[i],a[i],87),hits(y[j],a[j],21)])
w=pd.DataFrame(out,columns=['Model','RMSE','ρ','CV hits','Test hits']);print(w.sort_values('ρ').tail(3),w.sort_values('CV hits').tail(4));w.to_csv('new/selection.csv',index=False)
t=y[j];u=D.CatBoost.values[j];print('median',np.median(abs(t-u)))
d=pd.read_csv('data.csv').dropna(subset='H2O_log10_KH').reset_index(drop=True)
for ids in [top(t,21),top(-t,21),top(abs(t-u),6)]:
 print(d.CMoNet_metal_types.iloc[j[ids]].value_counts().to_dict(),np.median(np.diff(np.sort(t[ids]))),d.CSD_refcode.iloc[j[ids]].tolist()[:6])
print('known',sum(X.fragment_missing[j]==0),sum((X.fragment_missing[j]==0)&((u>=-3)!=(t>=-3))))
a=pd.read_csv('matched/20.csv')
for c in ['reg','cat9','tail','ET']:
 print(c,L[j[np.intersect1d(top(t,21),top(a[c],21))]].sum())
for name in ['clean','other']:
 a=pd.read_csv(f'new/{name}20.csv');print(name,[hits(y[a.row],a[c],19) for c in a.columns[1:]])
print('H',d[H].CMoNet_metal_types.value_counts().head(),sum(H&L))
b=pd.read_csv('stats/band_predictions.csv')
for h in [L,~L,X.OMS.values==1,X.OMS.values==0,H,~H]:
 r=b[h[b.row]];print(len(r),sum(r.abs_error<=2.433657887888929))
out=[]
for c in M:
 rows=np.where(M[c].values>0)[0];out.append([c[6:],len(rows),len(set(rows)&set(top(y,108))),H[rows].sum(),len(set(rows)&set(j)),len(set(rows)&set(j[top(t,21)]))])
pd.DataFrame(out,columns=['Metal','All','Top 108','Tagged','Test','Top 21']).to_csv('new/prevalence.csv',index=False)
out=[]
for s in range(21):
 a=pd.read_csv(f'matched/{s}.csv').merge(pd.read_csv(f'new/full{s}.csv'),on='row')
 b=pd.read_csv(f'new/other{s}.csv')
 for f in [.01,.02,.05,.10]:
  k=int(np.ceil(f*len(a)));q=int(np.ceil(f*len(b)))
  out.append([s,f,*[hits(a.ref,a[c],k)/k for c in ['reg','cat9','tail','OM']],hits(-a.ref,-a.reg,k)/k,hits(-a.ref,a.lower,k)/k,*[hits(y[b.row],b[c],q)/q for c in b.columns[1:]],min(k,a.lan.sum())/k*a.lan.values[top(a.ref,k)].sum()/a.lan.sum()+max(0,k-a.lan.sum())/k*(~a.lan.values[top(a.ref,k)]).sum()/(~a.lan).sum()])
z=pd.DataFrame(out,columns=['s','f','Reg','Hyd','Upper','OM','Weak','Lower','NR','NH','NU','Ln'])
z.to_csv('new/repeats.csv',index=False)
print(z[z.s<20].groupby('f').median().T);print(z[z.f==.05].iloc[:-1].agg(['min','max']).T)
