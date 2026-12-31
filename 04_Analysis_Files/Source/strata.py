from refits import *
def top(x,k):return np.argsort(-np.asarray(x),kind='stable')[:k]
def one(s):
 a=pd.read_csv(f'matched/{s}.csv').merge(pd.read_csv(f'new/full{s}.csv'),on='row')
 j=a.row.values;i=np.setdiff1d(np.arange(len(y)),j)
 u,v=i[~H[i]],j[~H[j]]
 z=pd.DataFrame(dict(row=v,**{k:fit(u,v,X.values,k) for k in ['reg','hyd','upper']}))
 z.to_csv(f'new/clean{s}.csv',index=False)
 k=int(np.ceil(.05*len(j)));out=dict(seed=s,n=len(j),k=k,tagged=H[j[top(y[j],k)]].sum(),nclean=len(v))
 for tag,b in [('Ln',a[a.lan]),('Other',a[~a.lan]),('Filtered',a[~H[j]]),('Refit',z),('Full',a)]:
  t=y[b.row];w=int(np.ceil(.05*len(b)));out[tag+'_k']=w
  for c,key in zip(['reg','hyd','upper'] if tag=='Refit' else ['reg','cat9','tail','OM'],['reg','hyd','upper','OM']):
   out[tag+'_'+key]=np.isin(top(b[c],w),top(t,w)).mean()
 base=top(a.reg,k)
 for c in ['OM','tail','cat9','ET']:
  r=top(a[c],k)
  out[c+'_shared']=np.isin(base,r).sum()
  out[c+'_common_hits']=np.isin(np.intersect1d(base,r),top(a.ref,k)).sum()
  out[c+'_boundary_ties']=(a[c]==a[c].iloc[r[-1]]).sum()
 return out
if __name__=='__main__':
 pd.DataFrame(Parallel(n_jobs=5)(delayed(one)(s) for s in range(21))).to_csv('new/strata.csv',index=False)
