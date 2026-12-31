from refits import *
from collections import defaultdict
hits=defaultdict(list)
deltas=[]
for s in range(20):
 a=pd.read_csv(f'matched/{s}.csv').merge(pd.read_csv(f'new/full{s}.csv'),on='row',validate='1:1')
 k=int(np.ceil(.05*len(a)))
 t=set(a.nlargest(k,'ref').row)
 found={c:sorted(t&set(a.nlargest(k,c).row)) for c in ['ref','reg','cat9','tail','OM']}
 for c,rows in found.items():hits[c].extend(rows)
 deltas.append((len(found['tail'])-len(found['cat9']))/k)
z=[]
for c,x in hits.items():
 m=np.unique(x);z.append([c,len(x),len(m),L[m].sum(),(~L[m]).sum()])
z=pd.DataFrame(z,columns=['Score','Hits','Distinct','Ln','Other'])
print(z);z.to_csv('new/distinct.csv',index=False)
print(min(deltas),np.mean(deltas),np.median(deltas))
w=pd.read_csv('stats/bands.csv').query('level==0.9').set_index('method')
b=pd.read_csv('stats/band_predictions.csv').merge(pd.read_csv('matched/20.csv'),on='row',validate='1:1')
assert np.allclose(abs(b.pred-b.ref),b.abs_error)
r=[]
for c in ['all','reg','tail','cat9','pred']:
 t=b if c=='all' else b.nlargest(21,c)
 r.append([c,len(t),*[(t.abs_error<=w.loc[f,'radius']).sum() for f in ['rows','groups']]])
r=pd.DataFrame(r,columns=['Selection','n','Row','Group'])
print(r);r.to_csv('new/shortlist_coverage.csv',index=False)
