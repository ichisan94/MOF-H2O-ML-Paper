import pandas as pd,numpy as np
from pathlib import Path
from sklearn.metrics import r2_score
q=pd.read_csv('tune/predictions_tuned.csv');y=q.H2O_log10_KH.values
r=pd.read_csv('tune/H2O_Tuning_Comparison.csv')
x=pd.read_csv('tune/features.csv');d=pd.read_csv('flags.csv')
assert q.CSD_refcode.equals(d.CSD_refcode)
ln=x.filter(regex='^metal_(La|Ce|Pr|Nd|Pm|Sm|Eu|Gd|Tb|Dy|Ho|Er|Tm|Yb|Lu)$').sum(axis=1).values>0
tag=d.KH_Classes.str.contains('high_loading').values
oms=x.OMS.values>0
parsed=np.load('tune/chem.npy')[:,109]>0
def top(v,k=87):return np.argsort(-np.array(v),kind='stable')[:k]
def mask(ids):return np.isin(np.arange(len(y)),ids)
L=mask(top(y))
def info(ids):
 b=mask(ids);h=b&L
 return [q.group[b].nunique(),sum(b&ln),sum(b&tag),sum(h&ln),sum(h&~ln),sum(h),50*(sum(h&ln)/68+sum(h&~ln)/19)]
def policies(df):
 z=df.Expanded_stack.values;order=top(z,len(y))
 def quota(k):return np.r_[order[ln[order]][:k],order[~ln[order]][:87-k]]
 return {'Unrestricted':order[:87],'Proportional':quota(round(87*ln.mean())),'Minimum 20 other':quota(min(67,sum(ln[order[:87]]))),'One per group':order[~q.group.iloc[order].duplicated()][:87],'Equal families':quota(44)}
def summarize(df):
 b=pd.DataFrame({k:info(top(df[k])) for k in r.model},index=['groups','Ln','tags','LnHits','otherHits','hits','balanced']).T
 a=pd.DataFrame({k:info(v) for k,v in policies(df).items()},index=b.columns).T
 return b,a
b,a=summarize(q)
assert np.all(b.hits.values==r.hits.values)
z=q.Expanded_stack.values;e=z-y
groups={'Tagged':tag,'Untagged':~tag,'Ln':ln,'Other':~ln,'OMS':oms,'No OMS':~oms,'Parsed':parsed,'Unparsed':~parsed,'y < −5':y< -5,'−5 ≤ y < −3':(y>=-5)&(y< -3),'−3 ≤ y < 0':(y>=-3)&(y<0),'y ≥ 0':y>=0}
rows=[]
for name,u in groups.items():
 rows.append([name,sum(u),*np.percentile(y[u],[25,50,75]),100*ln[u].mean(),100*tag[u].mean(),r2_score(y[u],z[u]),np.mean(e[u]**2)**.5,np.abs(e[u]).mean(),e[u].mean(),*np.percentile(np.abs(e[u]),[50,90]),sum(L&mask(top(z))&u),sum(L&u)])
stats=pd.DataFrame(rows,columns='stratum N q25 median q75 Ln tag R2 RMSE MAE bias AE50 AE90 hits leaders'.split())
if __name__=='__main__':
 print(ln.sum(),d.KH_Classes.value_counts(),d[L].KH_Classes.value_counts(),x.OMS.value_counts())
 print(b.iloc[[0,1,4,7,13,19,23]],a,stats.round(3).to_string(index=False),sep='\n')
 stats.to_csv('errors.csv',index=False);b.to_csv('families.csv');a.to_csv('policies.csv')
