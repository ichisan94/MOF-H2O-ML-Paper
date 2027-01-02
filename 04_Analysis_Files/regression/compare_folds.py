from analysis import *
results=[]
for folder in ['tune','strict']:
 z=pd.read_csv(folder+'/predictions_tuned.csv')
 assert z.CSD_refcode.equals(q.CSD_refcode) and z.groupby('group').split.nunique().max()==1
 assert pd.read_csv(folder+'/group_audit.csv').filter(like='shared').to_numpy().max()==0
 bf,af=summarize(z)
 bf.to_csv(folder+'/families.csv');af.to_csv(folder+'/policies.csv')
 sl=pd.DataFrame(dict(CSD_refcode=q.CSD_refcode,source_group=q.group,leader=L,lanthanide=ln,high_loading=tag,parsed=parsed,OMS=oms))
 for k,v in policies(z).items():
  assert len(np.unique(v))==87
  sl[k]=mask(v)
 sl.to_csv(folder+'/selections.csv',index=False)
 for split in list(sorted(z.split.unique()))+['pool']:
  ids=np.where(z.split==split)[0] if split!='pool' else np.arange(len(y))
  n=int(np.ceil(len(ids)*.05));lead=mask(ids[top(y[ids],n)])
  for key in ['Original_CatBoost','Fixed_average','Nested_stack','Expanded_stack']:
   hat=z[key].values
   hit=lead&mask(ids[top(hat[ids],n)])
   err=(hat-y)[ids]
   results.append([folder,split,key,len(ids),r2_score(y[ids],hat[ids]),np.mean(err**2)**.5,np.abs(err).mean(),hit.sum()/n,hit.sum(),n,sum(hit&ln),sum(lead&ln),sum(hit&~ln),sum(lead&~ln)])
df=pd.DataFrame(results,columns='scheme fold model N R2 RMSE MAE recall hits budget Ln_hits Ln_n other_hits other_n'.split())
df.to_csv('partition_comparison.csv',index=False)
print(df[df.fold=='pool'].round(4).to_string(index=False))
