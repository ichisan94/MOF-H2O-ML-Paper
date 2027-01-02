from pathlib import Path
import numpy as np,pandas as pd
root=Path(__file__).resolve().parent
rows=[];detail=[]
for scheme,label in [('tune','Source'),('strict','Component')]:
 p=pd.read_csv(root/scheme/'predictions_tuned.csv')
 v=pd.read_csv(root/scheme/'selections.csv')
 assert p.CSD_refcode.equals(v.CSD_refcode) and len(p)==1726
 y=p.H2O_log10_KH.values
 leader=np.zeros(len(y),bool);leader[np.argsort(-y,kind='stable')[:87]]=True
 assert np.array_equal(leader,v.leader)
 other=~v.lanthanide.to_numpy()
 assert (leader&other).sum()==19
 for k,name in [('Original_CatBoost','CatBoost'),('Nested_stack','Initial stack'),('Expanded_stack','Expanded stack')]:
  ranked=np.argsort(-p[k].values,kind='stable');order=ranked[other[ranked]];budget=other[ranked[:87]].sum()
  for n in [budget,5,10,20,30]:
   ids=order[:n];hits=leader[ids].sum()
   rows.append([label,name,'Global' if len(rows)%5==0 else 'Matched',n,hits,100*hits/n,100*hits/19])
  for i,j in enumerate(order[:30]):detail.append([label,name,i+1,p.CSD_refcode[j],p[k][j],y[j],leader[j],i<budget])
d=pd.DataFrame(rows,columns=['Grouping','Model','Rule','Places','Hits','Precision_pct','Recall_pct'])
d.to_csv(root/'within_family.csv',index=False);print(d.round(1).to_string(index=False))
pd.DataFrame(detail,columns=['Grouping','Model','Other_rank','CSD_refcode','Prediction','Reference','Global_leader','Global_nominee']).to_csv(root/'within_family_records.csv',index=False)
