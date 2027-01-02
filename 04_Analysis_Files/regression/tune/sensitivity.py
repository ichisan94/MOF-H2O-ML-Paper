import pandas as pd,numpy as np
from sklearn.metrics import r2_score,mean_absolute_error,mean_squared_error
a=pd.read_csv('component_predictions.csv')
b=pd.read_csv('outer_predictions.csv')
assert a.CSD_refcode.equals(b.CSD_refcode)
assert a.groupby('component').strict_fold.nunique().max()==1
rows=[]
for label,f in [('Source groups',b),('Source groups excluding linked assessment records',b[~a.crossed_source_folds]),('Regrouped components',a)]:
 for model in ['Original_CatBoost','CB_chem7','Nested_stack','Inner_winner']:
  if model not in f:continue
  y=f.H2O_log10_KH.to_numpy();v=f[model].to_numpy();k=int(np.ceil(len(y)*.05))
  hits=len(set(np.argsort(-y,kind='stable')[:k])&set(np.argsort(-v,kind='stable')[:k]))
  rows.append([label,model,len(y),r2_score(y,v),np.sqrt(mean_squared_error(y,v)),mean_absolute_error(y,v),hits,k])
r=pd.DataFrame(rows,columns=['evaluation','model','n','R2','RMSE','MAE','hits','budget'])
r.to_csv('H2O_Nested_Comparison.csv',index=False)
print(r.round(4).to_string(index=False))
