import pandas as pd,numpy as np
d=pd.read_csv('predictions.csv');t=d[d.split=='test'].copy()
assert len(t)==416 and not set(t.group)&set(d[d.split!='test'].group)
assert d.iloc[:,10:].shape[1]==29 and not d.iloc[:,10:].isna().any().any()
t['error']=(t.CatBoost-t.H2O_log10_KH).abs()
t['misclass']=(t.C_ET>=.5)!=t.CMoNet_hydrophilic
t['near']=(t.H2O_log10_KH+3).abs()<=.5
print(t.groupby('near').agg({'error':['size','mean'],'misclass':['sum','mean']}))
print(t.groupby('KH_Classes').error.agg(['size','mean']))
print(pd.crosstab(t.CMoNet_hydrophilic,t.C_ET>=.5))
for k in [5,21,42]:
 u=t.nlargest(k,'CatBoost');v=t.nlargest(k,'H2O_log10_KH');w=u[u.index.isin(v.index)]
 print(k,len(w),w.group.nunique(),v.group.nunique(),u.group.nunique())
print(t.nlargest(5,'CatBoost')[['CSD_refcode','CatBoost','H2O_log10_KH','group']])
print(t.group.nunique(),t.groupby('group').size().max())
