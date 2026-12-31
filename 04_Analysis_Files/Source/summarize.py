import numpy as np,pandas as pd
from sklearn.metrics import *
from scipy.stats import spearmanr
from pathlib import Path
def read(s):return pd.read_csv('stats/'+s+'.csv')
def write(s,a):pd.DataFrame(a).to_csv('stats/'+s+'.csv',index=False)
exp=read('experiments').set_index('key')
d=pd.read_csv('predictions.csv');rows=[]
for part,fs in [('CV',range(5)),('Test',[5])]:
 h=pd.concat([read('alt'+str(i)) for i in fs]);j=h.row.values
 h['baseline']=d.CatBoost.values[j]
 for k in h.columns[3:]:
  a=h[k].values;t=h.actual.values;n=int(np.ceil(.05*len(t)))
  if k=='taillow':a=-a
  def hits(u):
   return len(set(np.argsort(-u*t,kind='stable')[:n])&set(np.argsort(-u*a,kind='stable')[:n]))
  row=dict(set=part,model=k,rho=spearmanr(t,a).statistic,high=hits(1),low=hits(-1),AUC=roc_auc_score(t>=-3,a))
  if k not in ['taillow','tailhigh','hydro']:
   row.update(R2=r2_score(t,a),MAE=mean_absolute_error(t,a),RMSE=root_mean_squared_error(t,a),bias=np.mean((a-t)[t>=0]),MCC=matthews_corrcoef(t>=-3,a>=-3))
  rows.append(row)
write('loss',rows)
f=exp.filter(regex='^repeat',axis=0).copy();f['recall']=f.high/f.k;f['weak']=f.low/f.k;f['classrec']=f.highq/f.k;f['MCCdiff']=f.MCC-f.regMCC
write('repeat_summary',f.describe().T.reset_index())
h=exp.filter(regex='^learn',axis=0).copy();h['percent']=[int(z[5:].split('_')[0]) for z in h.index];write('learn',h.groupby('percent').mean().reset_index())
h=read('perturb');write('sensitivity',h.groupby('sd').median().reset_index())
p=read('cases').query("split=='test'");w=[]
for k in [5,21,42]:
 for sign in [1,-1]:
  for name,col in [('reg','pred'),('class','prob')]:
   pos=(sign*p[col]).rank(ascending=False,method='first')[(sign*p.actual).rank(ascending=False,method='first')<=k]
   w.append(dict(k=k,side=sign,method=name,**{'b'+str(m):int(np.sort(pos)[int(np.ceil(m*k/100))-1]) for m in [25,50,75,90,100]}))
write('needed',w)
