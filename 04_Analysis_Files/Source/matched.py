from run import *
from scipy.stats import rankdata
from pathlib import Path
lan=X.filter(regex='^metal_(La|Ce|Pr|Nd|Pm|Sm|Eu|Gd|Tb|Dy|Ho|Er|Tm|Yb|Lu)$').sum(axis=1).values>0
pred=pd.read_csv('predictions.csv')
def calc(seed):
 if seed<20:
  w=pd.read_csv('extra/repeat'+str(seed)+'.csv');i,j=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=100+seed).split(A,b,g));assert np.array_equal(j,w.row)
  reg=w.p.values;prob=w.q.values
 elif seed==20:i,j=tr,te;reg=pred.CatBoost.values[j];prob=pred.C_ET.values[j]
 else:
  j=np.where(lan if seed==21 else ~lan[te])[0]
  if seed==22:j=te[j];i=tr[~lan[tr]]
  else:i=np.where(~np.isin(g,g[j]))[0]
  reg=fit('CatBoost',i,j)[0];prob=fit('C_ET',i,j)[0]
 t=y[j];n=int(np.ceil(.05*len(t)));top=np.argsort(-t,kind='stable')[:n]
 def hits(v):return len(set(top)&set(np.argsort(-v,kind='stable')[:n]))
 cat=fit('C_CatBoost',i,j)[0];m=CatBoostClassifier(depth=9,iterations=150,random_seed=42,learning_rate=.1,verbose=False,thread_count=1,allow_writing_files=False)
 m.fit(A[i],b[i]);direct=m.predict_proba(A[j])[:,1];m.fit(A[i],y[i]>=np.quantile(y[i],.95));ext=m.predict_proba(A[j])[:,1]
 pd.DataFrame(dict(row=j,ref=t,reg=reg,ET=prob,cat6=cat,cat9=direct,tail=ext,lan=lan[j])).to_csv('matched/'+str(seed)+'.csv',index=False)
 return dict(seed=seed,ntrain=len(i),n=len(j),k=n,nlan=lan[j].sum(),toplan=lan[j][top].sum(),recoveredlan=lan[j][np.intersect1d(top,np.argsort(-reg)[:n])].sum(),reg=hits(reg),ET=hits(prob),cat6=hits(cat),cat9=hits(direct),tail=hits(ext),R2=r2_score(t,reg),MAE=mean_absolute_error(t,reg),AUC=roc_auc_score(b[j],prob),regAUC=roc_auc_score(b[j],reg),catAUC=roc_auc_score(b[j],direct))
if __name__=='__main__':
 Path('matched').mkdir(exist_ok=True)
 pd.DataFrame(Parallel(n_jobs=4)(delayed(calc)(k) for k in range(23))).to_csv('stats/matched.csv',index=False)
