from run import *
from scipy.stats import hypergeom
from catboost import Pool
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import GroupShuffleSplit
from pathlib import Path
Path('stats').mkdir(exist_ok=True)
pred=pd.read_csv('predictions.csv')
p=pred.CatBoost.values;q=pred.C_ET.values
t=y[te];z=b[te];a=p[te];v=q[te]
def save(key,rows):pd.DataFrame(rows).to_csv('stats/'+key+'.csv',index=False)
def ranking(u,w,k):
 order=np.argsort(-w,kind='stable')[:k];ref=np.argsort(-u,kind='stable')[:k];return np.isin(order,ref).sum()
rng=np.random.default_rng(42)
groups=[np.where(g[te]==j)[0] for j in np.unique(g[te])]
rows=[]
for k in range(2000):
 j=np.concatenate([groups[i] for i in rng.integers(0,len(groups),len(groups))])
 # randomize copies before stable tie breaks
 rng.shuffle(j)
 for direction in [1,-1]:
  for pct in [1,5,10]:
   count=int(np.ceil(len(j)*pct/100));h=ranking(direction*t[j],direction*a[j],count)
   rows.append([k,direction,pct,h/count])
df=pd.DataFrame(rows,columns=['rep','direction','pct','recall']);save('resampling',df)
rows=[]
for direction in [1,-1]:
 u=direction*t;w=direction*a;ref=np.argsort(-u,kind='stable');order=np.argsort(-w,kind='stable')
 uniq=pd.Series(order).groupby(g[te][order],sort=False).first().values
 for pct in [1,5,10]:
  n=int(np.ceil(len(u)*pct/100));true=ref[:n];h=ranking(u,w,n);lo,hi=df.query('direction==@direction and pct==@pct').recall.quantile([.025,.975])
  for name,idx in [('standard',order),('diverse',uniq),('probability',np.argsort(-direction*v,kind='stable'))]:
   for budget in sorted(set([5,10,20,21,42,84,125,208,n])):
    hit=np.isin(idx[:budget],true)
    rows.append(dict(side='high' if direction==1 else 'low',pct=pct,n=n,rule=name,budget=budget,hits=hit.sum(),groups=len(np.unique(g[te][idx[:budget]])),hitgroups=len(np.unique(g[te][idx[:budget][hit]])),recall=hit.sum()/n,precision=hit.mean(),expected=budget*n/len(u),low=lo if name=='standard' and budget==n else None,high=hi if name=='standard' and budget==n else None,meanlog=t[idx[:budget]].mean()))
save('budgets',rows)
rows=[];curves=[]
for name,score,cut in [('ET',q,.5),('Cat',p,-3)]:
 for tau in np.linspace(.01,.99,99) if name=='ET' else np.linspace(-6,0,121):
  aa=score[tr]>=tau;bb=score[te]>=tau
  curves.append(dict(method=name,threshold=tau,trainMCC=matthews_corrcoef(b[tr],aa),MCC=matthews_corrcoef(z,bb),TP=(z*bb).sum(),FP=((1-z)*bb).sum()))
 for ratio in [.25,.5,1,2,5,10]:
  a0=pd.DataFrame(curves);cuts=a0[a0.method==name].threshold.to_numpy()
  def cost(j):
   pred0=score[j,None]>=cuts
   return (pred0*(1-b[j,None])).sum(axis=0)+ratio*((~pred0)*b[j,None]).sum(axis=0)
  k=np.argmin(cost(tr));lab=score[te]>=cuts[k];tn,fp,fn,tp=confusion_matrix(z,lab).ravel()
  rows.append(dict(model=name,ratio=ratio,threshold=cuts[k],selected=lab.sum(),TP=tp,FP=fp,FN=fn,TN=tn,cost=cost(te)[k],default=cost(te)[np.argmin(abs(cuts-cut))],all=sum(1-z),none=ratio*sum(z)))
save('costs',rows);save('thresholds',curves)
rows=[];rr=[]
for name,prob in [('raw',v),('Platt',LogisticRegression(C=1e4).fit(q[tr,None],b[tr]).predict_proba(v[:,None])[:,1]),('iso',IsotonicRegression(out_of_bounds='clip').fit(q[tr],b[tr]).predict(v)),('CatLogit',LogisticRegression(C=1e4).fit(p[tr,None],b[tr]).predict_proba(a[:,None])[:,1])]:
 bins=np.minimum(9,(prob*10).astype(int));ece=0
 for h in np.unique(bins):
  j=bins==h;ece+=j.mean()*abs(prob[j].mean()-z[j].mean());rr.append(dict(model=name,bin=h,n=j.sum(),mean=prob[j].mean(),rate=z[j].mean()))
 rows.append(dict(model=name,AUC=roc_auc_score(z,prob),AP=average_precision_score(z,prob),Brier=brier_score_loss(z,prob),logloss=log_loss(z,prob),ECE=ece,MCC=matthews_corrcoef(z,prob>=.5)))
save('calibration',rows);save('bins',rr)
rows=[]
for name,mask in {'all':t==t,'OMS':A[te,11]==1,'closed':A[te,11]==0,'unknown':A[te,-1]==1,'known':A[te,-1]==0,'near':abs(t+3)<=.5,'far':abs(t+3)>.5,'strong':t>=0,'lower':t<-5,'mid':(t>=-5)&(t<0),'agree':(d.CoRE2019_Has_OMS==d.CMoNet_has_OMS).values[te],'conflict':(d.CoRE2019_Has_OMS!=d.CMoNet_has_OMS).values[te]}.items():
 j=mask;e=a[j]-t[j];rows.append(dict(subset=name,n=j.sum(),pos=z[j].sum(),bias=e.mean(),MAE=abs(e).mean(),RMSE=np.sqrt(np.mean(e**2)),SSEshare=sum(e**2)/sum((a-t)**2),within1=(abs(e)<=1).mean(),MCC=matthews_corrcoef(z[j],v[j]>=.5) if len(set(z[j]))>1 else np.nan,wrong=sum((v[j]>=.5)!=z[j])))
save('subgroup',rows)
rows=[]
for cutoff in [-5,-4.5,-4,-3.5,-3,-2.5,-2,-1.5,-1,0,1,2]:
 u=t>=cutoff;w=a>=cutoff;tn,fp,fn,tp=confusion_matrix(u,w).ravel()
 rows.append(dict(cutoff=cutoff,positive=sum(u),called=sum(w),TP=tp,FP=fp,FN=fn,AUC=roc_auc_score(u,a),AP=average_precision_score(u,a),MCC=matthews_corrcoef(u,w)))
save('cutoff',rows)
m=models()['CatBoost'];m.fit(A[tr],y[tr]);assert np.allclose(m.predict(A[te]),a)
sh=m.get_feature_importance(Pool(A[te]),type='ShapValues',thread_count=1)
assert np.allclose(sh.sum(axis=1),a)
save('shap',pd.DataFrame(sh,columns=list(X)+['base']).assign(ref=d.CSD_refcode.values[te]))
save('shapmean',pd.DataFrame(dict(feature=X.columns,average=np.mean(abs(sh[:,:-1]),axis=0),tail=np.mean(sh[t>=0,:-1],axis=0),weak=np.mean(sh[t<-5,:-1],axis=0))).sort_values('average',ascending=False))
i,j=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=2028).split(A[tr],groups=g[tr]));i=tr[i];j=tr[j]
m.fit(A[i],y[i]);err=abs(m.predict(A[j])-y[j]);test=m.predict(A[te]);e=abs(t-test);rows=[]
for method,arr in [('rows',err),('groups',pd.Series(err).groupby(g[j]).max().values)]:
 for level in [.8,.9,.95]:
  radius=np.sort(arr)[int(np.ceil((len(arr)+1)*level))-1]
  good=e<=radius
  rows.append(dict(method=method,level=level,train=len(i),cal=len(j),units=len(arr),radius=radius,coverage=good.mean(),joint=pd.Series(good).groupby(g[te]).all().mean(),tail=good[t>=0].mean(),below=good[t<-5].mean(),certain=(abs(test+3)>radius).sum(),errors=np.sum((abs(test+3)>radius)&((test>=-3)!=z))))
save('bands',rows);save('band_predictions',pd.DataFrame(dict(row=te,pred=test,abs_error=e)))
