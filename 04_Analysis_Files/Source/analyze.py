from run import *
import matplotlib.pyplot as plt
names=list(models())
metrics=pd.concat([pd.read_csv('tmp/'+n+'.csv') for n in names])
metrics.to_csv('benchmark.csv',index=False)
P=pd.DataFrame({n:np.load('tmp/'+n+'.npy') for n in names})
meta=d.iloc[:,:8].copy();meta['group']=g;meta['split']='test'
for f,(i,j) in enumerate(cv):meta.loc[j,'split']='fold'+str(f+1)
meta.join(P).to_csv('predictions.csv',index=False)
X.to_csv('features.csv',index=False)
o=metrics[metrics.split=='OOF'].set_index('model')
r=o.RMSE.idxmin();c=o.loc[o.RMSE.isna(),'MCC'].idxmax()
print(r,c,flush=True)
print(o.sort_values('RMSE')[['RMSE','R2','MCC','AUC']])
print(metrics.query("split=='test' and part=='eval' and model in @w",local_dict={'w':[r,c]}).T,flush=True)
rows=[]
random=train_test_split(np.arange(len(y)),test_size=.2,random_state=42)
top=d.CMoNet_topology_database.values
def check(title,i,j,a):
 for name in [r,c]:
  cl=name==c
  p=fit(name,i,j,a)[0] if title!='full' else P[name].values[j]
  rows.append(dict(setting=title,model=name,ntrain=len(i),shared_groups=len(set(g[i])&set(g[j])),positive=b[j].sum(),**scores(j,p,cl)))
check('full',tr,te,A)
check('geometry',tr,te,A[:,:11])
check('geometry + OMS + metals',tr,te,A[:,:-10])
check('row random',*random,A)
for t in ['pcu','dia','nbo','bpq','srs']:
 j=np.where(top==t)[0];i=np.where(~np.isin(g,g[j]))[0];check(t,i,j,A)
pd.DataFrame(rows).to_csv('transfer.csv',index=False)
print(pd.DataFrame(rows)[['setting','model','R2','RMSE','AUC','MCC']],flush=True)
a=P[r].values[te];p=P[c].values[te];t=y[te];z=b[te]
rng=np.random.default_rng(42);groups=[np.flatnonzero(g[te]==v) for v in np.unique(g[te])]
boot=[]
for h in range(1000):
 j=np.concatenate([groups[k] for k in rng.integers(0,len(groups),len(groups))])
 m=matthews_corrcoef(z[j],p[j]>=.5);u=matthews_corrcoef(z[j],a[j]>=-3)
 boot.append(dict(R2=r2_score(t[j],a[j]),RMSE=root_mean_squared_error(t[j],a[j]),MAE=mean_absolute_error(t[j],a[j]),MCC_direct=m,MCC_threshold=u,difference=m-u,AUC_direct=roc_auc_score(z[j],p[j]),AUC_regression=roc_auc_score(z[j],a[j])))
pd.DataFrame(boot).quantile([.025,.975]).T.to_csv('intervals.csv')
L=meta.iloc[te].copy();L['pred_log']=a;L['probability']=p;L['actual_rank']=L.H2O_log10_KH.rank(ascending=False,method='first');L['pred_rank']=L.pred_log.rank(ascending=False,method='first')
L.sort_values('pred_rank').to_csv('screening.csv',index=False)
fig,ax=plt.subplots(1,2,figsize=(10,4.4),layout='constrained')
ax[0].scatter(t,a,c=np.where(z,'#00776f','#5558a2'),s=16,alpha=.65,edgecolors='none')
bounds=[min(min(t),min(a))-.3,max(max(t),max(a))+.3]
ax[0].plot(bounds,bounds,'k--',lw=1);ax[0].axhline(-3,color='grey',lw=.7);ax[0].axvline(-3,color='grey',lw=.7)
ax[0].set(xlabel='Reference log₁₀ K$_H$',ylabel='Predicted log₁₀ K$_H$',title='A   Water affinity · '+r,xlim=bounds,ylim=bounds)
for score,label,col in [(p,c[2:],'#00776f'),(a,r+' score','#5558a2')]:
 f,v,_=roc_curve(z,score);ax[1].plot(f,v,label=f'{label}   {roc_auc_score(z,score):.3f}',color=col)
ax[1].plot([0,1],[0,1],'k--',lw=1);ax[1].legend(frameon=False);ax[1].set(xlabel='False-positive rate',ylabel='True-positive rate',title='B   Hydrophilicity · ROC curves')
for h in ax:h.spines[['right','top']].set_visible(False)
fig.savefig('performance.png',dpi=300)
