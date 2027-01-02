from specialists import *
from sklearn.metrics import r2_score,mean_squared_error,mean_absolute_error
from scipy.stats import spearmanr
def weights(A,t):
 E=A-t[:,None];cov=E.T@E/len(t)+.08*np.eye(E.shape[1])
 r=minimize(lambda w:w@cov@w,np.ones(len(cov))/len(cov),jac=lambda w:2*cov@w,bounds=[(0,1)]*len(cov),constraints={'type':'eq','fun':lambda w:w.sum()-1},method='SLSQP',options={'ftol':1e-10})
 assert r.success and abs(r.x.sum()-1)<1e-7
 return r.x
def measure(t,z):
 k=int(np.ceil(.05*len(t)))
 hits=len(set(np.argsort(-t,kind='stable')[:k])&set(np.argsort(-z,kind='stable')[:k]))
 s=t>=0
 return [len(t),r2_score(t,z),mean_squared_error(t,z)**.5,mean_absolute_error(t,z),spearmanr(t,z).statistic,hits,k,hits/k,np.mean(z[s]-t[s]),np.abs(t[s]-z[s]).mean(),np.sum(z[s]<t[s]),s.sum(),np.abs(t[t< -5]-z[t< -5]).mean()]
def loadspec(excluded):
 key=''.join(map(str,sorted(excluded)))
 return dict(np.load('results/spec_'+key+'.npz'))
def run_eval():
 keep=['Original_CatBoost','CB_chem7','Nested_stack']
 Z=old[keep].copy()
 trials=[];best=[];wrows=[];audit=[]
 for i in range(1,6):
  a,b,kfolds=parts(i)
  H=inn[inn.outer==i].set_index('refcode').loc[p.CSD_refcode[a]].drop(columns='outer')
  O=old.loc[b,H.columns].copy()
  assert np.allclose(O.to_numpy()@weights(H.to_numpy(),y[a]),Z.Nested_stack.values[b],atol=1e-6)
  spec=loadspec([i])
  S={name:np.full(len(y),np.nan) for name in spec}
  for t,v in kfolds:
   j=int(F[v[0]])
   exc=np.flatnonzero((F==i)|(F==j))
   for name,value in loadspec([i,j]).items():S[name][v]=value[F[exc]==j]
   audit.append([i,j,len(t),len(v),len(b),len(set(p.group[t])&set(p.group[v])),len(set(p.group[a])&set(p.group[b]))])
  for name,z in spec.items():
   Z.loc[b,name]=z;H[name]=S[name][a];O[name]=z
  for name,z in dict(np.load('results/corr%d.npz'%i)).items():Z.loc[b,name]=z
  for stage in ['Specialist_stack','Expanded_stack','Tuned_stack']:
   if stage=='Expanded_stack':
    for name,n in budget.items():
     fn='results/%s_%d'%(name,i)
     dat=np.load(fn+'.npz');trial=pd.read_csv(fn+'.csv')
     trial['outer']=i;trial['model']=name;trials.append(trial)
     comp=trial[trial.state.eq('COMPLETE')]
     row=comp.loc[comp.value.idxmin()]
     assert len(trial)==n and np.allclose(row.value,mean_squared_error(y[a],dat['oof'])**.5)
     best.append([i,name,len(trial),len(comp),len(trial)-len(comp),row.number,row.value,json.dumps({k[7:]:v for k,v in row.items() if k.startswith('params_') and pd.notna(v)},default=str)])
     Z.loc[b,name]=dat['outer'];H[name]=dat['oof'];O[name]=dat['outer']
   columns=list(budget) if stage=='Tuned_stack' else list(H.columns)
   A=H[columns].to_numpy();B=O[columns].to_numpy()
   assert np.isfinite(A).all() and np.isfinite(B).all()
   w=weights(A,y[a])
   wrows.extend(zip([i]*len(w),[stage]*len(w),columns,w))
   Z.loc[b,stage]=B@w
   if stage=='Tuned_stack':Z.loc[b,'Tuned_selection']=B[:,np.argmin(((A-y[a,None])**2).mean(0))]
 assert np.isfinite(Z.to_numpy()).all()
 pd.concat([p,Z],axis=1).to_csv('predictions_tuned.csv',index=False)
 pd.DataFrame(wrows,columns=['outer','stack','base','weight']).to_csv('stack_weights.csv',index=False)
 pd.concat(trials,ignore_index=True).to_csv('trials.csv',index=False)
 pd.DataFrame(best,columns=['outer','model','trials','completed','pruned','best_trial','inner_RMSE','parameters']).to_csv('best_parameters.csv',index=False)
 pd.DataFrame(audit,columns=['outer','inner','training','validation','assessment','shared_inner_groups','shared_outer_groups']).to_csv('group_audit.csv',index=False)
 rows=[]
 for i in range(6):
  ids=F==i if i else dev
  for name in Z:rows.append([str(i) if i else 'pooled',name,*measure(y[ids],Z[name].values[ids])])
 metrics=pd.DataFrame(rows,columns=['fold','model','N','R2','RMSE','MAE','Spearman','hits','budget','recall','strong_bias','strong_MAE','strong_under','strong_N','weak_MAE'])
 metrics.to_csv('metrics_by_fold.csv',index=False)
 summary=metrics[metrics.fold=='pooled'].copy()
 # Paired group resampling conditional on the outer prediction vectors
 g=pd.factorize(p.group)[0];ng=g.max()+1; rng=np.random.default_rng(20270101)
 error=(Z.values-y[:,None])**2
 bygroup=np.zeros((ng,Z.shape[1]));np.add.at(bygroup,g,error)
 vals=[]
 for step in range(50):
  counts=rng.multinomial(ng,np.ones(ng)/ng,size=100)
  sst=counts@np.bincount(g,y*y)-(counts@np.bincount(g,y))**2/(counts@np.bincount(g))
  dif=bygroup[:,[list(Z).index('Nested_stack')]]-bygroup
  vals.append((counts@dif)/sst[:,None])
 summary['delta_R2']=summary.R2-summary.loc[summary.model=='Nested_stack','R2'].iloc[0]
 summary['lo'],summary['hi']=np.percentile(np.vstack(vals),[2.5,97.5],axis=0)
 summary=summary.sort_values('R2',ascending=False)
 summary.to_csv('H2O_Tuning_Comparison.csv',index=False)
 print(summary[['model','R2','RMSE','MAE','hits','strong_MAE','lo','hi']].round(4).to_string(index=False))
if __name__=='__main__':run_eval()
