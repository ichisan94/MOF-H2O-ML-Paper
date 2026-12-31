from run import *
pred=pd.read_csv('predictions.csv');rows=[]
for value in [0,1]:
 i=tr[A[tr,11]==value];j=te[A[te,11]==value]
 for key in ['pooled','restricted']:
  a=pred.CatBoost.values[j] if key=='pooled' else fit('CatBoost',i,j)[0]
  q=pred.C_ET.values[j] if key=='pooled' else fit('C_ET',i,j)[0]
  pd.DataFrame(dict(row=j,pred=a,prob=q)).to_csv(f'stats/{key}{value}.csv',index=False)
  rows.append(dict(OMS=value,fit=key,ntrain=len(tr) if key=='pooled' else len(i),n=len(j),R2=r2_score(y[j],a),MAE=mean_absolute_error(y[j],a),AUC=roc_auc_score(b[j],q),MCC=matthews_corrcoef(b[j],q>=.5),hits=scores(j,a,False)['hits5']))
pd.DataFrame(rows).to_csv('stats/within.csv',index=False)
