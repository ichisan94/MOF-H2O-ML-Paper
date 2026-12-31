from refits import *
from catboost import Pool
i=D.split!='test';j=~i
m=CatBoostRegressor(**opts).fit(X.values[i],y[i])
assert np.allclose(m.predict(X.values[j]),D.CatBoost[j])
v=m.get_feature_importance(Pool(X.values[j]),type='ShapInteractionValues',thread_count=3)
s=np.mean(abs(v[:,:-1,:-1]),axis=0)
pd.DataFrame([(X.columns[a],X.columns[b],s[a,b]) for a,b in zip(*np.triu_indices(len(s),1))],columns=['First','Second','Magnitude']).sort_values('Magnitude',ascending=False).to_csv('new/interactions.csv',index=False)
