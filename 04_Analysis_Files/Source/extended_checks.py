import pandas as pd,numpy as np
w=pd.read_csv('new/strata.csv').iloc[:20]
a=pd.concat([pd.read_csv('matched/%d.csv'%i).nlargest(int(w.k[i]),'ref') for i in range(20)])
assert len(a)==448 and a.row.nunique()==123 and a.lan.sum()==361
assert (w.k==w.tagged).all()
assert np.allclose(w[['Filtered_reg','Filtered_hyd','Filtered_upper','Refit_reg','Refit_hyd','Refit_upper']].median(),[.162281,.117647,.117647,.175192,.111455,.210526],atol=1e-6)
q=pd.read_csv('new/primary_ranks.csv')
assert q[q.tagged].shape[0]==44 and q.loc[q.refRank<=21,'tagged'].all()
assert q.loc[(q.tailRank<=21)&(q.refRank<=21),'regRank'].max()<=21
print('All 448 appearances are tagged, covering 123 unique reference rows and 361 lanthanide appearances. Matched restrictions, ranking overlap and recall medians verified.')
