from refits import *
d=pd.read_csv('data.csv').dropna(subset='H2O_log10_KH').reset_index(drop=True)
a=pd.read_csv('matched/20.csv')
s=d['CMoNet_mofid-v1'].str.split()
known=s.str.len()==2
assert known.sum()==1807 and s[known].str[1].str.startswith('MOFid-v1').all()
assert s[known].str[0].str.contains(r'\.').all()
assert (s[~known].str[0]=='unknown').all()
for c in ['CMoNet_original_cif_name','CoRE_2019_ASR_name']:
 assert d[c].str.split('_').str[0].eq(d.CSD_refcode).all()
j=a.row.to_numpy()
assert H[j].sum()==44 and H[a.nlargest(21,'ref').row].all()
assert sum(L[j]&H[j])==17 and (H&L).sum()==118
assert np.allclose(pd.read_csv('new/clean20.csv').reg,pd.read_csv('extra/nohigh.csv').p)
assert np.allclose(pd.read_csv('new/full20.csv').OM,pd.read_csv('extra/blockOM.csv').p)
assert np.allclose(pd.read_csv('new/other20.csv').reg,pd.read_csv('matched/22.csv').reg)
z=pd.read_csv('new/repeats.csv').query('s<20 and f==.05')
assert np.allclose(z[['Reg','Hyd','Upper','OM','NR','NH','NU']].median(),[.6,.227273,.595455,.6,.287037,.277778,.261209],atol=1e-6)
w=pd.read_csv('new/elements.csv').iloc[1:];assert (w['Prop. R²']>w['ID R²']).sum()==20
assert len(pd.read_csv('new/interactions.csv'))==2016
print('Verified fragment syntax, identifiers, tag overlap, three independent prediction matches, repeated recall medians, element comparisons and interaction count.')
