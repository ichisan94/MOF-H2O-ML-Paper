from refits import *
a=pd.read_csv('matched/20.csv').merge(pd.read_csv('new/full20.csv'),on='row')
q=pd.read_csv('stats/cases.csv').query("split=='test'").set_index('ref').loc[D.CSD_refcode[a.row]].reset_index()
for c in ['cat9','tail','OM','ET','reg','ref','lower']:
 q[c+'Rank']=a[c].rank(method='first',ascending=c=='lower').astype(int)
q['tagged']=H[a.row]
q['Ln']=L[a.row]
q['weakRank']=(-a.reg).rank(method='first',ascending=False).astype(int)
q.to_csv('new/primary_ranks.csv',index=False)
print(q.nsmallest(21,'refRank')[['ref','metal','OMS','actual','pred','regRank','cat9Rank','tailRank','OMRank']].round(2).to_string(index=False))
print(q.nlargest(7,'refRank')[['ref','metal','OMS','actual','pred','weakRank','lowerRank']].round(2).to_string(index=False))
for c in ['cat9','tail','OM','ET','reg']:
 print(c,q[q[c+'Rank']<=21][['Ln','tagged','OMS']].sum().tolist(),q[q[c+'Rank']<=21].group.nunique(),q[q.refRank<=21][c+'Rank'].sort_values().tolist())
for h,b in q.groupby(['tagged','Ln']):
 print(h,len(b),b.actual.min(),b.actual.max(),b.error.mean(),b.error.abs().mean(),b.OMS.sum(),(b.regRank<=21).sum(),(b.refRank<=21).sum())
for c in ['reg','cat9','tail','OM','ET']:
 y1=q.loc[q[c+'Rank']<=21,'actual']
 print(c,y1.min(),y1.median(),(y1>=-3).sum(),(y1>=0).sum())
print(q.loc[q.error.abs().nlargest(8).index,['ref','metal','OMS','net','actual','pred','prob','error','regRank','refRank']].round(3).to_string(index=False))
