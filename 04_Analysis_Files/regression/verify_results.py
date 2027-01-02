"""Validate follow-up metrics with Python's standard library. No fitting required."""
import csv, math
from pathlib import Path
from statistics import mean
root=Path(__file__).resolve().parent
def read(f):
    with f.open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))
def check(condition,label):
    if not condition: raise ValueError(label)
def top(vals,n=87):
    return sorted(range(len(vals)),key=vals.__getitem__,reverse=True)[:n]
def verify():
    d=read(root.parent/'06_Data/IDs_targets_splits.csv') if (root.parent/'06_Data/IDs_targets_splits.csv').is_file() else read(root.parent/'IDs_targets_splits.csv')
    dev=[r['CSD_refcode'] for r in d if r['split']!='test']
    check(len(dev)==len(set(dev))==1726,'development universe')
    for folder,ng,completed in [('tune',1164,770),('strict',1129,825)]:
        sub=root/folder
        p=read(sub/'predictions_tuned.csv')
        v=read(sub/'selections.csv')
        check([r['CSD_refcode'] for r in p]==dev==[r['CSD_refcode'] for r in v],'ID alignment')
        groups={}
        for row in p:
            check(groups.setdefault(row['group'],row['split'])==row['split'],'shared assessment group')
        check(len(groups)==ng and len(set(groups.values()))==5,'fold assignment')
        audit=read(sub/'group_audit.csv')
        check(len(audit)==20 and all(int(r['shared_inner_groups'])==int(r['shared_outer_groups'])==0 for r in audit),'group overlap')
        trials=read(sub/'trials.csv')
        check(len(trials)==1400 and sum(r['state']=='COMPLETE' for r in trials)==completed,'trial count')
        y=[float(r['H2O_log10_KH']) for r in p]
        leaders=set(top(y))
        ln={i for i,r in enumerate(v) if r['lanthanide']=='True'}
        check(len(ln&leaders)==68 and len(ln)==183,'reference families')
        mu=mean(y);ss=sum((a-mu)**2 for a in y)
        summary=read(sub/'H2O_Tuning_Comparison.csv')
        fam={r['']:r for r in read(sub/'families.csv')}
        check(len(summary)==len(fam)==24,'comparison size')
        for r in summary:
            k=r['model'];z=[float(row[k]) for row in p]
            e=[a-b for a,b in zip(z,y)];rss=sum(a*a for a in e)
            for col,value in [('R2',1-rss/ss),('RMSE',math.sqrt(rss/len(y))),('MAE',mean(map(abs,e)))]:
                check(abs(float(r[col])-value)<1e-7,(folder,k,col))
            hits=set(top(z))&leaders
            check(len(hits)==int(r['hits']) and len(hits&ln)==float(fam[k]['LnHits']) and len(hits-ln)==float(fam[k]['otherHits']),k)
        order=top([float(r['Expanded_stack']) for r in p],len(p))
        def chosen(key):return {i for i,r in enumerate(v) if r[key]=='True'}
        base=chosen('Unrestricted');reserve=chosen('Minimum 20 other')
        check(base==set(order[:87]) and reserve==set([i for i in order if i in ln][:67]+[i for i in order if i not in ln][:20]),'policy membership')
        for row in read(sub/'policies.csv'):
            a=chosen(row['']);h=a&leaders
            check(len(a)==87 and len(h)==float(row['hits']) and len(h-ln)==float(row['otherHits']) and len(h&ln)==float(row['LnHits']),'policy hits')
        if folder=='strict':
            check((len(base&reserve),len((base-reserve)&leaders),len((reserve-base)&leaders),len((base&leaders)-ln),len((reserve&leaders)-ln),len(base&leaders),len(reserve&leaders))==(71,3,3,2,5,61,61),'graphical abstract')
        print(folder,ng,'groups, 24 procedures, 5 policies and 1,400 trials verified.')
if __name__=='__main__':verify()
