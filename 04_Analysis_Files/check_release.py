"""Check archived data and shortlist counts without fitting estimators."""
import csv
from collections import Counter
from pathlib import Path

def read(name):
    with Path(name).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

raw = read('data.csv')
eligible = [r for r in raw if r['H2O_log10_KH']]
features = read('features.csv')
scores = read('predictions.csv')
assert len(raw)==2145 and len(eligible)==len(features)==len(scores)==2142
assert len(features[0])==64
assert [r['CSD_refcode'] for r in eligible]==[r['CSD_refcode'] for r in scores]
assert len({r['split'] for r in scores})==6
for row in scores:
    if row['split'].startswith('fold'):
        row['split']='train'
assert Counter(r['split'] for r in scores)=={'train':1726,'test':416}
groups = {s:{r['group'] for r in scores if r['split']==s} for s in ('train','test')}
assert not groups['train'].intersection(groups['test'])
assert len(groups['train']|groups['test'])==1455
assert len({r['model'] for r in read('benchmark.csv')})==29
ranks=read('new/primary_ranks.csv')
assert len(ranks)==416
hits=[sum(int(r['refRank'])<=21 and int(r[c])<=21 for r in ranks)
      for c in ('cat9Rank','tailRank','regRank')]
assert hits==[3,12,14]
assert len(read('new/ties.csv'))==420
assert len(read('new/ties_summary.csv'))==20
print('Verified data alignment, descriptor count, group separation, benchmark size, primary hits and tie table sizes.')




# Check the two follow-up assignments, including the reserve analysis.
import runpy
runpy.run_path('10_Regression/verify_results.py',run_name='__main__')
