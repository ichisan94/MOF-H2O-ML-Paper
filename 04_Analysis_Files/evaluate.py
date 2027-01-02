"""Check all pooled regression R² values from archived predictions."""
from pathlib import Path
import csv,math,sys
root=Path(__file__).resolve().parents[1]
def read(p):
 with (root/p).open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
rows=[['Stage','Model','Evaluation','N','R2']]
def check(stage,m,label,data,score):
 y=[float(r['H2O_log10_KH']) for r in data]
 avg=sum(y)/len(y)
 r2=1-sum((v-float(r[m]))**2 for v,r in zip(y,data))/sum((v-avg)**2 for v in y)
 if not math.isclose(r2,float(score),abs_tol=1e-8):raise ValueError((stage,m,label,r2,score))
 rows.append([stage,m,label,str(len(y)),score])
p=read('03_Benchmark/Predictions/predictions.csv')
for r in read('03_Benchmark/parity_metrics.csv'):
 test=r['split']=='Held-out test'
 check('Benchmark',r['model'],r['split'],[x for x in p if (x['split']=='test')==test],r['R2'])
for g in ['Source','Component']:
 p=read('03_Benchmark/Validation/'+g+'/predictions_tuned.csv')
 for r in read('03_Benchmark/comparison.csv'):
  if r['grouping']==g:check('Refinement',r['model'],g,p,r['R2'])
assert len(rows)==95
path=root/'03_Benchmark/R2.csv'
if '--write' in sys.argv:
 with path.open('w',encoding='utf8',newline='') as f:csv.writer(f).writerows(rows)
with path.open(encoding='utf8') as f:assert list(csv.reader(f))==rows
print('Verified 46 original and 48 refinement R² values from predictions.')
