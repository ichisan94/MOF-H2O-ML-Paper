"""Build the water-affinity lookup files from archived records."""
import csv
from pathlib import Path
root=Path(__file__).resolve().parents[1]
def read(name):
    with (root/name).open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def save(name,rows,cols=None):
    with (root/name).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=cols or list(rows[0]),extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
data=read('06_Data/IDs_targets_splits.csv')
features=read('06_Data/features.csv')
assert len(data)==len(features)==2142
save('06_Data/IDs.csv',data,['row','CoRE_2019_ASR_name','CSD_refcode','CoRE_2024_ID','CMoNet_original_cif_name','group','split'])
save('06_Data/targets.csv',data,['row','CSD_refcode','H2O_KH_mmol_g_Pa','H2O_log10_KH','KH_Classes','CMoNet_hydrophilic'])
inv=[dict(r,**f) for r,f in zip(data,features)]
leaders=[]
for label,n,k in [('test',416,21),('development',1726,87)]:
    pool=[r for r in inv if (r['split']=='test')==(label=='test')]
    assert len(pool)==n
    pool.sort(key=lambda r:-float(r['H2O_log10_KH']))
    for rank,r in enumerate(pool,1):
        r.update(population=label,reference_rank=rank,budget=k,leader=int(rank<=k))
    leaders.extend(pool[:k])
assert [r['CSD_refcode'] for r in leaders[:21]]==[r['ref'] for r in read('01_Results/Top_21/Reference.csv')]
for r in read('01_Results/Shortlist_Exchange.csv'):
    assert (r['CSD_refcode'] in {x['CSD_refcode'] for x in leaders[21:]})==(r['leader']=='True')
save('01_Results/inventory.csv',inv)
save('01_Results/leaders.csv',leaders)
save('03_Benchmark/holdout.csv',[r for r in read('03_Benchmark/Predictions/predictions.csv') if r['split']=='test'])
rows=[dict(grouping=g,**r) for g in ('Source','Component') for r in read('03_Benchmark/Validation/'+g+'/metrics_by_fold.csv') if r['fold']!='pooled']
assert len(rows)==240
save('03_Benchmark/Validation/H2O_validation.csv',rows)
