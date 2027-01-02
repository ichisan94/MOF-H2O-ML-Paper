import os
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[v]='1'
import pandas as pd,numpy as np,re
from pathlib import Path
p=pd.read_csv('splits.csv',float_precision='round_trip')
d=pd.read_csv('data.csv',float_precision='round_trip').dropna(subset=['H2O_log10_KH']).reset_index(drop=True)
x=pd.read_csv('features.csv',float_precision='round_trip')
assert d.CSD_refcode.equals(p.CSD_refcode) and np.allclose(d.H2O_log10_KH,p.H2O_log10_KH)
assert p.groupby('group').split.nunique().max()==1
test=(p.split=='test').values;dev=~test;y=p.H2O_log10_KH.values
folds=[(np.where(dev&(p.split!=f))[0],np.where(p.split==f)[0]) for f in sorted(p.split.unique()) if f!='test']+[(np.where(dev)[0],np.where(test)[0])]
def make():
 a=x.iloc[:,:11].values.T
 lcd,pld,lfpd,rho,asa,ag,nsa,ng,vf,av,nv=a
 ln=x.filter(regex='^metal_(La|Ce|Pr|Nd|Pm|Sm|Eu|Gd|Tb|Dy|Ho|Er|Tm|Yb|Lu)$').sum(axis=1)
 oms=(d.CoRE2019_Has_OMS=='Yes').astype(int)
 z=pd.DataFrame(dict(ln=ln,oms2=oms,both=oms+x.OMS,lnOMS=ln*(oms+x.OMS),gap=lcd-pld,neck=pld/(lcd+.01),frac=asa/(asa+nsa+.1),area=asa+nsa,areaG=ag+ng,vol=av+nv,solid=rho/(1.01-vf),ratio=(ag+ng)/(av+nv+.001)))
 strings=d['CMoNet_mofid-v1'].str.split().str[0].replace('unknown','')
 for i,c in enumerate(['O-','C(=O)','n','N','[nH]','[OH]','O','F','P','S','c','Cl','Br','=','+', '-', '#','1','2','.','[O]','CO','O=','(O)','cc','[N]','[O-]C(=O)']):
  z['token'+str(i)]=strings.str.count(re.escape(c))
 z['length']=strings.str.len()
 z['polar']=(x.fragment_N+x.fragment_O)
 z['polar_density']=z.polar*rho
 z['oxygen_density']=x.fragment_O*rho
 z['polar_area']=z.polar/(ag+ng+1)
 z['metal_count']=x.filter(like='metal_').sum(axis=1)
 return pd.concat([x,z],axis=1).fillna(0).values,strings
X,strings=make()
