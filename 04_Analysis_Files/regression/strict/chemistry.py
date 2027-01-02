from base import *
from rdkit import Chem,RDLogger
from rdkit.Chem import rdFingerprintGenerator as fp,Descriptors as D,rdMolDescriptors as M
RDLogger.DisableLog('rdApp.*')
gen=fp.GetMorganGenerator(radius=2,fpSize=1024)
def calc(s):
 mol=Chem.MolFromSmiles(s) if s else None
 if mol is None:return np.zeros(24),np.zeros(1024)
 atoms=mol.GetAtoms()
 n=len(atoms)
 counts=[sum(a.GetAtomicNum()==i for a in atoms) for i in [6,7,8,9,15,16,17,35]]
 props=[n,D.MolWt(mol),D.TPSA(mol),D.MolLogP(mol),D.NumHAcceptors(mol),D.NumHDonors(mol),D.NumRotatableBonds(mol),D.NumAromaticRings(mol),D.RingCount(mol),D.FractionCSP3(mol),Chem.GetFormalCharge(mol),len(Chem.GetMolFrags(mol)),D.TPSA(mol)/n,D.NumHAcceptors(mol)/n,D.NumHDonors(mol)/n,Chem.GetFormalCharge(mol)/n]
 return np.array(props+counts),gen.GetFingerprintAsNumPy(mol)
props,bits=map(np.array,zip(*map(calc,strings)))
np.save('chem',np.nan_to_num(np.c_[X,props]));np.save('bits',bits)
print('parsed',sum(props[:,0]>0))
