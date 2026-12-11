#!/usr/bin/env python3
"""Compute local (non-MLIP) descriptors for all QM9NMR molecules, as controls compared within the same framework (EGNN node features) as the MLIP descriptors.
  SOAP: H/C/N/O/F, r_cut 5 Å, n_max 4, l_max 3 → 840 dims → standardization → PCA 256 dims (same dimension as PFP)
  ACSF: H/C/N/O/F, r_cut 6 Å, G2 ×8 + G4 ×8 → 165 dims → standardization
Standardization and PCA are fitted only on atoms of training-fold molecules (train_mol_ids.txt, on the training side for both 13C and 1H).
Output: ~/qm9nmr/QM9NMR_{SOAP,ACSF}_descriptor.npz (key = dsgdb9_XXXXXX.xyz, value = (n_atoms, dim) float32, atom order same as split/*.xyz)
    python compute_local_desc.py [--limit N]
"""
import os, sys, time, json, argparse, numpy as np
from ase import Atoms
from dscribe.descriptors import SOAP, ACSF
H=os.path.expanduser("~"); XYZ=f"{H}/qm9nmr/split"; HERE=os.path.dirname(os.path.abspath(__file__))
ap=argparse.ArgumentParser(); ap.add_argument("--limit",type=int,default=None); a=ap.parse_args()
SP=["H","C","N","O","F"]
soap=SOAP(species=SP,r_cut=5.0,n_max=4,l_max=3,sigma=0.5,periodic=False,sparse=False)
g2=[[eta,rs] for eta,rs in [(0.05,0),(0.5,0),(2,0),(0.5,1.5),(0.5,2.5),(0.5,3.5),(0.5,4.5),(0.5,5.5)]]
g4=[[eta,z,l] for eta in (0.005,0.05) for z in (1,4) for l in (1,-1)]
acsf=ACSF(species=SP,r_cut=6.0,g2_params=g2,g4_params=g4)
print("SOAP dim",soap.get_number_of_features(),"ACSF dim",acsf.get_number_of_features(),flush=True)
keys=sorted(os.listdir(XYZ))
if a.limit: keys=keys[:a.limit]
train=set(open(f"{HERE}/train_mol_ids.txt").read().split())
def read(k):
    L=open(f"{XYZ}/{k}").read().split("\n"); n=int(L[0])
    return Atoms(symbols=[l.split()[0] for l in L[2:2+n]],positions=[[float(v) for v in l.split()[1:4]] for l in L[2:2+n]])
S,A,N=[],[],[]; t0=time.time()
for i,k in enumerate(keys):
    at=read(k); S.append(soap.create(at).astype(np.float32)); A.append(acsf.create(at).astype(np.float32)); N.append(len(at))
    if i%10000==0: print(i,f"{time.time()-t0:.0f}s",flush=True)
off=np.concatenate([[0],np.cumsum(N)]); S=np.concatenate(S); A=np.concatenate(A)
tr=np.concatenate([np.arange(off[i],off[i+1]) for i,k in enumerate(keys) if k in train])
print("atoms",len(S),"train atoms",len(tr),flush=True)
info={"n_mol":len(keys),"n_atoms":int(len(S)),"n_train_atoms":int(len(tr))}
# ACSF: standardization
mu,sd=A[tr].mean(0),A[tr].std(0); sd[sd<1e-8]=1.0; A=(A-mu)/sd; acsf_mu,acsf_sd=mu,sd
# SOAP: standardization → PCA 256
mu,sd=S[tr].mean(0),S[tr].std(0); sd[sd<1e-8]=1.0; S=(S-mu)/sd
rng=np.random.default_rng(0); sub=rng.choice(tr,min(400000,len(tr)),replace=False)
U,sv,Vt=np.linalg.svd(S[sub]-0.0,full_matrices=False)   # already standardized, so mean is 0
ev=(sv**2)/(sv**2).sum(); P=Vt[:256].T.astype(np.float32); S=S@P
# save coefficients to apply the same transform beyond QM9 (e.g. large molecules)
np.savez(f"{HERE}/local_desc_transform.npz",soap_mu=mu,soap_sd=sd,soap_pca=P,acsf_mu=acsf_mu,acsf_sd=acsf_sd)
info["soap_pca256_explained_variance"]=float(ev[:256].sum()); print("SOAP PCA256 explained",ev[:256].sum(),flush=True)
for name,X in (("SOAP",S),("ACSF",A)):
    out=f"{H}/qm9nmr/QM9NMR_{name}_descriptor.npz" if not a.limit else f"{HERE}/test_{name}.npz"
    np.savez(out,**{k:X[off[i]:off[i+1]].astype(np.float32) for i,k in enumerate(keys)}); print("wrote",out,X.shape,flush=True)
json.dump(info,open(f"{HERE}/local_desc_info{'_test' if a.limit else ''}.json","w"),indent=1)
