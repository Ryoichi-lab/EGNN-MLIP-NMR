#!/usr/bin/env python3
"""Apply the same SOAP / ACSF transform as QM9NMR (standardization and PCA fitted on the QM9 training folds) to arbitrary molecules (xyz).
    python compute_local_mol.py <xyz> <out.npz>   → out.npz: soap (n,256), acsf (n,165)
"""
import sys, os, numpy as np
from ase.io import read
sys.argv, (xyz, out) = sys.argv[:1], sys.argv[1:3]
HERE=os.path.dirname(os.path.abspath(__file__))
src=open(f"{HERE}/compute_local_desc.py").read()
ns={"__file__":f"{HERE}/compute_local_desc.py"}; exec(src[:src.index("print(\"SOAP dim\"")], ns)      # share only the soap / acsf definitions (avoid duplicating parameters)
T=np.load(f"{HERE}/local_desc_transform.npz")
at=read(xyz)
S=((ns["soap"].create(at)-T["soap_mu"])/T["soap_sd"])@T["soap_pca"]
A=(ns["acsf"].create(at)-T["acsf_mu"])/T["acsf_sd"]
np.savez(out,soap=S.astype(np.float32),acsf=A.astype(np.float32)); print(out,S.shape,A.shape)
