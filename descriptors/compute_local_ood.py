#!/usr/bin/env python3
"""Apply the same SOAP / ACSF transform as QM9NMR to all molecules of the 5 external sets (2026-11-14). Settings and standardization/PCA coefficients are the same as compute_local_desc.py (shared the same way as compute_local_mol.py).
Output: ~/qm9nmr/case_studies/case_studies_LOCAL_descriptor.npz (keys "soap/<set>/<molecule>.xyz" and "acsf/<set>/<molecule>.xyz")
    ~/venvs/dscribe_env/bin/python compute_local_ood.py
"""
import os, glob, numpy as np
from ase.io import read
H = os.path.expanduser("~"); LD = f"{H}/qm9nmr/local_desc"
src = open(f"{LD}/compute_local_desc.py").read(); ns = {"__file__": f"{LD}/compute_local_desc.py"}
import sys; argv = sys.argv; sys.argv = sys.argv[:1]; exec(src[:src.index('print("SOAP dim"')], ns); sys.argv = argv
T = np.load(f"{LD}/local_desc_transform.npz"); out = {}
for c in ["pyrimidinone", "40drugs", "GDB", "12drugs", "PAH"]:
    for p in sorted(glob.glob(f"{H}/qm9nmr/case_studies/split_xyz/{c}/*.xyz")):
        at = read(p); k = f"{c}/{os.path.basename(p)}"
        out[f"soap/{k}"] = (((ns["soap"].create(at) - T["soap_mu"]) / T["soap_sd"]) @ T["soap_pca"]).astype(np.float32)
        out[f"acsf/{k}"] = ((ns["acsf"].create(at) - T["acsf_mu"]) / T["acsf_sd"]).astype(np.float32)
    print(c, "done", flush=True)
np.savez(f"{H}/qm9nmr/case_studies/case_studies_LOCAL_descriptor.npz", **out); print(len(out) // 2, "molecules")
