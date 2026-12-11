#!/usr/bin/env python3
"""Rebuild the mapping between eSEN descriptor molecules (~/QM9_dipole/qm9_xyz_fixed/mol_XXXXXX.xyz) and QM9NMR molecules (~/qm9nmr/split/dsgdb9_XXXXXX.xyz) (2026-11-15).
v1 (build_esen_mapping.py) matched on exact keys of coordinates rounded to 4 decimal places, so 2,103 molecules straddling a rounding boundary went unmatched
(coordinate differences for the same molecule are below 0.0001 Å). v2 keeps the v1 matches and matches the rest by "same composition and max coordinate difference over all atoms below 1e-3 Å".
If atom order differs, build the permutation by nearest neighbor within the molecule (element must match), as in v1.
Output: esen_mol_mapping_v2.npz (dsgdb9, tag, perm in the same format as v1)
"""
import glob, os
from collections import Counter, defaultdict
import numpy as np
H = os.path.expanduser("~"); Q = f"{H}/qm9nmr/split"; E = f"{H}/QM9_dipole/qm9_xyz_fixed"; TOL = 1e-3
def rd(p):
    L = open(p).read().split("\n"); n = int(L[0])
    return [l.split()[0] for l in L[2:2 + n]], np.array([[float(x.replace("*^", "e")) for x in l.split()[1:4]] for l in L[2:2 + n]])
v1 = np.load(f"{H}/qm9nmr/EGNN_PFP/esen_mol_mapping.npz", allow_pickle=True)
dsg, tag, perm = list(v1["dsgdb9"]), list(v1["tag"]), list(v1["perm"]); got, used = set(dsg), set(tag)
idx = defaultdict(list)
for f in glob.glob(f"{E}/mol_*.xyz"):
    t = os.path.basename(f)[:-4]
    if t in used: continue
    s, p = rd(f); idx[tuple(sorted(Counter(s).items()))].append((t, s, p))
miss = [k for k in sorted(os.listdir(Q)) if k not in got]; added = 0; failed = []
for k in miss:
    s, p = rd(f"{Q}/{k}"); best = None
    for t, s2, p2 in idx.get(tuple(sorted(Counter(s).items())), []):
        if t in used: continue
        if s == s2: pm = np.arange(len(s)); d = np.abs(p - p2).max()
        else:
            D = np.linalg.norm(p[:, None] - p2[None], axis=-1); pm = D.argmin(1)
            if len(set(pm)) != len(s) or any(s[i] != s2[j] for i, j in enumerate(pm)): continue
            d = np.abs(p - p2[pm]).max()
        if best is None or d < best[1]: best = (t, d, pm.astype(np.int32))
    if best and best[1] < TOL: dsg.append(k); tag.append(best[0]); perm.append(best[2]); used.add(best[0]); added += 1
    else: failed.append(k)
P = np.empty(len(perm), dtype=object); P[:] = perm
np.savez(f"{H}/qm9nmr/EGNN_PFP/esen_mol_mapping_v2.npz", dsgdb9=np.array(dsg), tag=np.array(tag), perm=P)
print(f"v1 {len(v1['dsgdb9']):,} molecules + added {added:,} molecules = {len(dsg):,} molecules (unmatched {len(failed)}: {failed[:5]})")
