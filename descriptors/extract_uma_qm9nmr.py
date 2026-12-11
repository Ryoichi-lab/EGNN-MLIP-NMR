#!/usr/bin/env python3
"""For all QM9NMR molecules (~/qm9nmr/split/dsgdb9_*.xyz), extract the 128-dim l=0 component of the UMA uma-s-1p2p1 (omol task, total charge 0, spin multiplicity 1)
backbone output node_embedding (after the final RMS norm) (2026-11-09).
Same tensor position as the eSEN-md descriptor (extract_esen_all_L.py), i.e. the input to the energy readout.
Output: one npz per split (key 'dsgdb9_XXXXXX.xyz', value (n_atoms, 128) float32, atom order same as the split xyz)
    python extract_uma_qm9nmr.py --start 0 --end 130831 --out part0.npz
"""
import argparse, glob, os, time
import numpy as np, torch
from ase import Atoms
from fairchem.core import FAIRChemCalculator
CKPT = os.path.expanduser("~/.cache/huggingface/hub/models--facebook--UMA/snapshots/1f43bb7ff24084b72e8253f9e16fbac19320adae/checkpoints/uma-s-1p2p1.pt")
def read_xyz(p):
    L = open(p).read().split("\n"); n = int(L[0])
    return [l.split()[0] for l in L[2:2 + n]], np.array([[float(v.replace("*^", "e")) for v in l.split()[1:4]] for l in L[2:2 + n]])
ap = argparse.ArgumentParser(); ap.add_argument("--start", type=int, default=0); ap.add_argument("--end", type=int, default=None)
ap.add_argument("--out", required=True); ap.add_argument("--device", default="cuda"); a = ap.parse_args()
files = sorted(glob.glob(os.path.expanduser("~/qm9nmr/split/dsgdb9_*.xyz")))[a.start:a.end]
calc = FAIRChemCalculator.from_model_checkpoint(CKPT, task_name="omol", device=a.device, inference_settings="traineval")   # FP32, MoLE not merged (same setting as training/evaluation). Hooks do not work with nitro
bb = calc.predictor.model.module.backbone
feat = {}
bb.register_forward_hook(lambda m, i, o: feat.__setitem__("x", o["node_embedding"].detach()))
out, fail, t0 = {}, [], time.time()
for k, p in enumerate(files):
    try:
        s, x = read_xyz(p); at = Atoms(symbols=s, positions=x); at.info.update(charge=0, spin=1); at.calc = calc
        at.get_potential_energy()
        v = feat["x"][:, 0, :].float().cpu().numpy(); assert v.shape == (len(s), 128)
        out[os.path.basename(p)] = v.astype(np.float32)
    except Exception as e:
        fail.append(os.path.basename(p)); print("FAIL", os.path.basename(p), e, flush=True)
    if k % 2000 == 0: print(f"{k}/{len(files)} {time.time()-t0:.0f}s", flush=True)
np.savez_compressed(a.out, **out); print(f"Saved {a.out}: {len(out)} molecules, {len(fail)} failed", flush=True)
