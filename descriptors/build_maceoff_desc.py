#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Compute and save MACE-OFF23-small invariant descriptors for all QM9NMR molecules.

For use as EGNN node features, following the same approach as PFP (256 dims) / eSEN (128 dims):
use the invariant scalar representation output by the NNP as is.
MACE-OFF23-small returns 2 layers x 96 channels = 192-dim invariants.

Output: QM9NMR_MACEOFF_descriptor.npz
      keys are 'dsgdb9_XXXXXX.xyz', values are (n_atoms, 192) float32
      (same format as the PFP descriptor file QM9NMR_PFP_descriptor.npz)
"""

import argparse
import glob
import os
import time

import numpy as np

QM9NMR_XYZ = os.path.expanduser("~/qm9nmr/split")
OUT = os.path.expanduser("~/qm9nmr/QM9NMR_MACEOFF_descriptor.npz")


def read_xyz(path):
    with open(path) as f:
        L = f.read().split("\n")
    n = int(L[0].strip())
    sym, pos = [], []
    for ln in L[2:2 + n]:
        q = ln.split()
        sym.append(q[0])
        pos.append([float(v.replace("*^", "e")) for v in q[1:4]])
    return sym, np.array(pos, dtype=np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="small")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    from ase import Atoms
    from mace.calculators import mace_off

    print(f"[1/3] Loading MACE-OFF23-{args.model}", flush=True)
    # float32 is enough since only descriptors are extracted (float64 is several times slower)
    calc = mace_off(model=args.model, device=args.device, default_dtype="float32")

    files = sorted(glob.glob(os.path.join(QM9NMR_XYZ, "dsgdb9_*.xyz")))
    if args.limit:
        files = files[:args.limit]
    print(f"[2/3] Computing descriptors for {len(files):,} molecules", flush=True)

    out = {}
    t0 = time.time()
    n_fail = 0
    for i, p in enumerate(files):
        if i % 5000 == 0 and i:
            el = time.time() - t0
            print(f"    {i:,} / {len(files):,}  {el:.0f}s  "
                  f"({i/el:.1f} mol/s, remaining {(len(files)-i)/(i/el)/60:.1f} min)",
                  flush=True)
        try:
            sym, pos = read_xyz(p)
            d = calc.get_descriptors(Atoms(symbols=sym, positions=pos),
                                     invariants_only=True)
            out[os.path.basename(p)] = np.asarray(d, dtype=np.float32)
        except Exception as e:
            n_fail += 1
            if n_fail <= 5:
                print(f"    [WARN] {os.path.basename(p)}: {e}", flush=True)

    dim = next(iter(out.values())).shape[1]
    print(f"[3/3] Saving ({len(out):,} molecules / {n_fail:,} failed / dim {dim})", flush=True)
    np.savez_compressed(OUT, **out)
    print(f"Saved: {OUT}  ({os.path.getsize(OUT)/1e9:.2f} GB)", flush=True)


if __name__ == "__main__":
    main()
