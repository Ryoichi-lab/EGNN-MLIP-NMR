#!/usr/bin/env python3
"""
Extract eSEN-md FINAL-layer descriptors (L=0 to L=3) for all molecules.

node_embedding shape: [n_atoms, 25, 128]
  L=0: index 0        → [n_atoms,  1, 128]  scalar
  L=1: index 1:4      → [n_atoms,  3, 128]  vector
  L=2: index 4:9      → [n_atoms,  5, 128]  rank-2 tensor
  L=3: index 9:16     → [n_atoms,  7, 128]  rank-3 tensor

Each molecule is saved as a separate .npz file:
  {mol_id}_esen.npz with keys: esen_l0, esen_l1, esen_l2, esen_l3

Usage:
  python extract_esen_all_L.py --in_pkl dipole_data_500.pkl --out_dir esen_allL_500
"""

import argparse
import pickle
from pathlib import Path

import numpy as np
import torch
from ase import Atoms
from fairchem.core import FAIRChemCalculator
from tqdm import tqdm

CKPT = "/home/users/uchiyama/.cache/fairchem/models--facebook--OMol25/snapshots/cfde8f099598605c6817b3adfa616b2238139b21/checkpoints/esen_md_direct_all.pt"

# Spherical harmonic index slices in eSEN node_embedding (25 components total)
L_SLICES = {
    "esen_l0": slice(0, 1),    # L=0:  1 component  → [n_atoms,  1, 128]
    "esen_l1": slice(1, 4),    # L=1:  3 components → [n_atoms,  3, 128]
    "esen_l2": slice(4, 9),    # L=2:  5 components → [n_atoms,  5, 128]
    "esen_l3": slice(9, 16),   # L=3:  7 components → [n_atoms,  7, 128]
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_pkl",  type=str, default="dipole_data_500.pkl")
    ap.add_argument("--out_dir", type=str, default="esen_allL_500")
    args = ap.parse_args()

    base = Path(__file__).parent
    with open(base / args.in_pkl, "rb") as f:
        data = pickle.load(f)
    print(f"Loaded {len(data)} molecules from {args.in_pkl}")

    out_dir = base / args.out_dir
    out_dir.mkdir(exist_ok=True)

    print("Loading eSEN-md model...")
    calc = FAIRChemCalculator.from_model_checkpoint(CKPT, task_name="omol")
    backbone = calc.predictor.app_state()["model"].module.backbone
    print("Model loaded.")

    # register hook once; reuse for every molecule
    node_feats = {}
    def hook_fn(module, input, output):
        node_feats["x"] = output["node_embedding"].detach().cpu()
    handle = backbone.register_forward_hook(hook_fn)

    n_ok = n_err = 0
    try:
        for entry in tqdm(data, desc="eSEN L0-L3 extract"):
            mol_id = entry["mol_id"]
            out_path = out_dir / f"{mol_id}_esen.npz"
            if out_path.exists():
                n_ok += 1
                continue

            try:
                atoms = Atoms(symbols=entry["symbols"], positions=entry["positions"])
                atoms.info["charge"] = 0
                atoms.info["spin_multiplicity"] = 1
                atoms.calc = calc
                atoms.get_potential_energy()

                x = node_feats["x"]   # [n_atoms, 25, 128]

                arrays = {k: x[:, s, :].numpy().astype(np.float32)
                          for k, s in L_SLICES.items()}
                # L=0 squeeze to [n_atoms, 128] for convenience
                arrays["esen_l0"] = arrays["esen_l0"].squeeze(1)

                np.savez_compressed(out_path, **arrays)
                n_ok += 1

            except Exception as e:
                print(f"  [SKIP] {mol_id}: {e}")
                n_err += 1
    finally:
        handle.remove()

    print(f"\nDone: {n_ok} OK, {n_err} skipped  →  {out_dir}/")

    # sanity check on first file
    first = sorted(out_dir.glob("*.npz"))[0]
    d = np.load(first)
    print(f"\nSanity check ({first.name}):")
    for k in ["esen_l0", "esen_l1", "esen_l2", "esen_l3"]:
        print(f"  {k}: {d[k].shape}  dtype={d[k].dtype}")


if __name__ == "__main__":
    main()
