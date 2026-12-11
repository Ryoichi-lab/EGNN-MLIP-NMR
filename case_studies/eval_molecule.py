#!/usr/bin/env python3
"""Predict molecules optimized and NMR-computed with Gaussian using the EGNN models trained on QM9NMR, and compare.
References are mPW1PW91/6-311+G(2d,p) GIAO (same level as QM9NMR), so MAE is computed without correction.
    python eval_molecule.py <name> <dir> [--charge 0]   -> <dir>/<name>_eval.json
"""
import argparse, os, json, importlib.util, numpy as np, torch
H=os.path.expanduser("~"); SC=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "case_studies")
def load(n,f):
    s=importlib.util.spec_from_file_location(n,os.path.join(SC,f)); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
imp=load("impg2","12_impg2_external.py"); es=load("esen","13_esen_ood.py"); ood=imp.ood
ap=argparse.ArgumentParser(); ap.add_argument("name"); ap.add_argument("dir"); ap.add_argument("--charge",type=int,default=0)
ap.add_argument("--pfp-npz",default=None,help="npz containing PFP descriptors (n_atoms,256) (any single key)")
a=ap.parse_args(); D=a.dir; N=a.name
L=open(f"{D}/{N}_opt_final.xyz").read().split("\n"); n=int(L[0])
sym=[l.split()[0] for l in L[2:2+n]]; pos=np.array([[float(v) for v in l.split()[1:4]] for l in L[2:2+n]],dtype=np.float32)
ref=np.full(n,np.nan)
for l in open(f"{D}/{N}_nmr.log"):
    if "Isotropic =" in l:
        t=l.split(); i=int(t[0])-1; assert t[1]==sym[i],(i,t[1],sym[i]); ref[i]=float(t[4])
assert not np.isnan(ref).any()
from ase import Atoms
cache=f"{D}/{N}_desc.npz"
if os.path.exists(cache): z=np.load(cache); Dsc={k:z[k] for k in z.files}
else:
    from mace.calculators import mace_off
    Dsc={"maceoff":np.asarray(mace_off(model="small",device="cpu",default_dtype="float32").get_descriptors(Atoms(symbols=sym,positions=pos),invariants_only=True),dtype=np.float32)}
    from fairchem.core import FAIRChemCalculator
    calc=FAIRChemCalculator.from_model_checkpoint(es.CKPT,task_name="omol",device="cpu"); bb=calc.predictor.app_state()["model"].module.backbone
    at=Atoms(symbols=sym,positions=pos); at.info["charge"]=a.charge; at.info["spin"]=1; at.calc=calc; box={}
    h=bb.register_forward_hook(lambda m,i,o: box.__setitem__("x",o["node_embedding"].detach().cpu())); at.get_potential_energy(); h.remove()
    Dsc["esen"]=box["x"][:,0,:].numpy().astype(np.float32); np.savez(cache,**Dsc)
if a.pfp_npz:
    z=np.load(a.pfp_npz,allow_pickle=True); key=f"{N}_opt_final.xyz" if f"{N}_opt_final.xyz" in z.files else (N if N in z.files else z.files[0]); Dsc["pfp"]=np.asarray(z[key],dtype=np.float32); assert Dsc["pfp"].shape==(n,256)
y=np.nan_to_num(ref).astype(np.float32)
G={k:imp.build_graph(sym,pos,Dsc[k],y) for k in Dsc}
dm,de,dp=192,128,256
cfg={"baseline":("maceoff",(9,1,slice(dm,dm+9),slice(0,1))),"baseline_v2":("maceoff",(5,1,slice(dm,dm+5),slice(0,1))),
     "maceoff":("maceoff",(dm+9,4,slice(0,dm+9),slice(0,4))),"maceoff_nogeo":("maceoff",(dm+5,1,slice(0,dm+5),slice(0,1))),
     "esen":("esen",(de+9,4,slice(0,de+9),slice(0,4))),"esen_nogeo":("esen",(de+5,1,slice(0,de+5),slice(0,1)))}
if "pfp" in Dsc: cfg.update({"pfp":("pfp",(dp+9,4,slice(0,dp+9),slice(0,4))),"pfp_nogeo":("pfp",(dp+5,1,slice(0,dp+5),slice(0,1)))})
dev=torch.device("cpu"); res={"name":N,"n_atoms":n,"n_heavy":int(sum(s!="H" for s in sym))}
for nuc,s in (("13C","C"),("1H","H")):
    m=np.array([q==s for q in sym]); t=ref[m]; res[nuc]={"n":int(m.sum())}
    for v,(gk,c) in cfg.items():
        ck=f"{H}/qm9nmr/EGNN_PFP/training_{nuc}_{v}_holdout"
        if not os.path.exists(f"{ck}/holdout_stats.json"): continue
        ood.VAR_CFG[v]=c; mod=ood.load_model(f"{ck}/best_model.pth",v,dev)
        with torch.no_grad(): p=ood.predict_one(mod,G[gk],v,dev).ravel()[m]
        e=p-t; res[nuc][v]={"mae":float(np.abs(e).mean()),"r2":float(1-(e**2).sum()/((t-t.mean())**2).sum()),
                            "max_ae":float(np.abs(e).max()),"pred":p.tolist(),"true":t.tolist()}
    print(f"== {N} {nuc} ({m.sum()} atoms, heavy atoms {res['n_heavy']})   MAE / R² / max error")
    for v in res[nuc]:
        if v=="n": continue
        r=res[nuc][v]; print(f"  {v:14s} {r['mae']:8.3f} {r['r2']:8.4f} {r['max_ae']:8.2f}")
json.dump(res,open(f"{D}/{N}_eval.json","w"))
