"""Source-separated matched GCRE fits; historical sources remain unchanged."""
from __future__ import annotations
import argparse
import json
import platform
import sys
import time
from pathlib import Path
import numpy as np
import torch
import sklearn
import pyarrow
import gcre_source_data as data
import learned_fusion_experiment as run
from gcre_source_control import BlindMaskedSetRanker, blind_inputs, fit_pooled_ease

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ['setup/gcre_source_experiment.py','setup/gcre_source_data.py',
    'code/gcre_source_control.py','code/gcre_refresh_families.py',
    'setup/learned_fusion_experiment.py','setup/masked_ranking_screen.py',
    'setup/indic_completion.py','code/linear_bases.py','code/masked_set_ranker.py',
    'code/learned_recipe_fusion.py','docs/GCRE_SOURCE_2026-10-29/PROTOCOL.md']

def configure(arm: str, learned: Path) -> None:
    run.OUT = learned
    run.SEED = data.SEED
    run.prepare = data.prepare
    if arm == 'blind':
        run.MaskedSetRanker = BlindMaskedSetRanker
        run.inputs = blind_inputs
        old_gate = run.fit_gate
        run.fit_gate = lambda pack, utilities, kind, cuisine, strength: old_gate(pack, utilities, kind, False, strength)
        def pooled(x, g, val, vg, stem):
            matrix, lam, curve = fit_pooled_ease(x, val, vg, run.screen.base.LAMS,
                run.screen.base.ease_B, run.screen.base.metrics, run.screen.base.macro)
            run.save(run.OUT/f'{stem}_ease.json', dict(pooled_lambda=lam, pooled_curve=curve,
                groups=[dict(mu=None, score=curve[int(np.argmax(curve))], curve=[]) for _ in range(10)],
                control='pooled only; true group used solely for macro selection'))
            np.savez_compressed(run.OUT/f'{stem}_ease.npz', pool=matrix, groups=np.stack([matrix]*10))
            return [matrix]*10
        run.fit_ease = pooled
    elif arm != 'conditioned':
        raise ValueError(arm)

def check_inner_support(prepared) -> list[dict]:
    x,g,fam,parts,vocab,audit = prepared
    train = parts[0]
    fold = np.array([int(run.hash_fraction(f,12093000)*3) for f in fam[train]])
    reports=[]
    for j in range(3):
        held=train[fold==j]; remain=train[fold!=j]
        internal=np.array([run.hash_fraction(fam[i],12095000+j)<.1 for i in remain])
        counts={k:np.bincount(g[ids],minlength=10).tolist() for k,ids in
                [('fit',remain[~internal]),('validation',remain[internal]),('held',held)]}
        for key,floor in [('fit',30),('held',30),('validation',20)]:
            if min(counts[key]) < floor:
                raise ValueError(f'Inner support failure fold{j}/{key}: {counts[key]}')
        reports.append(dict(fold=j,counts=counts))
    return reports

def main() -> None:
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--arm',choices=['conditioned','blind'],required=True)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    if args.out.exists(): raise SystemExit('Refusing overwrite')
    args.out.mkdir(parents=True)
    receipt=dict(status='preflight',arm=args.arm,seed=data.SEED,
        source_hashes={p:run.screen.base.sha(ROOT/p) for p in SOURCES},
        environment=dict(executable=sys.executable,python=sys.version,platform=platform.platform(),
            numpy=np.__version__,torch=torch.__version__,sklearn=sklearn.__version__,pyarrow=pyarrow.__version__,
            gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,threads=4))
    started=time.perf_counter()
    save=lambda: run.save(args.out/'receipt.json',receipt)
    save()
    try:
        prepared=data.prepare()
        receipt['inner_support']=check_inner_support(prepared)
        receipt['input_hashes']=prepared[-1]['input_sha256']
        run.save(args.out/'preflight.json',prepared[-1])
        receipt['status']='running';save()
        configure(args.arm,args.out/'learned')
        run.main()
        for rel,digest in receipt['source_hashes'].items():
            if run.screen.base.sha(ROOT/rel)!=digest: raise ValueError('Source changed: '+rel)
        for p,digest in receipt['input_hashes'].items():
            if run.screen.base.sha(p)!=digest: raise ValueError('Input changed: '+p)
        receipt['status']='complete'
    except BaseException as exc:
        receipt.update(status='failed',error=repr(exc));raise
    finally:
        receipt['seconds']=time.perf_counter()-started;save()

if __name__=='__main__': main()
