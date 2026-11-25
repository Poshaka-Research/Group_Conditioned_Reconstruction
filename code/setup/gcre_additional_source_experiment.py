"""Fresh GCRE fits on the frozen additional publisher panel."""
from __future__ import annotations
import argparse
import platform
import sys
import time
from pathlib import Path
import numpy as np
import torch
import sklearn
import pyarrow
import gcre_source_experiment as experiment
import gcre_additional_source_preflight as data

ROOT=Path(__file__).resolve().parents[1]
run=experiment.run
SOURCES=experiment.SOURCES+['setup/gcre_additional_source_experiment.py',
    'setup/gcre_additional_source_preflight.py','docs/GCRE_ADDITIONAL_SOURCE_2026-10-29/SOURCE_SELECTION.json',
    'docs/GCRE_ADDITIONAL_SOURCE_2026-10-29/PROTOCOL.md']

def configure(arm: str, learned: Path) -> None:
    experiment.configure(arm,learned)
    run.prepare=data.prepare

def main() -> None:
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--arm',choices=['conditioned','blind'],required=True)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    if args.out.exists(): raise SystemExit('Refusing overwrite')
    args.out.mkdir(parents=True)
    receipt=dict(status='preflight',arm=args.arm,seed=data.SEED,neural_initialization_ids=[901,902],
        study='additional-source-panel',source_hashes={p:run.screen.base.sha(ROOT/p) for p in SOURCES},
        environment=dict(executable=sys.executable,python=sys.version,platform=platform.platform(),
            numpy=np.__version__,torch=torch.__version__,sklearn=sklearn.__version__,pyarrow=pyarrow.__version__,
            gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,threads=4))
    started=time.perf_counter()
    save=lambda:run.save(args.out/'receipt.json',receipt)
    save()
    try:
        prepared=data.prepare()
        receipt['inner_support']=experiment.check_inner_support(prepared)
        receipt['input_hashes']=prepared[-1]['input_sha256']
        receipt['source_holdout']=prepared[-1]['source_holdout']
        run.save(args.out/'preflight.json',prepared[-1])
        receipt['status']='running';save()
        configure(args.arm,args.out/'learned')
        run.main()
        for rel,h in receipt['source_hashes'].items():
            if run.screen.base.sha(ROOT/rel)!=h: raise ValueError('Source changed: '+rel)
        for p,h in receipt['input_hashes'].items():
            if run.screen.base.sha(p)!=h: raise ValueError('Input changed: '+p)
        receipt['status']='complete'
    except BaseException as exc:
        receipt.update(status='failed',error=repr(exc));raise
    finally:
        receipt['seconds']=time.perf_counter()-started;save()

if __name__=='__main__':main()
