"""Full GCRE fits (conditioned or group-blind) on one new family-disjoint partition."""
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
import gcre_partition_data as pdata
import gcre_source_experiment as experiment

ROOT = Path(__file__).resolve().parents[1]
run = experiment.run
PROTOCOL = 'docs/GCRE_PARTITIONS_2026-11-15/PROTOCOL.md'
SOURCES = ['setup/gcre_partition_experiment.py', 'setup/gcre_partition_data.py',
           'setup/gcre_source_experiment.py', 'code/gcre_source_control.py', 'code/gcre_refresh_families.py',
           'setup/learned_fusion_experiment.py', 'setup/masked_ranking_screen.py', 'setup/indic_completion.py',
           'code/linear_bases.py', 'code/masked_set_ranker.py', 'code/learned_recipe_fusion.py', PROTOCOL]


def configure(arm: str, learned: Path, seed: int) -> None:
    """Reuse the source-study arm definitions; replace only the split and its seed."""
    experiment.configure(arm, learned)
    run.SEED = int(seed)
    run.prepare = lambda: pdata.prepare(int(seed))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--arm', choices=['conditioned', 'blind'], required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    if args.seed not in pdata.SEEDS:
        raise SystemExit('Seed is not in the frozen list')
    if not (ROOT / PROTOCOL).is_file():
        raise SystemExit('Frozen protocol required before fitting')
    if args.out.exists():
        raise SystemExit('Refusing overwrite')
    args.out.mkdir(parents=True)
    sha = run.screen.base.sha
    receipt = dict(status='preflight', arm=args.arm, seed=args.seed,
                   source_hashes={p: sha(ROOT / p) for p in SOURCES},
                   environment=dict(executable=sys.executable, python=sys.version, platform=platform.platform(),
                                    numpy=np.__version__, torch=torch.__version__, sklearn=sklearn.__version__,
                                    pyarrow=pyarrow.__version__,
                                    gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, threads=4))
    started = time.perf_counter()
    save = lambda: run.save(args.out / 'receipt.json', receipt)
    save()
    try:
        prepared = pdata.prepare(args.seed)
        receipt['inner_support'] = experiment.check_inner_support(prepared)
        receipt['input_hashes'] = prepared[-1]['input_sha256']
        run.save(args.out / 'preflight.json', prepared[-1])
        receipt['status'] = 'running'; save()
        configure(args.arm, args.out / 'learned', args.seed)
        run.main()
        for rel, h in receipt['source_hashes'].items():
            if sha(ROOT / rel) != h:
                raise ValueError('Source changed: ' + rel)
        for p, h in receipt['input_hashes'].items():
            if sha(p) != h:
                raise ValueError('Input changed: ' + p)
        receipt['status'] = 'complete'
    except BaseException as exc:
        receipt.update(status='failed', error=repr(exc)); raise
    finally:
        receipt['seconds'] = time.perf_counter() - started; save()


if __name__ == '__main__':
    main()
