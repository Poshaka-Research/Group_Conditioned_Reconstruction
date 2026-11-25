"""Verify repeated stochastic source fits through a fresh-process adapter; no refitting."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
import gcre_source_repeat as repeat
import gcre_source_experiment as original_experiment
import gcre_source_verify as source_verify

ROOT=Path(__file__).resolve().parents[1]

def main() -> None:
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--study',choices=['repeat','additional'],required=True)
    ap.add_argument('--arm',choices=['conditioned','blind'],required=True)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args(); out=args.out.resolve(); destination=out/'followup_verification.json'
    if destination.exists(): raise SystemExit('Refusing followup verification overwrite')
    read=lambda p:json.loads(p.read_text(encoding='utf-8')); sha=repeat.run.screen.base.sha; checks=[]
    def check(name,condition):
        if not condition: raise AssertionError(name)
        checks.append(name)
    receipt=read(out/'receipt.json')
    check('parent complete',receipt['status']=='complete')
    check('arm',receipt['arm']==args.arm)
    expected_ids=[1901,1902] if args.study=='repeat' else [901,902]
    slot_map={'901':expected_ids[0],'902':expected_ids[1]}
    check('declared initialization IDs',receipt['neural_initialization_ids']==expected_ids)
    if args.study=='repeat': check('declared checkpoint slots',receipt['checkpoint_slot_mapping']==slot_map)
    else: check('additional study receipt',receipt['study']=='additional-source-panel')
    learned=out/'learned'
    files=list(learned.glob('*_bias_*.json'))+list(learned.glob('*_conditioned_*.json'))
    check('sixteen repeat fits',len(files)==16)
    for path in files:
        record=read(path); slot=path.stem.rsplit('_',1)[1]
        check(path.stem+' actual init',record['init']==slot_map[slot])
    # The repeated runner preserves checkpoint slot filenames, while recording
    # the new actual RNG IDs in each fit JSON. Prediction loading is seed-agnostic.
    # Use a proxy rather than mutate original_experiment.configure (which the
    # repeat adapter calls internally); this avoids recursive monkey-patching.
    sys.argv=[sys.argv[0],'--arm',args.arm,'--out',str(out)]
    if args.study=='repeat':
        source_verify.experiment=SimpleNamespace(run=repeat.run,configure=repeat.configure,
                          check_inner_support=original_experiment.check_inner_support)
        source_verify.main()
    else:
        import gcre_additional_verify
        gcre_additional_verify.main()
    verification=read(out/'source_verification.json')
    check('source verifier passed',verification['status']=='passed')
    if args.study=='repeat':
        original=ROOT/'output/gcre_source_20261029'/args.arm
        check('same original preflight',read(out/'preflight.json')==read(original/'preflight.json'))
        with np.load(original/'learned/split_manifest.npz',allow_pickle=False) as z: before=dict(z)
        with np.load(learned/'split_manifest.npz',allow_pickle=False) as z: after=dict(z)
        check('same manifest keys',set(before)==set(after))
        for key in before: check('same split/OOF '+key,np.array_equal(before[key],after[key]))
    record={'status':'passed','study':args.study,'arm':args.arm,'check_count':len(checks),'checks':checks,
            'source_checks':verification['check_count'],'original_score_replay_checks':verification['original_check_count'],
            'source_verification_sha256':sha(out/'source_verification.json'),
            'verifier_sha256':sha(Path(__file__).resolve()),
            'scope':('New stochastic training realization: initial weights and training RNG/masks vary together; saved-model replay, not independent refit' if args.study=='repeat' else 'New fixed publisher panel: saved-model/lineage replay, not independent refit'),
            'limits':'Few fixed fits/publishers do not estimate population refit/source uncertainty; original advancement decisions ignored'}
    destination.write_text(json.dumps(record,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({'status':'passed','checks':len(checks),'arm':args.arm}))

if __name__=='__main__': main()
