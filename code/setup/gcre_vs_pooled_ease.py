"""Paired difference: complete GCRE minus pooled EASE, on the five IndicRecipeNutri partitions (exploratory; saved per-query arrays, no model is refitted or re-scored).

Fixed before running (18 November 2026): metric group-macro NDCG@20; pairing on identical queries (family and group arrays must match exactly between the two sources);
99% family-bootstrap interval, 2,000 draws, seed 12093029, by setup/gcre_linear_axis.py::boot, as for every other partition contrast in the paper. One contrast, reported for every partition.
Sources: output/gcre_svdae_20261115/s<seed>_arrays.npz key 'pooled_ease|ndcg@20' (Table 1 row "Pooled EASE");
         output/gcre_more_baselines_20261116/seed<seed>_arrays.npz key 'gcre' (complete GCRE, the reranker output).
Refuses to overwrite.
"""
from __future__ import annotations
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'setup')); sys.path.insert(0, str(ROOT / 'code'))
import gcre_linear_axis as la  # noqa: E402

SEEDS = [12093021, 12093022, 12093023, 12093024, 12093025]; OUT = ROOT / 'output/gcre_vs_pooled_ease_20261118'
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    if OUT.exists():
        raise SystemExit('Refusing overwrite: ' + str(OUT))
    per, inputs = {}, {}
    for s in SEEDS:
        pa = ROOT / f'output/gcre_svdae_20261115/s{s}_arrays.npz'; pb = ROOT / f'output/gcre_more_baselines_20261116/seed{s}_arrays.npz'; a = np.load(pa); b = np.load(pb)
        assert (a['family'] == b['family']).all() and (a['group'] == b['group']).all(), 'query sets differ'
        g = a['group']; G = int(g.max()) + 1; assert G == 10
        ease, gcre = a['pooled_ease|ndcg@20'], b['gcre']; r = la.boot(gcre - ease, g, a['family'], G)
        r.update(n=int(len(g)), macro_gcre=la.macro_g(gcre, g, G), macro_pooled_ease=la.macro_g(ease, g, G), by_group=[float((gcre - ease)[g == k].mean()) for k in range(G)])
        per[str(s)] = r; inputs[str(pa.relative_to(ROOT)).replace('\\', '/')] = sha(pa); inputs[str(pb.relative_to(ROOT)).replace('\\', '/')] = sha(pb)
    d = [per[str(s)]['delta'] for s in SEEDS]
    summ = dict(status='exploratory', contrast='complete_gcre_minus_pooled_ease', mean=float(np.mean(d)), min=float(min(d)), max=float(max(d)),
                intervals_above_zero=int(sum(per[str(s)]['ci99'][0] > 0 for s in SEEDS)), groups_positive_on_every_partition=int(sum(all(per[str(s)]['by_group'][k] > 0 for s in SEEDS) for k in range(10))),
                mean_macro_gcre=float(np.mean([per[str(s)]['macro_gcre'] for s in SEEDS])), mean_macro_pooled_ease=float(np.mean([per[str(s)]['macro_pooled_ease'] for s in SEEDS])),
                per_seed=per, input_sha256=inputs, script_sha256=sha(Path(__file__)))
    OUT.mkdir(parents=True); (OUT / 'summary.json').write_text(json.dumps(summ, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in summ.items() if k not in ('per_seed', 'input_sha256')}, indent=1)); print({s: (round(per[s]['delta'], 4), [round(x, 4) for x in per[s]['ci99']]) for s in per})


if __name__ == '__main__':
    main()
