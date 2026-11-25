"""Make the pooled EASE baseline the same in Table 1 and Table 3, and fill Recall@20 for GCRE-E. Saved arrays only; no model is refitted or re-scored.

Why. Table 1 took pooled EASE from setup/gcre_svdae_baseline.py, whose ridge grid ends at 500 (setup/indic_completion.py::LAMS) and binds at that edge on four of five partitions.
Table 3 took it from setup/gcre_linear_axis.py, whose grid extends to 5000, on the same queries (family and group arrays identical). The wider-grid fit is the better-tuned baseline,
so it is used for both tables, and every contrast against pooled EASE is recomputed against it. This lowers the reported margin of GCRE over pooled EASE.

Fixed before running (19 November 2026): metric group-macro NDCG@20 and Recall@20 by setup/indic_completion.py::metrics; pairing on identical queries; 99% family-bootstrap intervals,
2,000 draws, seed 12093029, setup/gcre_linear_axis.py::boot. Exploratory (inspected partitions). Supersedes output/gcre_vs_pooled_ease_20261118. Refuses to overwrite.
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
import indic_completion as base  # noqa: E402

SEEDS = [12093021, 12093022, 12093023, 12093024, 12093025]; OUT = ROOT / 'output/gcre_table1_alignment_20261119'; G = 10
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    if OUT.exists():
        raise SystemExit('Refusing overwrite: ' + str(OUT))
    per, inputs = {}, {}

    def load(rel):
        p = ROOT / rel; inputs[rel] = sha(p); return np.load(p)
    for s in SEEDS:
        ax = load(f'output/gcre_axis_external_20261115/cuisine10/seed{s}_arrays.npz'); axs = load(f'output/gcre_axis_external_20261115/cuisine10/seed{s}_scores.npz')
        mb = load(f'output/gcre_more_baselines_20261116/seed{s}_arrays.npz'); old = load(f'output/gcre_svdae_20261115/s{s}_arrays.npz'); g2 = load(f'output/gcre2_partitions_20261116/seed{s}_scores.npz')
        bl = load(f'output/gcre_partitions_20261115/s{s}/blind/learned/test_arrays.npz')
        fam, g = ax['family'], ax['group']
        for z in (mb, old, bl):
            assert (z['family'] == fam).all() and (z['group'] == g).all(), 'query sets differ'
        q, t = axs['query'], axs['target']; assert np.array_equal(q, g2['query'].astype(q.dtype)) and np.array_equal(t, g2['target'].astype(t.dtype)), 'queries of the two score files differ'
        m_e = base.metrics(axs['blind_pooled'].astype(np.float64), q, t); m_2 = base.metrics(g2['gcre2'].astype(np.float64), q, t)
        ease = ax['blind_pooled|ndcg@20']; assert np.allclose(m_e['ndcg@20'], ease, atol=1e-9) or abs(la.macro_g(m_e['ndcg@20'], g, G) - la.macro_g(ease, g, G)) < 5e-5, 'saved scores do not reproduce saved NDCG'
        want2 = json.loads((ROOT / f'output/gcre2_partitions_20261116/seed{s}.json').read_text())['fractions']['0.5']['macro']['gcre2']
        assert abs(la.macro_g(m_2['ndcg@20'], g, G) - want2) < 5e-5, ('GCRE-E scores do not reproduce its NDCG', la.macro_g(m_2['ndcg@20'], g, G), want2)
        gcre = mb['gcre']; c = lambda d: la.boot(d, g, fam, G)
        per[str(s)] = dict(n=int(len(g)), pooled_ease_ndcg20=la.macro_g(ease, g, G), pooled_ease_recall20=la.macro_g(m_e['recall@20'], g, G), pooled_ease_ndcg20_old_grid=la.macro_g(old['pooled_ease|ndcg@20'], g, G),
                           gcre_ndcg20=la.macro_g(gcre, g, G), gcre_e_ndcg20=la.macro_g(m_2['ndcg@20'], g, G), gcre_e_recall20=la.macro_g(m_2['recall@20'], g, G),
                           gcre_minus_pooled_ease=c(gcre - ease), gcre_e_minus_pooled_ease=c(m_2['ndcg@20'] - ease), blind_constant_minus_pooled_ease=c(bl['constant|ndcg@20'] - ease),
                           gcre_minus_pooled_ease_by_group=[float((gcre - ease)[g == k].mean()) for k in range(G)])
    mean = lambda k: float(np.mean([per[str(s)][k] for s in SEEDS])); rng = lambda k: [float(min(per[str(s)][k] for s in SEEDS)), float(max(per[str(s)][k] for s in SEEDS))]

    def contrast(k):
        d = [per[str(s)][k]['delta'] for s in SEEDS]; return dict(mean=float(np.mean(d)), min=float(min(d)), max=float(max(d)), intervals_above_zero=int(sum(per[str(s)][k]['ci99'][0] > 0 for s in SEEDS)))
    summ = dict(status='exploratory', pooled_ease=dict(ndcg20_mean=mean('pooled_ease_ndcg20'), ndcg20_range=rng('pooled_ease_ndcg20'), recall20_mean=mean('pooled_ease_recall20'), old_grid_ndcg20_mean=mean('pooled_ease_ndcg20_old_grid')),
                gcre_e=dict(ndcg20_mean=mean('gcre_e_ndcg20'), ndcg20_range=rng('gcre_e_ndcg20'), recall20_mean=mean('gcre_e_recall20')), gcre_ndcg20_mean=mean('gcre_ndcg20'),
                contrasts={k: contrast(k) for k in ('gcre_minus_pooled_ease', 'gcre_e_minus_pooled_ease', 'blind_constant_minus_pooled_ease')},
                cuisines_positive_on_every_partition=int(sum(all(per[str(s)]['gcre_minus_pooled_ease_by_group'][k] > 0 for s in SEEDS) for k in range(G))),
                per_seed=per, input_sha256=inputs, script_sha256=sha(Path(__file__)))
    OUT.mkdir(parents=True); (OUT / 'summary.json').write_text(json.dumps(summ, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in summ.items() if k not in ('per_seed', 'input_sha256')}, indent=1))


if __name__ == '__main__':
    main()
