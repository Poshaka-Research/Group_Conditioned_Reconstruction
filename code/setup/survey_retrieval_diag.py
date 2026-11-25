"""NHANES retrieval ceiling (plan task W6-T05): Recall@k of the saved conditioned constant-fusion ordering. No fitting."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import torch
import survey_gcre_controls as sc

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'docs/GCRE_SURVEY_CONTROLS_2026-11-15/retrieval_ceiling.json'
sg = sc.sg; ps = sc.ps; DEV = sc.DEV
KS = (20, 100, 200, 500, 1000)


def linear_matrices(x, g, G, sel):
    tx = torch.as_tensor(x, dtype=torch.float64, device=DEV)
    pool = ps.ease_B(tx, sel['pooled_lambda']); out = []
    for j in range(G):
        mu = sel['groups'][j]['selected_mu']
        if mu is None:
            out.append(pool.float().cpu().numpy()); continue
        xg = tx[torch.from_numpy(g == j).to(DEV)]
        B = sg.row_space_shrunk(xg, pool, sel['pooled_lambda'], mu) if len(xg) < xg.shape[1] else ps.rc._shrunk_B_dev(xg, pool, sel['pooled_lambda'], mu)
        out.append(B.float().cpu().numpy())
    return out


def main():
    if OUT.exists():
        raise SystemExit('Refusing overwrite')
    torch.set_num_threads(4); res = {}
    for d in sorted((sc.OUT / 'nhanes').glob('s*')):
        path = d / 'conditioned'
        if json.loads((path / 'receipt.json').read_text())['status'] != 'complete':
            continue
        seed = int(d.name[1:]); x, g, val, test, meta = sc.load_data('nhanes', seed); G = len(meta['groups'])
        mats = linear_matrices(x, g, G, json.loads((path / 'full_linear.json').read_text()))
        models = {}
        for arm in ('bias', 'conditioned'):
            models[arm] = []
            for init in (901, 902):
                m = sg.MaskedSetRanker(x.shape[1], G, arm).to(DEV)
                with np.load(path / f'full_{arm}_{init}.npz') as z:
                    m.load_state_dict({k: torch.from_numpy(z[k].copy()) for k in z.files})
                models[arm].append(m)
        tid = np.flatnonzero(test.sum(1) > 0)
        packs, raw = sc.make_packs('conditioned', (mats, models), x, g, np.arange(len(x)), x[tid], g[tid], G)
        sel = json.loads((path / 'selection.json').read_text())
        fused = packs['conditioned']['rr'] @ np.array(sel['constant']['selected']['weights'])
        em = sg.Metric(x[tid], test[tid], g[tid], G)
        with np.load(path / 'test_arrays.npz') as z:
            assert np.allclose(em.values(fused)['ndcg@20'], z['constant|ndcg@20'], atol=1e-6), 'reconstruction does not reproduce the saved constant-fusion array'
        s = np.where(x[tid] > 0, -np.inf, fused); order = np.argsort(-s, axis=1, kind='stable')
        t = test[tid]; tot = t.sum(1); gg = g[tid]
        rec = {}
        for k in KS:
            hit = np.take_along_axis(t, order[:, :k], axis=1).sum(1) / tot
            rec[str(k)] = float(np.mean([hit[gg == j].mean() for j in range(G)]))
        res[seed] = dict(recall_at_k=rec, mean_held_out_items=float(tot.mean()), catalogue=int(x.shape[1]))
        print(seed, {k: round(v, 4) for k, v in rec.items()}, flush=True)
    summ = {k: float(np.mean([r['recall_at_k'][k] for r in res.values()])) for k in map(str, KS)}
    OUT.write_text(json.dumps(dict(per_split=res, mean_recall_at_k=summ, note='conditioned constant-fusion ordering; group-macro Recall@k; saved models, linear expert rebuilt from saved selections and checked against the saved constant-fusion NDCG array'), indent=1))
    print('MEAN', {k: round(v, 4) for k, v in summ.items()})


if __name__ == '__main__':
    main()
