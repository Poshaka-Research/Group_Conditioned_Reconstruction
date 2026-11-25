"""Inferred-label control (plan task W3): supplied label vs a label predicted from the query."""
from __future__ import annotations
import argparse
import json
import platform
import sys
import time
from pathlib import Path
import joblib
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, confusion_matrix
import learned_fusion_experiment as run
from learned_recipe_fusion import inputs, rerank_scores
from gcre_tuned_base_experiment import load_bases as load_cond
from gcre_common_pool_experiment import panel

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = 'docs/GCRE_INFERRED_LABEL_2026-11-15/PROTOCOL.md'
OWN = ['setup/gcre_inferred_label.py', 'code/learned_recipe_fusion.py', 'setup/gcre_common_pool_experiment.py', PROTOCOL]
base = run.screen.base; sha = base.sha; GROUPS = base.GROUPS


def experts(bases, q, qg):
    matrices, models = bases
    s = [run.ease_predict(matrices, q, qg)]
    s += [np.mean([run.screen.predict(m, q, qg) for m in models[a]], axis=0) for a in ('bias', 'conditioned')]
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument('--panel', required=True); a = ap.parse_args()
    prepare, seed, cpar, bpar, _, vname = panel(a.panel)
    out = ROOT / 'output/gcre_inferred_label_20261115' / a.panel
    if not (ROOT / PROTOCOL).is_file():
        raise SystemExit('Frozen protocol required')
    if out.exists():
        raise SystemExit('Refusing overwrite')
    read = lambda p: json.loads(p.read_text(encoding='utf-8'))
    for par in (cpar, bpar):
        if read(par / vname)['status'] != 'passed':
            raise SystemExit('Parent not verified')
    out.mkdir(parents=True); started = time.perf_counter()
    save = lambda p, o: p.write_text(json.dumps(o, indent=2, allow_nan=False), encoding='utf-8')
    receipt = dict(status='running', panel=a.panel, outer_seed=seed, source_hashes={p: sha(ROOT / p) for p in OWN},
                   parents={'conditioned': sha(cpar / vname), 'blind': sha(bpar / vname)},
                   environment=dict(python=sys.version, platform=platform.platform(), torch=torch.__version__, numpy=np.__version__))
    write = lambda: save(out / 'receipt.json', receipt); write()
    try:
        torch.set_num_threads(2)
        x, g, fam, parts, vocab, audit = prepare(); train, val, test = parts; receipt['input_hashes'] = audit['input_sha256']
        # ---- label classifier on half-masked training rows, C chosen on validation macro-F1
        trq, _ = base.queries(x[train], seed + 3000); vq, vt = base.queries(x[val], seed + 1000); tq, tt = base.queries(x[test], seed + 2000)
        curve = []; best = -1
        for C in (0.01, 0.1, 1, 10):
            clf = LogisticRegression(C=C, max_iter=2000).fit(trq, g[train])
            f1 = f1_score(g[val], clf.predict(vq), average='macro'); curve.append(dict(C=C, val_macro_f1=float(f1)))
            if f1 > best:
                best = f1; chosen = clf; cC = C
        joblib.dump(chosen, out / 'label_classifier.joblib')
        prob = chosen.predict_proba(tq); assert list(chosen.classes_) == list(range(10))
        pred = prob.argmax(1)
        cls = dict(selected_C=cC, curve=curve, test_accuracy=float((pred == g[test]).mean()), test_macro_f1=float(f1_score(g[test], pred, average='macro')),
                   per_cuisine_recall={GROUPS[i]: float((pred[g[test] == i] == i).mean()) for i in range(10)},
                   confusion=confusion_matrix(g[test], pred, labels=list(range(10))).tolist())
        save(out / 'classifier.json', cls); receipt['phase'] = 'classifier frozen; scoring'; write()
        # ---- conditioned models at test time
        cond = load_cond(cpar / 'learned', 'full', x.shape[1])
        sel = read(cpar / 'learned/selections.json')['models']; eta = sel['reranker']['selected']['eta']
        ranker = joblib.load(cpar / 'learned/reranker.joblib')
        with np.load(cpar / 'learned/test_arrays.npz', allow_pickle=False) as z:
            assert np.array_equal(z['family'], fam[test]) and np.array_equal(z['group'], g[test])
            saved_s = z['reranker|ndcg@20'].copy()
        with np.load(bpar / 'learned/test_arrays.npz', allow_pickle=False) as z:
            blind = z['reranker|ndcg@20'].copy()
        nd = lambda sc: base.metrics(sc, tq, tt)['ndcg@20']
        s_scores = rerank_scores(ranker, inputs(experts(cond, tq, g[test]), tq, g[test], x[train], g[train]), eta)
        s_arr = nd(s_scores)
        if not np.allclose(s_arr, saved_s, rtol=0, atol=1e-7):
            raise ValueError('S arm does not reproduce the saved conditioned reranker array')
        plug = nd(rerank_scores(ranker, inputs(experts(cond, tq, pred), tq, pred, x[train], g[train]), eta))
        # soft: probability-weighted expert scores and group features
        per_group = [experts(cond, tq, np.full(len(test), c)) for c in range(10)]
        soft_exp = [sum(prob[:, c][:, None] * per_group[c][k] for c in range(10)) for k in range(3)]
        pk = inputs(soft_exp, tq, pred, x[train], g[train])
        gp = np.stack([np.log1p(x[train][g[train] == c].sum(0)) / np.log1p(max(1, (g[train] == c).sum())) for c in range(10)])
        ids = pk['candidate_ids']
        pk['candidate_features'][:, :, 20] = np.einsum('nc,nck->nk', prob, gp[:, ids].transpose(1, 0, 2))
        pk['candidate_features'][:, :, 21:31] = prob[:, None, :]
        soft = nd(rerank_scores(ranker, pk, eta))
        arrays = dict(family=fam[test], group=g[test], supplied=s_arr, inferred_plug=plug, inferred_soft=soft, blind=blind, predicted=pred)
        np.savez_compressed(out / 'test_arrays.npz', **arrays)
        boot = lambda d: run.bootstrap(d, g[test], fam[test])
        contrasts = {'primary_supplied_minus_plug': boot(s_arr - plug), 'plug_minus_blind': boot(plug - blind),
                     'soft_minus_blind': boot(soft - blind), 'supplied_minus_soft': boot(s_arr - soft), 'supplied_minus_blind': boot(s_arr - blind)}
        m = lambda v: base.macro(v, g[test])
        res = dict(panel=a.panel, scores=dict(supplied=m(s_arr), inferred_plug=m(plug), inferred_soft=m(soft), blind=m(blind)),
                   classifier={k: cls[k] for k in ('selected_C', 'test_accuracy', 'test_macro_f1', 'per_cuisine_recall')},
                   share_of_conditioning_gain_kept_by_plug=float((m(plug) - m(blind)) / (m(s_arr) - m(blind))),
                   share_kept_by_soft=float((m(soft) - m(blind)) / (m(s_arr) - m(blind))),
                   contrasts=contrasts, test_rows=int(len(test)))
        save(out / 'results.json', res)
        for rel, h in receipt['source_hashes'].items():
            assert sha(ROOT / rel) == h
        receipt.update(status='complete', results_sha256=sha(out / 'results.json'), test_arrays_sha256=sha(out / 'test_arrays.npz'))
    except BaseException as exc:
        receipt.update(status='failed', error=repr(exc)); raise
    finally:
        receipt['seconds'] = time.perf_counter() - started; write()
    print(json.dumps(dict(panel=a.panel, scores={k: round(v, 6) for k, v in res['scores'].items()}, acc=round(cls['test_accuracy'], 4),
                          kept_plug=round(res['share_of_conditioning_gain_kept_by_plug'], 3), kept_soft=round(res['share_kept_by_soft'], 3),
                          primary={k: contrasts['primary_supplied_minus_plug'][k] for k in ('delta', 'ci99')})))


if __name__ == '__main__':
    main()
