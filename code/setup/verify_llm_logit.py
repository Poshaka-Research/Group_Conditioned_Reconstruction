"""Replay verifier for the LLM logit study: rebuilds every array from scores.jsonl with a second metric, re-selects the fusion
weight, replays intervals. CPU; the language model is not called."""
from __future__ import annotations
import json
import numpy as np
import torch
import gcre_partition_data as pdata
import learned_fusion_experiment as run
import gcre_linear_axis as la
from gcre_ridge_standardised import ndcg20

ROOT = la.ROOT; O = ROOT / 'output'; OUT = O / 'gcre_llm_logit_20261117'; base = run.screen.base; SEED = 12093021


def rrank(s, q):
    """Reciprocal rank with observed items last; written independently of gcre_confirm_culinarydb.rr."""
    s = np.where(q > 0, -np.inf, s); order = np.argsort(-s, axis=1, kind='stable'); r = np.empty_like(order); n = s.shape[1]
    np.put_along_axis(r, order, np.broadcast_to(np.arange(1, n + 1), s.shape), 1); return 1.0 / (60 + r)


def main():
    dest = OUT / 'verification.json'
    if dest.exists():
        raise SystemExit('Refusing overwrite')
    n = 0; fail = []
    def c(name, ok):
        nonlocal n; n += 1
        if not ok:
            fail.append(name)
    rc = json.loads((OUT / 'receipt.json').read_text()); r = json.loads((OUT / 'results.json').read_text())
    c('receipt', rc['status'] == 'complete'); c('scores hash', base.sha(OUT / 'scores.jsonl') == rc['scores_sha256'])
    c('protocol hash', base.sha(ROOT / 'docs/GCRE_LLM_LOGIT_2026-11-17/PROTOCOL.md') == rc['protocol_sha256']); c('script hash', base.sha(ROOT / 'setup/gcre_llm_logit.py') == rc['script_sha256'])
    x, g, fam, parts, vocab, audit = pdata.prepare(SEED); train, val, test = parts
    vq, vt = base.queries(x[val], SEED + 1000); tq, tt = base.queries(x[test], SEED + 2000)
    lam = json.loads((O / 'gcre_llm_baseline_20261116/receipt.json').read_text())['pooled_lambda']
    B = base.ease_B(torch.as_tensor(x[train], dtype=torch.float64), lam).numpy()
    with np.load(OUT / 'arrays.npz') as z:
        a = {k: z[k] for k in z.files}
    with np.load(O / 'gcre_llm_baseline_20261116/arrays.npz') as z:
        c('same sample as generative baseline', np.array_equal(z['sample'], a['sample'])); c('generative array', np.array_equal(z['cuisine'], a['generative_cuisine'])); c('gcre array', np.array_equal(z['gcre'], a['gcre']))
    sc = {}
    for line in (OUT / 'scores.jsonl').read_text(encoding='utf-8').splitlines():
        rec = json.loads(line); sc[rec['key']] = rec
    c('1200 score records', len(sc) == 1200)
    sample = a['sample']; q, t = tq[sample], tt[sample]; ease = q @ B; gs = g[test][sample]; fs = fam[test][sample]
    c('groups', np.array_equal(gs, a['group'])); c('50 per cuisine', all((gs == k).sum() == 50 for k in range(10)))
    def full(tag, idx, qq, arm, ez):
        s = np.full(qq.shape, -1e9); ok = True; top = np.argsort(-np.where(qq > 0, -np.inf, ez), axis=1, kind='stable')[:, :100]
        for i, ti in enumerate(idx):
            rec = sc[f'{tag}|{int(ti)}|{arm}']; s[i, rec['candidates']] = rec['scores']; ok &= rec['candidates'] == top[i].tolist() and len(rec['scores']) == 100
        return s, ok
    Ln, ok1 = full('test', sample, q, 'none', ease); Lc, ok2 = full('test', sample, q, 'cuisine', ease); c('candidates are the EASE top 100', ok1 and ok2)
    c('logit_none rebuilt', np.allclose(ndcg20(Ln, q, t), a['logit_none'], atol=1e-9)); c('logit_cuisine rebuilt', np.allclose(ndcg20(Lc, q, t), a['logit_cuisine'], atol=1e-9))
    c('ease rebuilt', np.allclose(ndcg20(ease, q, t), a['ease'], atol=1e-9))
    rng = np.random.default_rng(12093062); vs = np.sort(np.concatenate([rng.choice(np.flatnonzero(g[val] == k), size=20, replace=False) for k in range(10)]))
    qv, tv = vq[vs], vt[vs]; gv = g[val][vs]; ev = qv @ B; Lv, ok3 = full('val', vs, qv, 'cuisine', ev); c('validation candidates', ok3)
    mac = lambda v, gg: float(np.mean([v[gg == k].mean() for k in range(10)]))
    curve = {w: mac(ndcg20((1 - w) * rrank(ev, qv) + w * rrank(Lv, qv), qv, tv), gv) for w in (0, .25, .5, .75, 1)}
    for w, v in curve.items():
        c(f'validation curve {w}', abs(v - r['validation_curve'][str(w)]) < 1e-9)
    w = max(curve, key=curve.get); c('fusion weight', w == r['fusion_weight'])
    c('fusion rebuilt', np.allclose(ndcg20((1 - w) * rrank(ease, q) + w * rrank(Lc, q), q, t), a['fusion'], atol=1e-9))
    pairs = dict(L1_logit_cuisine_minus_none=('logit_cuisine', 'logit_none'), L2_fusion_minus_ease=('fusion', 'ease'), L3_logit_minus_generative=('logit_cuisine', 'generative_cuisine'),
                 gcre_minus_fusion=('gcre', 'fusion'), logit_cuisine_minus_ease=('logit_cuisine', 'ease'))
    for name, (u, v) in pairs.items():
        rep = la.boot(a[u] - a[v], gs, fs, 10); ref = r['contrasts'][name]; c(name, abs(rep['delta'] - ref['delta']) < 1e-9 and np.allclose(rep['ci99'], ref['ci99'], atol=1e-9))
    for k, v in r['macro'].items():
        c(f'macro {k}', abs(mac(a[k], gs) - v) < 1e-12)
    extra = dict(share_candidates_positive_none=float((np.concatenate([sc[f'test|{int(ti)}|none']['scores'] for ti in sample]) > 0).mean()),
                 share_candidates_positive_cuisine=float((np.concatenate([sc[f'test|{int(ti)}|cuisine']['scores'] for ti in sample]) > 0).mean()))
    rep = dict(status='passed' if not fail else 'failed', checks=n, failures=fail, descriptive=extra, scope='all arrays rebuilt from the saved logit scores with a second metric and a second rank function; model not called')
    if not fail:
        dest.write_text(json.dumps(rep, indent=2))
    print(rep['status'], n, fail[:8], extra)


if __name__ == '__main__':
    main()
