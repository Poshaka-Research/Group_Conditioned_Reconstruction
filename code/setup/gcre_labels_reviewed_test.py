"""Reviewed declared labels (dataset release 0.16.1): the test (docs/GCRE_LABELS_REVIEWED_2026-11-18/PROTOCOL.md). Exploratory; scored once.

Reuses the scoring function of the held-out sites test unchanged, with its query seed replaced and its confirmatory branch switched off."""
from __future__ import annotations
import argparse
import json
import time
import numpy as np
import pyarrow.parquet as pq
import torch
import gcre_indian_sites_test as st

base = st.base; ROOT = st.ROOT; O = st.O; la = st.la; nd = st.nd; pdata = st.pdata
D = 'docs/GCRE_LABELS_REVIEWED_2026-11-18/'
SOURCES = ['setup/gcre_labels_reviewed_test.py', 'setup/gcre_labels_reviewed_build.py', 'setup/gcre_indian_sites_test.py', 'setup/gcre_dlae_followup.py', 'setup/gcre_linear_upgrades.py',
           'setup/gcre_linear_axis.py', 'setup/gcre_set_extensions.py', 'setup/gcre_confirm_culinarydb.py', 'code/set_transformer_baseline.py', D + 'PROTOCOL.md']
COHORT = O / 'gcre_labels_reviewed_20261118/cohort.parquet'; COHORT_SHA = 'c3e6bcde5e6301323cf1fd1b4f2641f1f39fb18a01cc9ce7cce67d6c176353d7'
OUT = O / 'gcre_labels_reviewed_20261118/test'
QUERY_SEED = 12093092
REPORT = ('C1_Fnew_minus_Fblind', 'K1_Fnew_minus_Fctrl', 'Lcond_minus_Lblind', 'SETcond_minus_SETblind')


def verify():
    dest = OUT / 'verification.json'
    if dest.exists():
        raise SystemExit('Refusing overwrite')
    n = 0; rc = json.loads((OUT / 'receipt.json').read_text()); assert rc['status'] == 'complete'
    for rel, h in rc['source_hashes'].items():
        assert base.sha(ROOT / rel) == h, rel; n += 1
    assert base.sha(COHORT) == COHORT_SHA; n += 1
    for s in pdata.SEEDS:
        r = json.loads((OUT / f's{s}/results.json').read_text()); assert r['confirmatory'] is False; n += 1
        with np.load(OUT / f's{s}/arrays.npz') as z:
            a = {k: z[k] for k in z.files}
        with np.load(OUT / f's{s}/scores.npz') as z:
            for k in ('F_new', 'F_ctrl', 'F_blind'):
                assert np.allclose(nd(z[k].astype(np.float64), z['query'], z['target']), a[k], atol=1e-6), (s, k); n += 1
        scored = [base.GROUPS.index(l) for l in r['scored_labels']]; remap = np.array([scored.index(k) for k in a['group']]); Gn = len(scored)
        for k, v in r['macro'].items():
            assert abs(la.macro_g(a[k], remap, Gn) - v) < 1e-12; n += 1
        for name, (u, v) in st.PAIRS.items():
            ref = r['contrasts'][name]; rep = la.boot(a[u] - a[v], remap, a['family'], Gn, draws=2000)
            assert abs(rep['delta'] - ref['delta']) < 1e-12 and np.allclose(rep['ci99'], ref['ci99'], atol=1e-12); n += 1
    dest.write_text(json.dumps(dict(status='passed', checks=n, scope='source and cohort hashes; fused scores re-scored; macros and intervals replayed from saved per-query arrays; '
                                    'models not refitted or reloaded'), indent=2)); print('verification passed', n)


def main():
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument('--verify', action='store_true'); a = ap.parse_args()
    if a.verify:
        return verify()
    for p in SOURCES:
        if not (ROOT / p).is_file():
            raise SystemExit('Missing ' + p)
    if OUT.exists():
        raise SystemExit('Refusing overwrite')
    assert base.sha(COHORT) == COHORT_SHA; cohort = pq.read_table(COHORT).to_pylist()
    st.QUERY_SEED = QUERY_SEED; st.CONFIRM = None            # exploratory: no tested contrast, no gate
    OUT.mkdir(parents=True); torch.set_num_threads(8); t0 = time.time(); summ = {}
    for s in pdata.SEEDS:
        out = OUT / f's{s}'; out.mkdir(); r = st.one(s, cohort, out); assert r['confirmatory'] is False and 'gates' not in r
        (out / 'results.json').write_text(json.dumps(r, indent=2)); summ[str(s)] = dict(n_scored=r['n_scored'], scored_labels=r['scored_labels'], macro={k: r['macro'][k] for k in ('F_new', 'F_ctrl', 'F_blind')},
                                                                                       contrasts={k: {x: r['contrasts'][k][x] for x in ('delta', 'ci99', 'by_label')} for k in REPORT})
        print(s, r['n_scored'], {k: round(v, 4) for k, v in summ[str(s)]['macro'].items()}, {k: (round(v['delta'], 4), [round(x, 4) for x in v['ci99']]) for k, v in summ[str(s)]['contrasts'].items()}, flush=True)
    (OUT / 'summary.json').write_text(json.dumps(summ, indent=2))
    (OUT / 'receipt.json').write_text(json.dumps(dict(status='complete', seconds=time.time() - t0, query_seed=QUERY_SEED, cohort_sha256=COHORT_SHA,
                                                      source_hashes={p: base.sha(ROOT / p) for p in SOURCES}), indent=2))


if __name__ == '__main__':
    main()
