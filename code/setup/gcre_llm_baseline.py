"""LLM reranking baseline with and without the cuisine (docs/GCRE_LLM_BASELINE_2026-11-16/PROTOCOL.md). Local Ollama only."""
from __future__ import annotations
import hashlib
import json
import time
import urllib.request
from pathlib import Path
import numpy as np
import torch
import gcre_partition_data as pdata
import learned_fusion_experiment as run
import gcre_linear_axis as la

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = 'docs/GCRE_LLM_BASELINE_2026-11-16/PROTOCOL.md'
OUT = ROOT / 'output/gcre_llm_baseline_20261116'
base = run.screen.base; SEED = 12093021; MODEL = 'qwen3:14b'
LAMS = [1, 5, 15, 50, 150, 500, 1500]
BODY = ('Which ingredients from the numbered candidate list below are most likely to also be in this recipe? '
        'Return the 20 most likely candidate numbers, most likely first, as JSON {"ranking": [n1, n2, ...]}.\nCandidates:\n')
display = lambda i: i.split('::', 1)[1].replace('_', ' ').replace('-', ' ')


def ask(prompt):
    body = json.dumps(dict(model=MODEL, messages=[{'role': 'user', 'content': prompt}], stream=False, think=False, format='json',
                           options=dict(temperature=0, seed=12093061, num_ctx=8192))).encode()
    req = urllib.request.Request('http://localhost:11434/api/chat', data=body, headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())['message']['content']


def parse(reply, n):
    try:
        v = json.loads(reply).get('ranking', [])
    except Exception:
        return []
    out = []
    for e in v if isinstance(v, list) else []:
        try:
            k = int(e)
        except Exception:
            continue
        if 1 <= k <= n and k not in out:
            out.append(k)
    return out[:20]


def main():
    if not (ROOT / PROTOCOL).is_file():
        raise SystemExit('Frozen protocol required')
    OUT.mkdir(parents=True, exist_ok=True)
    x, g, fam, parts, vocab, audit = pdata.prepare(SEED); train, val, test = parts
    vq, vt = base.queries(x[val], SEED + 1000); tq, tt = base.queries(x[test], SEED + 2000)
    xt = torch.as_tensor(x[train], dtype=torch.float64)
    best = -np.inf
    for lam in LAMS:
        B = base.ease_B(xt.clone(), lam).numpy(); v = base.macro(base.metrics(vq @ B, vq, vt)['ndcg@20'], g[val])
        if v > best:
            best = v; pool = B; lam_sel = lam
    rng = np.random.default_rng(12093061); gt = g[test]
    sample = np.sort(np.concatenate([rng.choice(np.flatnonzero(gt == k), size=50, replace=False) for k in range(10)]))
    q, t = tq[sample], tt[sample]; gs = gt[sample]; fs = fam[test][sample]
    ease = q @ pool; ease_masked = np.where(q > 0, -np.inf, ease)
    cand = np.argsort(-ease_masked, axis=1, kind='stable')[:, :100]
    names = [display(v) for v in vocab]
    calls = OUT / 'calls.jsonl'; done = {}
    if calls.exists():
        for line in calls.read_text(encoding='utf-8').splitlines():
            r = json.loads(line); done[r['key']] = r
    receipt = dict(status='running', model=MODEL, pooled_lambda=lam_sel, sample_size=int(len(sample)), protocol_sha256=base.sha(ROOT / PROTOCOL),
                   script_sha256=base.sha(Path(__file__)))
    (OUT / 'receipt.json').write_text(json.dumps(receipt, indent=2))
    t0 = time.perf_counter()
    with calls.open('a', encoding='utf-8') as fh:
        for i in range(len(sample)):
            alpha = sorted(cand[i], key=lambda j: names[j])
            obs = ', '.join(sorted(names[j] for j in np.flatnonzero(q[i])))
            lst = '\n'.join(f'{k + 1}. {names[j]}' for k, j in enumerate(alpha))
            for arm in ('none', 'cuisine'):
                key = f'{int(sample[i])}|{arm}'
                if key in done:
                    continue
                head = 'A recipe contains these ingredients: ' if arm == 'none' else f'A {base.GROUPS[gs[i]]} recipe (a regional cuisine of India) contains these ingredients: '
                prompt = head + obs + '.\n' + BODY + lst
                reply = ask(prompt)
                rec = dict(key=key, arm=arm, test_index=int(sample[i]), prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(), prompt=prompt, reply=reply,
                           candidates_alpha=[int(j) for j in alpha])
                fh.write(json.dumps(rec) + '\n'); fh.flush(); done[key] = rec
            if i % 25 == 0:
                print(i, 'queries', round(time.perf_counter() - t0), 's', flush=True)
    nd = {}; fill = {}
    for arm in ('none', 'cuisine'):
        sc = np.full(q.shape, -np.inf); fills = []
        for i in range(len(sample)):
            r = done[f'{int(sample[i])}|{arm}']; alpha = r['candidates_alpha']
            picked = [alpha[k - 1] for k in parse(r['reply'], len(alpha))]; fills.append(20 - len(picked))
            rest = [j for j in cand[i] if j not in picked]
            for pos, j in enumerate(picked + rest):
                sc[i, j] = 1000 - pos
        nd[arm] = base.metrics(sc, q, t)['ndcg@20']; fill[arm] = float(np.mean(fills) / 20)
    nd['ease'] = base.metrics(ease, q, t)['ndcg@20']
    with np.load(ROOT / f'output/gcre_partitions_20261115/s{SEED}/conditioned/learned/test_arrays.npz') as z:
        assert np.array_equal(z['group'], gt)
        nd['gcre'] = z['reranker|ndcg@20'][sample]
    recall100 = float(np.mean(np.take_along_axis(t, cand, 1).sum(1) / t.sum(1)))
    c = {'primary_cuisine_minus_none': la.boot(nd['cuisine'] - nd['none'], gs, fs, 10), 'none_minus_ease': la.boot(nd['none'] - nd['ease'], gs, fs, 10),
         'gcre_minus_cuisine': la.boot(nd['gcre'] - nd['cuisine'], gs, fs, 10), 'cuisine_minus_ease': la.boot(nd['cuisine'] - nd['ease'], gs, fs, 10)}
    res = dict(macro={k: la.macro_g(v, gs, 10) for k, v in nd.items()}, contrasts=c, fill_rate=fill, ease_candidate_recall100=recall100,
               by_cuisine_primary={base.GROUPS[k]: float((nd['cuisine'] - nd['none'])[gs == k].mean()) for k in range(10)},
               calls_sha256=base.sha(calls), seconds=time.perf_counter() - t0)
    np.savez_compressed(OUT / 'arrays.npz', group=gs, family=fs, sample=sample, **nd)
    (OUT / 'results.json').write_text(json.dumps(res, indent=2))
    receipt['status'] = 'complete'; (OUT / 'receipt.json').write_text(json.dumps(receipt, indent=2))
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
