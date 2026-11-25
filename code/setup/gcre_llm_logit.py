"""LLM as a logit-scored expert (docs/GCRE_LLM_LOGIT_2026-11-17/PROTOCOL.md). Local Hugging Face model only."""
from __future__ import annotations
import json
import time
from pathlib import Path
import numpy as np
import torch
import gcre_partition_data as pdata
import learned_fusion_experiment as run
import gcre_linear_axis as la
from gcre_confirm_culinarydb import rr

ROOT = Path(__file__).resolve().parents[1]; O = ROOT / 'output'
PROTOCOL = 'docs/GCRE_LLM_LOGIT_2026-11-17/PROTOCOL.md'
OUT = O / 'gcre_llm_logit_20261117'
base = run.screen.base; SEED = 12093021; MODEL = 'Qwen/Qwen3-4B-Instruct-2507'
display = lambda i: i.split('::', 1)[1].replace('_', ' ').replace('-', ' ')
nd = lambda s, q, t: base.metrics(s, q, t)['ndcg@20']


class Scorer:
    def __init__(self):
        from transformers import AutoTokenizer, AutoModelForCausalLM
        self.tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, padding_side='left')
        self.model = AutoModelForCausalLM.from_pretrained(MODEL, local_files_only=True, torch_dtype=torch.float16).to('cuda').eval()
        yes = self.tok.encode('Yes', add_special_tokens=False); no = self.tok.encode('No', add_special_tokens=False)
        assert len(yes) == 1 and len(no) == 1, (yes, no); self.yes, self.no = yes[0], no[0]

    def score(self, head, observed, candidates):
        prompts = [self.tok.apply_chat_template([{'role': 'user', 'content': f'{head} contains these ingredients: {observed}. Is "{c}" also an ingredient of this recipe? Answer Yes or No.'}],
                                                tokenize=False, add_generation_prompt=True) for c in candidates]
        out = []
        with torch.no_grad():
            for i in range(0, len(prompts), 50):
                b = self.tok(prompts[i:i + 50], return_tensors='pt', padding=True).to('cuda'); lg = self.model(**b).logits[:, -1, :].float()
                out.append((lg[:, self.yes] - lg[:, self.no]).cpu().numpy())
        return np.concatenate(out)


def run_set(scorer, tag, idx, q, groups, cand, names, arms, cache):
    res = {a: np.zeros(cand.shape) for a in arms}; t0 = time.perf_counter()
    for i in range(len(idx)):
        obs = ', '.join(sorted(names[j] for j in np.flatnonzero(q[i]))); cn = [names[j] for j in cand[i]]
        for a in arms:
            key = f'{tag}|{int(idx[i])}|{a}'
            if key not in cache:
                head = 'A recipe' if a == 'none' else f'A {base.GROUPS[groups[i]]} recipe (a regional cuisine of India)'
                cache[key] = scorer.score(head, obs, cn).tolist()
                with (OUT / 'scores.jsonl').open('a', encoding='utf-8') as fh:
                    fh.write(json.dumps(dict(key=key, candidates=[int(j) for j in cand[i]], scores=cache[key])) + '\n')
            res[a][i] = cache[key]
        if i % 50 == 0:
            print(tag, i, round(time.perf_counter() - t0), 's', flush=True)
    return res


def to_full(shape, cand, vals):
    s = np.full(shape, -1e9); np.put_along_axis(s, cand, vals, 1); return s


def main():
    if not (ROOT / PROTOCOL).is_file():
        raise SystemExit('Frozen protocol required')
    if (OUT / 'results.json').exists():
        raise SystemExit('Refusing overwrite')
    OUT.mkdir(parents=True, exist_ok=True)
    x, g, fam, parts, vocab, audit = pdata.prepare(SEED); train, val, test = parts; names = [display(v) for v in vocab]
    vq, vt = base.queries(x[val], SEED + 1000); tq, tt = base.queries(x[test], SEED + 2000)
    lam = json.loads((O / 'gcre_llm_baseline_20261116/receipt.json').read_text())['pooled_lambda']
    B = base.ease_B(torch.as_tensor(x[train], dtype=torch.float64), lam).numpy()
    with np.load(O / 'gcre_llm_baseline_20261116/arrays.npz') as z:
        sample = z['sample'].copy(); gen_cuisine = z['cuisine'].copy(); gcre = z['gcre'].copy(); ease_saved = z['ease'].copy()
    q, t = tq[sample], tt[sample]; gs = g[test][sample]; fs = fam[test][sample]; ease = q @ B
    assert np.allclose(nd(ease, q, t), ease_saved, atol=1e-9), 'EASE does not reproduce the generative baseline'
    cand = np.argsort(-np.where(q > 0, -np.inf, ease), axis=1, kind='stable')[:, :100]
    rng = np.random.default_rng(12093062); vs = np.sort(np.concatenate([rng.choice(np.flatnonzero(g[val] == k), size=20, replace=False) for k in range(10)]))
    qv, tv = vq[vs], vt[vs]; gvs = g[val][vs]; ease_v = qv @ B; cand_v = np.argsort(-np.where(qv > 0, -np.inf, ease_v), axis=1, kind='stable')[:, :100]
    cache = {}
    if (OUT / 'scores.jsonl').exists():
        for line in (OUT / 'scores.jsonl').read_text(encoding='utf-8').splitlines():
            r = json.loads(line); cache[r['key']] = r['scores']
    rc = dict(status='running', model=MODEL, test_queries=int(len(sample)), validation_queries=int(len(vs)), protocol_sha256=base.sha(ROOT / PROTOCOL), script_sha256=base.sha(Path(__file__)))
    (OUT / 'receipt.json').write_text(json.dumps(rc, indent=2)); t0 = time.perf_counter(); scorer = Scorer()
    val_s = run_set(scorer, 'val', vs, qv, gvs, cand_v, names, ['cuisine'], cache); test_s = run_set(scorer, 'test', sample, q, gs, cand, names, ['none', 'cuisine'], cache)
    Lv = to_full(qv.shape, cand_v, val_s['cuisine']); mval = lambda sc: base.macro(nd(sc, qv, tv), gvs)
    curve = {w: mval((1 - w) * rr(ease_v, qv) + w * rr(Lv, qv)) for w in (0, .25, .5, .75, 1)}; w = max(curve, key=curve.get)
    L = {a: to_full(q.shape, cand, test_s[a]) for a in ('none', 'cuisine')}
    met = dict(logit_none=nd(L['none'], q, t), logit_cuisine=nd(L['cuisine'], q, t), ease=nd(ease, q, t), fusion=nd((1 - w) * rr(ease, q) + w * rr(L['cuisine'], q), q, t),
               generative_cuisine=gen_cuisine, gcre=gcre)
    b = lambda d_: la.boot(d_, gs, fs, 10)
    c = dict(L1_logit_cuisine_minus_none=b(met['logit_cuisine'] - met['logit_none']), L2_fusion_minus_ease=b(met['fusion'] - met['ease']),
             L3_logit_minus_generative=b(met['logit_cuisine'] - met['generative_cuisine']), gcre_minus_fusion=b(met['gcre'] - met['fusion']),
             logit_cuisine_minus_ease=b(met['logit_cuisine'] - met['ease']))
    res = dict(macro={k: la.macro_g(v, gs, 10) for k, v in met.items()}, contrasts=c, fusion_weight=w, validation_curve={str(k): v for k, v in curve.items()},
               by_cuisine_L1={base.GROUPS[k]: float((met['logit_cuisine'] - met['logit_none'])[gs == k].mean()) for k in range(10)}, seconds=time.perf_counter() - t0)
    np.savez_compressed(OUT / 'arrays.npz', group=gs, family=fs, sample=sample, **met)
    (OUT / 'results.json').write_text(json.dumps(res, indent=2)); rc['status'] = 'complete'; rc['scores_sha256'] = base.sha(OUT / 'scores.jsonl'); (OUT / 'receipt.json').write_text(json.dumps(rc, indent=2))
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
