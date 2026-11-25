"""Interval including initialisation randomness for the cross-fitting contrasts (docs/GCRE_CROSSFIT_2026-11-16/AMENDMENT_INIT_BOOTSTRAP.md)."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'output/gcre_crossfit_20261116'
PAIRS = {'set_id_minus_blind': ('id', 'blind'), 'set_profile_minus_blind': ('profile', 'blind'), 'set_profile_minus_id': ('profile', 'id')}
G = 10


def main():
    dest = OUT / 'init_bootstrap.json'
    if dest.exists():
        raise SystemExit('Refusing overwrite')
    folds = []
    for k in range(5):
        with np.load(OUT / f'fold{k}/arrays.npz') as z:
            folds.append({kk: z[kk].copy() for kk in z.files})
    grp = np.concatenate([f['group'] for f in folds]); fam = np.concatenate([f['family'] for f in folds])
    fold_id = np.concatenate([np.full(len(f['group']), i) for i, f in enumerate(folds)])
    names, inv = np.unique(fam, return_inverse=True); F = len(names)
    arms = ('blind', 'id', 'profile')
    val = {a: {i: np.concatenate([f[f'set_{a}_{i}'] for f in folds]) for i in (901, 902)} for a in arms}
    # per family x group sums for every (arm, init, fold) so a draw is a cheap gather
    def fam_sums(v):
        num = np.zeros((F, G)); np.add.at(num, (inv, grp), v); return num
    den = np.zeros((F, G)); np.add.at(den, (inv, grp), 1)
    S = {a: {i: [fam_sums(np.where(fold_id == k, val[a][i], 0.0)) for k in range(5)] for i in (901, 902)} for a in arms}
    rng = np.random.default_rng(12093029); draws = {p: [] for p in PAIRS}; cond = {p: [] for p in PAIRS}
    ens = {a: fam_sums((val[a][901] + val[a][902]) / 2) for a in arms}
    for _ in range(2000):
        ix = rng.integers(0, F, F); d = den[ix].sum(0)
        if not (d > 0).all():
            continue
        pick = {a: rng.choice([901, 902], size=5) for a in arms}
        tot = {a: sum(S[a][pick[a][k]][k][ix].sum(0) for k in range(5)) / d for a in arms}
        tote = {a: ens[a][ix].sum(0) / d for a in arms}
        for p, (x, y) in PAIRS.items():
            draws[p].append(float((tot[x] - tot[y]).mean())); cond[p].append(float((tote[x] - tote[y]).mean()))
    res = {}
    for p in PAIRS:
        a = np.array(draws[p]); c = np.array(cond[p])
        res[p] = dict(note='both rows describe single-initialisation models; neither is the score-averaged two-initialisation ensemble of summary.json', single_init_with_init_randomness=dict(mean=float(a.mean()), ci99=[float(v) for v in np.quantile(a, [.005, .995])]),
                      mean_of_the_two_single_init_models_conditional_on_fits=dict(mean=float(c.mean()), ci99=[float(v) for v in np.quantile(c, [.005, .995])]),
                      width_ratio=float((np.quantile(a, .995) - np.quantile(a, .005)) / (np.quantile(c, .995) - np.quantile(c, .005))), draws=int(len(a)))
    dest.write_text(json.dumps(res, indent=2), encoding='utf-8'); print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
