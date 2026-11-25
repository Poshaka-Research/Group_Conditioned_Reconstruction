"""Controls for the region-shrunk EASE result: what is the +7.2% attributable to? (R-01..R-03)

    python setup/run_region_controls.py --partition region --seeds 42
    python setup/run_region_controls.py --partition region --seeds 42 43 ... 51 --lam2 50
    python setup/run_region_controls.py --partition region --seeds ... --shuffle
    python setup/run_region_controls.py --partition sexage --seeds ...
    python setup/run_region_controls.py --partition adm2 --min-per-group 300 --seeds ...
    python setup/run_region_controls.py --partition ridreth1 --arm benchmark_macro --lam 50 --seeds ...
    python setup/run_region_controls.py --stats        # -> region_controls_ALL.json + tables.md

WHY THIS FILE EXISTS
    `docs/M4_REGION_SHRUNK_RESULT.md` reports +7.16% ndcg@20 for a per-region EASE shrunk toward
    the global solution, against a shuffled-label control that gains nothing. The 2026-09-05
    review re-derived that artefact and found two columns it does not carry: EASE fitted per
    region with NO shrinkage (mu = 0), and a per-region popularity list. On three seeds mu = 0
    was within 0.0004 of the shrunk model and region popularity beat tuned global EASE. If that
    holds at ten seeds, the gain belongs to the partition, not to the penalty the title credits.

    This driver measures that, plus the things a reviewer asks next: is it item marginals
    (global EASE + a per-region item bias), is it a mixture (GLSLIM-style additive), does it
    survive lambda = 50 and K in {5, 10}, does an UNSHRUNK per-region fit also decline a random
    partition, and does a NON-cultural partition of matched size (SEX x age quartile, district)
    gain as much. Nothing in `run_region_shrunk.py` or its artefacts is modified; this driver
    re-derives that artefact on seed 42 and asserts it does before it is allowed to add columns.

PROTOCOL (identical to the driver where they overlap)
    * 6-2-2 edge split, `split_data_new(seed)`, SPLIT_UNIT = edge. Train edges excluded at
      scoring; validation edges are not (the driver does not either).
    * Binary ground truth = DISTINCT held-out food IDs per user, as in get_metrics.
      Historical pre-repair NHANES outputs used event-count denominators and are not comparable.
    * For each group r every model is scored on THE SAME test users -- group r's -- so the
      contrast is between score matrices and nothing else.
    * Every selection (mu, beta, g) is on group r's VALIDATION users at K = 20 and moves off the
      global model only on a STRICT improvement; ties keep the global model. That is the
      driver's rule for mu and it is applied to every other knob here.
    * Scores are formed in float32 through the same expression `get_metrics` evaluates,
      X.float() @ (B.T.contiguous().float()).T, so the seed-42 numbers reproduce bit-for-bit
      up to summation order.

COLUMNS, per group, per seed
    global         x_u B_0,  lambda as given (15 on the culture arm: the driver's value)
    pop            global train-degree list
    grouppop       train degree WITHIN the group
    mu0            x_u B_r^{mu=0}: independent per-group EASE, same lambda
    shrunk         x_u B_r^{mu*}, mu* selected on validation over the driver's grid
    bias           x_u B_0 + beta log(1 + deg_r), beta on validation over BETAS (incl. 0)
    mix            g x_u B_0 + (1 - g) x_u B_r^{mu=0}, g in {0, .1, ..., 1} on validation
    *_lam2         global / mu0 / shrunk again at --lam2 (50 = Table 6's selection)
    K in {5, 10}   for global, grouppop, mu0, shrunk
    exposure       share of the group's test edges on items whose train consumption is >= 90%
                   (>= 50%) inside one group, and on items never seen in this group's train

ASSERTS
    Shapes on every matrix; zero diagonal on every B; the seed-42 reproduction of
    `logs/region_shrunk_benchmark_nnmb_tag_culture_ALL.json` (and the _SHUFFLE_ artefact under
    --shuffle) to 2e-5 on every stored test metric and an exact match on every selected mu.
"""

from __future__ import annotations

import argparse
import glob
import io
import json
import math
import sys
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

import RCSYS_utils as _ru  # noqa: E402
from RCSYS_utils import split_data_new  # noqa: E402
from linear_bases import ease_B, ease_region_shrunk_B, _binary_X  # noqa: E402
from ranking_metrics import binary_metrics_from_hits, METRIC_VERSION  # noqa: E402

OUT = ROOT / "logs" / "region_controls"
KS: Tuple[int, ...] = (5, 10, 20)
KSEL = 20
MUS: List[float] = [0.0, 1.0, 10.0, 100.0, 1000.0, 10000.0, 1e6]
BETAS: List[float] = [0.0, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
GS: List[float] = [round(0.1 * i, 1) for i in range(11)]          # weight on the GLOBAL score
NEG = float(-(1 << 10))
SUBJECT_ZIP = ROOT / "evidence" / "IND_00062.zip"
REPRO_TOL = 2e-5

# NHANES RIDRETH1 codes, per the DEMO documentation shipped with every cycle (1..5).
RIDRETH1_NAMES = {1: "Mexican American", 2: "Other Hispanic", 3: "Non-Hispanic White",
                  4: "Non-Hispanic Black", 5: "Other Race incl. Multi-Racial"}


# ------------------------------------------------------------------------------ evaluation
class Evaluator:
    """Vectorised twin of `RCSYS_utils.get_metrics` for full (nU, nI) score matrices.

    Same exclusion (train edges -> -(1<<10)), same top-K on the masked matrix, same ground
    truth (distinct held-out food IDs), recall = hits / n_distinct and
    idcg over min(n_distinct, K). NNMB's unique-edge historical check remains valid.
    """

    def __init__(self, nU: int, nI: int, excl: Sequence[torch.Tensor]) -> None:
        self.nU, self.nI = nU, nI
        us = [e[0].long() for e in excl if e is not None and e.numel()]
        it = [e[1].long() for e in excl if e is not None and e.numel()]
        self.ex_u = torch.cat(us) if us else torch.zeros(0, dtype=torch.long)
        self.ex_i = torch.cat(it) if it else torch.zeros(0, dtype=torch.long)
        self.disc = 1.0 / torch.log2(torch.arange(2, max(KS) + 2).float())
        self.cum = torch.cumsum(self.disc, 0)

    def masked(self, R: torch.Tensor) -> torch.Tensor:
        assert R.shape == (self.nU, self.nI), R.shape
        R = R.float().clone()
        R[self.ex_u, self.ex_i] = NEG
        return R

    def eval(self, Rm: torch.Tensor, edge: torch.Tensor,
             ks: Sequence[int] = KS) -> Dict[int, Tuple[float, float]]:
        """-> {k: (recall@k, ndcg@k)} averaged over the users present in `edge`."""
        assert Rm.shape == (self.nU, self.nI) and edge.shape[0] == 2
        users, inv = torch.unique(edge[0].long(), return_inverse=True)
        m = users.numel()
        G = torch.zeros(m, self.nI, dtype=torch.bool)
        G[inv, edge[1].long()] = True
        n_rel = G.sum(1).float()                                   # distinct foods, not events
        kmax = max(ks)
        top = torch.topk(Rm[users], kmax, dim=1).indices
        hits = G.gather(1, top).float()                              # membership, as get_metrics
        out: Dict[int, Tuple[float, float]] = {}
        for k in ks:
            metrics = binary_metrics_from_hits(hits, n_rel, k)
            recall = metrics['recall'].mean().item()
            ndcg = metrics['ndcg'].mean().item()
            out[k] = (float(recall), float(ndcg))
        return out


def score(Xf: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """The exact expression get_metrics evaluates: users_emb @ items_emb.T with items_emb = B.T."""
    return Xf @ B.T.contiguous().float().T


# ------------------------------------------------------------------------------ fits (device)
DEVICE = torch.device("cpu")


def _shrunk_B_dev(X_r: torch.Tensor, B0: torch.Tensor, lam: float, mu: float) -> torch.Tensor:
    """`linear_bases.ease_region_shrunk_B`, line for line, with the identity built on X_r's device.

    The library version builds `torch.eye` on the CPU, which is the only thing that stops it
    running on the GPU. Same closed form, same clamp, same zeroed diagonal; `gate_device_fits`
    asserts the two agree to 1e-9 before any GPU fit is used.
    """
    n = X_r.shape[1]
    G = X_r.T @ X_r
    M = G + (lam + mu) * torch.eye(n, dtype=G.dtype, device=G.device)
    P = torch.linalg.inv(M)
    C = P @ (G + mu * B0)
    d = torch.diagonal(P).clone().clamp_min(1e-12)
    B = C - P * (torch.diagonal(C) / d).unsqueeze(0)
    B.fill_diagonal_(0.0)
    return B


def fit_global(X: torch.Tensor, lam: float) -> torch.Tensor:
    if DEVICE.type == "cpu":
        return ease_B(X, lam)
    return ease_B(X.to(DEVICE), lam).cpu()


def fit_shrunk(Xr: torch.Tensor, B0: torch.Tensor, lam: float, mu: float) -> torch.Tensor:
    if DEVICE.type == "cpu":
        return ease_region_shrunk_B(Xr, B0, lam, mu)
    return _shrunk_B_dev(Xr.to(DEVICE), B0.to(DEVICE), lam, mu).cpu()


def gate_device_fits(nI_probe: int = 300, seed: int = 0) -> None:
    """GPU fits must equal the CPU library fits on a synthetic problem before they are trusted."""
    gen = torch.Generator().manual_seed(seed)
    X = (torch.rand(900, nI_probe, generator=gen) < 0.08).double()
    Xr = X.clone()
    Xr[450:] = 0.0
    B0c = ease_B(X, 15.0)
    B0g = fit_global(X, 15.0)
    assert torch.allclose(B0c, B0g, atol=1e-9, rtol=0), float((B0c - B0g).abs().max())
    for mu in (0.0, 10.0, 1e4):
        Bc = ease_region_shrunk_B(Xr, B0c, 15.0, mu)
        Bg = fit_shrunk(Xr, B0c, 15.0, mu)
        assert torch.allclose(Bc, Bg, atol=1e-9, rtol=0), (mu, float((Bc - Bg).abs().max()))
    print("  device gate: %s fits equal the CPU library fits to 1e-9 on a %d-item probe  OK"
          % (DEVICE, nI_probe), flush=True)


def sub(edge: torch.Tensor, users: torch.Tensor) -> torch.Tensor:
    return edge[:, torch.isin(edge[0], users)]


# ------------------------------------------------------------------------------ partitions
def subject_frame():
    """`subject_user.csv` from the archived FAO/WHO GIFT deposit, indexed by SUBJECT; None if absent."""
    if not SUBJECT_ZIP.exists():
        return None
    import pandas as pd
    z = zipfile.ZipFile(SUBJECT_ZIP)
    name = [n for n in z.namelist() if n.lower().endswith("subject_user.csv")][0]
    return pd.read_csv(io.BytesIO(z.read(name)), low_memory=False).set_index("SUBJECT")


def make_partition(g, name: str, arm: str, min_per_group: int,
                   manifest_dir: Optional[Path] = None):
    """-> (labels LongTensor (nU,), -1 = not in any group; group names; provenance dict).

    `manifest_dir` is where `benchmark_nnmb.manifest.json` is read from; None = processed_data/
    (the default arm). A scratch rebuild passes the directory it was built into (R-14).
    """
    nU = int(g["user"].num_nodes)
    nid = g["user"].node_id.long()
    x = g["user"].x
    meta: Dict[str, object] = {"partition": name, "arm": arm}

    if name == "region":
        c = g["user"].culture
        man_path = (manifest_dir or ROOT / "processed_data") / "benchmark_nnmb.manifest.json"
        man = json.loads(man_path.read_text())
        states = list(man["states"])
        assert c.shape == (nU, len(states)) and torch.all(c.sum(1) == 1), c.shape
        # The builder writes the one-hot as `st = sorted(unique ADM1_NAME)`. The manifest list is
        # the builder's PRIMARY_8 (already sorted) or, under --all-states, PRIMARY_8 + OFF_AXIS
        # (not sorted). Column j is sorted(states)[j] in both cases; the subject-file check below
        # verifies that independently of this sort.
        if states != sorted(states):
            meta["manifest_states_resorted"] = True
            states = sorted(states)
        meta["manifest"] = str(man_path)
        meta["off_axis_included"] = bool(man.get("off_axis_included", False))
        labels = c.argmax(1)
        # Independent check when the deposit is on disk: node_id -> ADM1_NAME must equal
        # states[label] for every user. Do not trust two derivations of the same sort.
        sf = subject_frame()
        if sf is not None:
            adm1 = sf.loc[nid.numpy(), "ADM1_NAME"].values
            ok = all(states[int(labels[i])] == adm1[i] for i in range(nU))
            assert ok, "culture one-hot order does not match ADM1_NAME in subject_user.csv"
            meta["verified_against_subject_file"] = True
        else:
            meta["verified_against_subject_file"] = False
        meta["source"] = "user.culture argmax; names = benchmark_nnmb.manifest.json states"
        return labels, states, meta

    if name in ("sexage", "sexage_fixed"):
        # x layout from preprocess/0.6_nnmb_benchmark.py: get_dummies(ADM1) | get_dummies(ADM2)
        # | get_dummies(SEX) | age | bmi. Pin it rather than assume it.
        assert x.shape[1] == 96, x.shape
        assert torch.all(x[:, :8].sum(1) == 1) and torch.all(x[:, :8].argmax(1) == g["user"].culture.argmax(1))
        assert torch.all(x[:, 8:92].sum(1) == 1) and torch.all(x[:, 92:94].sum(1) == 1)
        sex = x[:, 92:94].argmax(1)                  # column 0 = code 1 = Male, 1 = code 2 = Female
        age = x[:, 94]
        assert float(age.min()) >= 18.0 and float(age.max()) <= 120.0
        sf = subject_frame()
        if sf is not None:
            assert np.array_equal(sex.numpy() + 1, sf.loc[nid.numpy(), "SEX"].values.astype(int))
            assert np.allclose(age.numpy(), sf.loc[nid.numpy(), "AGE_YEAR"].values.astype(float))
            meta["verified_against_subject_file"] = True
        if name == "sexage":
            cuts = [float(v) for v in np.percentile(age.numpy(), [25, 50, 75])]
            meta["age_bands"] = "quartiles of the graph's users"
        else:
            cuts = [30.0, 45.0, 60.0]
            meta["age_bands"] = "fixed 18-29 / 30-44 / 45-59 / 60+"
        band = torch.tensor(np.digitize(age.numpy(), cuts), dtype=torch.long)
        labels = sex * 4 + band
        names = []
        for s in range(2):
            for b in range(4):
                a = age[(sex == s) & (band == b)]
                names.append("%s %d-%d" % ("Male" if s == 0 else "Female", int(a.min()), int(a.max())))
        meta.update({"age_cuts": cuts,
                     "source": "user.x[:, 92:94] SEX one-hot (1 Male, 2 Female per FAO/WHO GIFT "
                               "codebook, Subject sheet), user.x[:, 94] AGE_YEAR"})
        return labels, names, meta

    if name == "adm2":
        sf = subject_frame()
        assert sf is not None, "adm2 needs evidence/IND_00062.zip"
        adm2 = sf.loc[nid.numpy(), "ADM2_NAME"]
        adm1 = sf.loc[nid.numpy(), "ADM1_NAME"].values
        missing = adm2.isna().values
        full = np.array(["%s (%s)" % (d, s) for d, s in zip(adm2.values, adm1)], dtype=object)
        counts: Dict[str, int] = {}
        for i in range(nU):
            if not missing[i]:
                counts[full[i]] = counts.get(full[i], 0) + 1
        kept = sorted(k for k, v in counts.items() if v >= min_per_group)
        idx = {k: j for j, k in enumerate(kept)}
        labels = torch.full((nU,), -1, dtype=torch.long)
        for i in range(nU):
            if not missing[i] and full[i] in idx:
                labels[i] = idx[full[i]]
        # consistency with the one-hot block: one column per kept district, injective
        col = x[:, 8:92].argmax(1)
        for j in range(len(kept)):
            assert torch.unique(col[labels == j]).numel() == 1, kept[j]
        assert torch.unique(col[labels >= 0]).numel() == len(kept)
        meta.update({"min_per_group": min_per_group, "n_districts_total": len(counts),
                     "n_districts_kept": len(kept), "n_users_missing_adm2": int(missing.sum()),
                     "n_users_below_min": int(((~missing) & (labels.numpy() < 0)).sum()),
                     "source": "ADM2_NAME from subject_user.csv (evidence/IND_00062.zip), "
                               "checked against user.x[:, 8:92]"})
        return labels, kept, meta

    if name == "ridreth1":
        import pandas as pd
        frames = []
        for f in sorted(glob.glob(str(ROOT / "data" / "*" / "demographic" / "*.XPT"))):
            d = pd.read_sas(f, format="xport")[["SEQN", "RIDRETH1"]]
            frames.append(d)
        demo = pd.concat(frames)
        demo["SEQN"] = demo["SEQN"].astype(int)
        assert not demo["SEQN"].duplicated().any()
        m = demo.set_index("SEQN")["RIDRETH1"]
        seqn = nid.numpy()
        assert set(seqn) <= set(m.index), "NHANES graph users not all in DEMO files"
        codes = m.loc[seqn].values
        assert not np.isnan(codes).any()
        codes = codes.astype(int)
        assert set(np.unique(codes)) <= set(RIDRETH1_NAMES)
        labels = torch.tensor(codes - 1, dtype=torch.long)
        names = [RIDRETH1_NAMES[k] for k in range(1, 6)]
        meta.update({"source": "RIDRETH1 from data/*/demographic/*.XPT joined on SEQN = user.node_id",
                     "n_demo_files": len(frames)})
        return labels, names, meta

    raise ValueError("unknown partition %r" % name)


# ------------------------------------------------------------------------------ one seed
def run_seed(g, labels: torch.Tensor, names: List[str], seed: int, lam: float,
             lam2: Optional[float], shuffle: bool) -> dict:
    nU, nI = int(g["user"].num_nodes), int(g["food"].num_nodes)
    assert labels.shape == (nU,)
    if shuffle:                                    # the driver's shuffle: same sizes, seeded
        rng = np.random.default_rng(seed)
        labels = labels[torch.tensor(rng.permutation(len(labels)), dtype=torch.long)]
    ei = g[("user", "eats", "food")].edge_index
    eli = g[("user", "eats", "food")].edge_label_index
    tr, va, te, ptr, ntr, *_ = split_data_new(ei, eli, seed=seed)
    assert tr.shape[1] + va.shape[1] + te.shape[1] == ei.shape[1]
    assert ptr.shape[1] + ntr.shape[1] == tr.shape[1]

    X = _binary_X(nU, nI, tr)
    assert X.shape == (nU, nI)
    Xf = X.float()
    B0 = fit_global(X, lam)
    assert B0.shape == (nI, nI) and float(B0.diagonal().abs().max()) == 0.0
    ev = Evaluator(nU, nI, [ptr, ntr])
    R0 = score(Xf, B0)
    R0m = ev.masked(R0)
    deg = torch.bincount(tr[1], minlength=nI).float()
    Rpopm = ev.masked(deg.unsqueeze(0).expand(nU, nI))
    B0b = R0bm = None
    if lam2 is not None:
        B0b = fit_global(X, lam2)
        R0bm = ev.masked(score(Xf, B0b))

    G = len(names)
    gdeg = torch.zeros(G, nI)
    for r in range(G):
        gdeg[r] = torch.bincount(sub(tr, torch.nonzero(labels == r).flatten())[1], minlength=nI).float()
    share = gdeg / gdeg.sum(0).clamp_min(1.0)
    top_share = share.max(0).values
    spec90, spec50 = top_share >= 0.9, top_share >= 0.5
    seen_by = (gdeg > 0).sum(0)

    rows = []
    for r in range(G):
        users = torch.nonzero(labels == r).flatten()
        tr_r, va_r, te_r = sub(tr, users), sub(va, users), sub(te, users)
        Xr = _binary_X(nU, nI, tr_r)
        assert Xr.shape == (nU, nI) and float(Xr.sum()) == float(Xr[users].sum()) > 0.0
        Xrf = Xr.float()
        row: Dict[str, object] = {"group": r, "name": names[r], "n_users": int(users.numel()),
                                  "n_val_users": int(torch.unique(va_r[0]).numel()),
                                  "n_test_users": int(torch.unique(te_r[0]).numel()),
                                  "n_test_edges": int(te_r.shape[1])}

        def put(tag: str, res: Dict[int, Tuple[float, float]]) -> None:
            for k, (rc, nd) in res.items():
                row["test_ndcg_%s@%d" % (tag, k)] = nd
                row["test_recall_%s@%d" % (tag, k)] = rc

        gv = ev.eval(R0m, va_r, (KSEL,))[KSEL][1]
        row["val_ndcg_global"] = gv
        g_test = ev.eval(R0m, te_r)
        put("global", g_test)
        put("pop", ev.eval(Rpopm, te_r, (KSEL,)))
        Rgp = ev.masked(gdeg[r].unsqueeze(0).expand(nU, nI))
        put("grouppop", ev.eval(Rgp, te_r))

        # ---- mu grid (the driver's), mu = 0 kept aside ---------------------------------
        best_mu, best_v, Rbest, Rmu0_raw, Rmu0 = None, gv, None, None, None
        curve: Dict[str, float] = {}
        for mu in MUS:
            Br = fit_shrunk(Xr, B0, lam, mu)
            assert Br.shape == (nI, nI) and float(Br.diagonal().abs().max()) == 0.0
            Rraw = score(Xrf, Br)
            Rm = ev.masked(Rraw)
            v = ev.eval(Rm, va_r, (KSEL,))[KSEL][1]
            curve["%g" % mu] = v
            if mu == 0.0:
                Rmu0_raw, Rmu0 = Rraw, Rm
            if v > best_v:
                best_mu, best_v, Rbest = mu, v, Rm
        row["mu"], row["val_ndcg_best"], row["val_curve"] = best_mu, best_v, curve
        put("shrunk", g_test if best_mu is None else ev.eval(Rbest, te_r))
        put("mu0", ev.eval(Rmu0, te_r))

        # ---- global EASE + per-group item bias ------------------------------------------
        lg = torch.log1p(gdeg[r]).unsqueeze(0)
        best_b, bv, Rb_best = 0.0, gv, None
        for beta in BETAS:
            if beta == 0.0:
                continue
            Rb = ev.masked(R0 + beta * lg)
            v = ev.eval(Rb, va_r, (KSEL,))[KSEL][1]
            if v > bv:
                best_b, bv, Rb_best = beta, v, Rb
        row["beta"] = best_b
        put("bias", {KSEL: g_test[KSEL]} if Rb_best is None else ev.eval(Rb_best, te_r, (KSEL,)))

        # ---- GLSLIM-style additive mixture, g = weight on the global score ---------------
        best_g, mv, Rmix_best = 1.0, gv, None
        for gg in sorted(GS, reverse=True):
            if gg == 1.0:
                continue
            Rmix = ev.masked(gg * R0 + (1.0 - gg) * Rmu0_raw)
            v = ev.eval(Rmix, va_r, (KSEL,))[KSEL][1]
            if v > mv:
                best_g, mv, Rmix_best = gg, v, Rmix
        row["g"] = best_g
        put("mix", {KSEL: g_test[KSEL]} if Rmix_best is None else ev.eval(Rmix_best, te_r, (KSEL,)))

        # ---- the same at lambda2 ---------------------------------------------------------
        if lam2 is not None:
            gv2 = ev.eval(R0bm, va_r, (KSEL,))[KSEL][1]
            g2 = ev.eval(R0bm, te_r, (KSEL,))
            put("global_lam2", g2)
            bm2, bv2, Rb2, R02 = None, gv2, None, None
            for mu in MUS:
                Br = fit_shrunk(Xr, B0b, lam2, mu)
                Rm = ev.masked(score(Xrf, Br))
                v = ev.eval(Rm, va_r, (KSEL,))[KSEL][1]
                if mu == 0.0:
                    R02 = Rm
                if v > bv2:
                    bm2, bv2, Rb2 = mu, v, Rm
            row["mu_lam2"] = bm2
            put("shrunk_lam2", g2 if bm2 is None else ev.eval(Rb2, te_r, (KSEL,)))
            put("mu0_lam2", ev.eval(R02, te_r, (KSEL,)))

        # ---- exposure -------------------------------------------------------------------
        ti = te_r[1].long()
        row["test_frac_items_spec90"] = float(spec90[ti].float().mean())
        row["test_frac_items_spec50"] = float(spec50[ti].float().mean())
        row["test_frac_unseen_in_group"] = float((gdeg[r] == 0)[ti].float().mean())
        rows.append(row)
        print("    %-28s n=%-5d mu*=%-7s global %.5f grouppop %.5f mu0 %.5f shrunk %.5f  "
              "bias(b=%g) %.5f mix(g=%.1f) %.5f"
              % (names[r][:28], users.numel(), "global" if best_mu is None else "%g" % best_mu,
                 row["test_ndcg_global@20"], row["test_ndcg_grouppop@20"], row["test_ndcg_mu0@20"],
                 row["test_ndcg_shrunk@20"], best_b, row["test_ndcg_bias@20"], best_g,
                 row["test_ndcg_mix@20"]), flush=True)

    return {"seed": seed, "lam": lam, "lam2": lam2, "shuffle": bool(shuffle), "rows": rows,
            "items_spec90": int(spec90.sum()), "items_spec50": int(spec50.sum()),
            "items_seen_in_1_group": int((seen_by == 1).sum()),
            "items_seen_in_all_groups": int((seen_by == G).sum()), "n_items": nI}


def check_repro(res: dict, shuffle: bool) -> float:
    """Seed-42 rows must reproduce the stored driver artefact. Returns the max abs deviation."""
    p = ROOT / "logs" / ("region_shrunk%s_benchmark_nnmb_tag_culture_ALL.json" % ("_SHUFFLE" if shuffle else ""))
    art = [s for s in json.loads(p.read_text()) if s["seed"] == 42][0]
    assert len(art["regions"]) == len(res["rows"])
    dev = 0.0
    for a, row in zip(art["regions"], res["rows"]):
        assert a["region"] == row["group"] and a["n_users"] == row["n_users"]
        assert a["mu"] == row["mu"], ("mu", a["region"], a["mu"], row["mu"])
        for ak, rk in (("test_ndcg_global", "test_ndcg_global@20"), ("test_ndcg_region", "test_ndcg_shrunk@20"),
                       ("test_recall_global", "test_recall_global@20"), ("test_recall_region", "test_recall_shrunk@20"),
                       ("val_ndcg_global", "val_ndcg_global"), ("val_ndcg_best", "val_ndcg_best")):
            dev = max(dev, abs(float(a[ak]) - float(row[rk])))
    assert dev < REPRO_TOL, "seed-42 reproduction of %s off by %.2e" % (p.name, dev)
    print("  reproduction of %s on seed 42: max |dev| = %.2e  (tol %.0e)  OK" % (p.name, dev, REPRO_TOL))
    return dev


# ------------------------------------------------------------------------------ statistics
B_REPS = 200_000


def bootstrap_tail_reporting(replicate_means: np.ndarray) -> dict:
    """Two-sided inclusive-tail reporting, with explicit resolution and probability cap."""
    values = np.asarray(replicate_means)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Expected a nonempty finite vector of bootstrap replicate means")
    p_raw = 2 * min((values <= 0).mean(), (values >= 0).mean())
    floor = 2.0 / (len(values) + 1)
    return {"p": float(min(1.0, max(p_raw, floor))),
            "p_is_floor": bool(p_raw < floor), "p_floor": floor, "B": len(values)}


def boot(x: np.ndarray, seed: int, reps: int = B_REPS) -> dict:
    rng = np.random.default_rng(seed)
    b = rng.choice(x, (reps, len(x)), replace=True).mean(1)
    lo, hi = np.percentile(b, [2.5, 97.5])
    return {"mean": float(x.mean()), "lo": float(lo), "hi": float(hi),
            **bootstrap_tail_reporting(b)}


def sign_test(d: np.ndarray) -> dict:
    from scipy.stats import binom
    w, l = int((d > 0).sum()), int((d < 0).sum())
    n = w + l
    p = 1.0 if n == 0 else float(min(1.0, 2 * binom.cdf(min(w, l), n, 0.5)))
    return {"wins": w, "losses": l, "ties": int(len(d) - n), "p": p}


def paired_t(d: np.ndarray) -> dict:
    from scipy.stats import t as tdist
    n = len(d)
    sd = d.std(ddof=1)
    if sd == 0:
        return {"t": float("inf") if d.mean() != 0 else 0.0, "df": n - 1, "p": 0.0 if d.mean() != 0 else 1.0}
    tt = d.mean() / (sd / math.sqrt(n))
    return {"t": float(tt), "df": n - 1, "p": float(2 * tdist.sf(abs(tt), n - 1))}


def holm(p: Sequence[float]) -> List[float]:
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adj = np.empty(len(p))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return [float(v) for v in adj]


def compare(a: np.ndarray, b: np.ndarray, seed: int) -> dict:
    """Ten-seed comparison of per-seed summaries a (candidate) vs b (reference)."""
    d = a - b
    lr = np.log(a / b)
    bs = boot(lr, seed)
    return {"mean_a": float(a.mean()), "mean_b": float(b.mean()), "delta": float(d.mean()),
            "rel_pct": float(100 * (math.exp(bs["mean"]) - 1)),
            "ratio_ci": [math.exp(bs["lo"]), math.exp(bs["hi"])],
            "p_boot": bs["p"], "p_boot_is_floor": bs["p_is_floor"], "p_boot_floor": bs["p_floor"],
            "sign": sign_test(d), "t": paired_t(d), "n_seeds": int(len(a))}


def seed_summary(runs: List[dict], key: str, weighted: bool) -> np.ndarray:
    out = []
    for s in runs:
        v = np.array([r[key] for r in s["rows"]], dtype=float)
        if weighted:
            w = np.array([r["n_test_users"] for r in s["rows"]], dtype=float)
            out.append(float((v * w).sum() / w.sum()))
        else:
            out.append(float(v.mean()))
    return np.array(out)


COMPARISONS = [("shrunk", "global", 20), ("mu0", "global", 20), ("shrunk", "mu0", 20),
               ("grouppop", "global", 20), ("pop", "global", 20), ("shrunk", "grouppop", 20),
               ("mu0", "grouppop", 20), ("bias", "global", 20), ("mix", "global", 20),
               ("mix", "shrunk", 20), ("mix", "mu0", 20),
               ("shrunk_lam2", "global_lam2", 20), ("mu0_lam2", "global_lam2", 20),
               ("shrunk_lam2", "mu0_lam2", 20), ("global", "global_lam2", 20),
               ("shrunk", "global", 10), ("mu0", "global", 10), ("shrunk", "mu0", 10),
               ("grouppop", "global", 10), ("shrunk", "global", 5), ("mu0", "global", 5),
               ("shrunk", "mu0", 5), ("grouppop", "global", 5)]


def fmt_p(c: dict) -> str:
    pb = ("%.2e (resolution floor)" % c["p_boot_floor"]) if c["p_boot_is_floor"] else "%.5f" % c["p_boot"]
    return "%s | %.4f | %.4f" % (pb, c["sign"]["p"], c["t"]["p"])


def stats_for(runs: List[dict], label: str, lines: List[str]) -> dict:
    """All comparisons + per-group table for one partition file. Appends markdown to `lines`."""
    out: Dict[str, object] = {"n_seeds": len(runs), "seeds": [s["seed"] for s in runs],
                              "lam": runs[0]["lam"], "lam2": runs[0]["lam2"], "shuffle": runs[0]["shuffle"],
                              "groups": [r["name"] for r in runs[0]["rows"]],
                              "n_users": [r["n_users"] for r in runs[0]["rows"]]}
    keys = set(runs[0]["rows"][0].keys())
    lines.append("\n### %s  (%d seeds, lambda = %g%s%s)\n" % (
        label, len(runs), runs[0]["lam"], "" if runs[0]["lam2"] is None else ", lambda2 = %g" % runs[0]["lam2"],
        "  SHUFFLED LABELS" if runs[0]["shuffle"] else ""))
    for weighted in (False, True):
        tag = "user-weighted" if weighted else "macro over groups"
        lines.append("\n**%s, ndcg@K.** p columns: seed-clustered bootstrap (B = %d; resolution floor 2/(B+1) = %.1e) | exact sign | paired t (df = %d)\n"
                     % (tag, B_REPS, 2.0 / (B_REPS + 1), len(runs) - 1))
        lines.append("| K | candidate | reference | ref mean | cand mean | delta | rel % | ratio 95% CI | p_boot | p_sign | p_t | seeds cand > ref |")
        lines.append("|---|---|---|---:|---:|---:|---:|---|---|---|---|---|")
        block = {}
        for a, b, k in COMPARISONS:
            ka, kb = "test_ndcg_%s@%d" % (a, k), "test_ndcg_%s@%d" % (b, k)
            if ka not in keys or kb not in keys:
                continue
            c = compare(seed_summary(runs, ka, weighted), seed_summary(runs, kb, weighted), seed=7)
            block["%s_vs_%s@%d" % (a, b, k)] = c
            lines.append("| %d | %s | %s | %.5f | %.5f | %+.5f | %+.2f | [%.4f, %.4f] | %s | %d/%d |"
                         % (k, a, b, c["mean_b"], c["mean_a"], c["delta"], c["rel_pct"],
                            c["ratio_ci"][0], c["ratio_ci"][1], fmt_p(c), c["sign"]["wins"], c["n_seeds"]))
        out["weighted" if weighted else "macro"] = block
        # recall at 20 for the four main columns
        rb = {}
        for a, b in (("shrunk", "global"), ("mu0", "global"), ("shrunk", "mu0"), ("grouppop", "global")):
            c = compare(seed_summary(runs, "test_recall_%s@20" % a, weighted),
                        seed_summary(runs, "test_recall_%s@20" % b, weighted), seed=7)
            rb["%s_vs_%s@20" % (a, b)] = c
        out[("weighted" if weighted else "macro") + "_recall"] = rb
        lines.append("\nrecall@20, same summary: " + "; ".join(
            "%s vs %s %.5f vs %.5f (%+.2f%%, p_t = %.4f)" % (kk.split("_vs_")[0], kk.split("_vs_")[1].split("@")[0],
                                                            c["mean_a"], c["mean_b"], c["rel_pct"], c["t"]["p"])
            for kk, c in rb.items()))

    # per-group table, Holm over the declared family = number of groups
    G = len(out["groups"])
    lines.append("\n**Per group** (means over seeds, ndcg@20; delta = shrunk - global; p on the ten per-seed deltas; Holm over k = %d on p_t)\n" % G)
    lines.append("Bootstrap p uses B = 50,000, two-sided resolution floor 2/(B+1), and a probability cap of 1; floored values are marked.\n")
    lines.append("| group | n users | global | grouppop | mu0 | shrunk | delta shrunk-global | delta shrunk-mu0 | p_sign | p_t | p_Holm(t) | p_boot | mu* (10 seeds) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    per = []
    for j in range(G):
        gl = np.array([s["rows"][j]["test_ndcg_global@20"] for s in runs])
        sh = np.array([s["rows"][j]["test_ndcg_shrunk@20"] for s in runs])
        m0 = np.array([s["rows"][j]["test_ndcg_mu0@20"] for s in runs])
        gp = np.array([s["rows"][j]["test_ndcg_grouppop@20"] for s in runs])
        d = sh - gl
        rng = np.random.default_rng(100 + j)
        bb = rng.choice(d, (50_000, len(d)), replace=True).mean(1)
        bs = bootstrap_tail_reporting(bb)
        mus = ["g" if s["rows"][j]["mu"] is None else "%g" % s["rows"][j]["mu"] for s in runs]
        per.append({"group": j, "name": out["groups"][j], "n_users": out["n_users"][j],
                    "global": float(gl.mean()), "grouppop": float(gp.mean()), "mu0": float(m0.mean()),
                    "shrunk": float(sh.mean()), "delta": float(d.mean()), "delta_shrunk_mu0": float((sh - m0).mean()),
                    "sign": sign_test(d), "t": paired_t(d), "p_boot": bs["p"],
                    "p_boot_is_floor": bs["p_is_floor"], "p_boot_floor": bs["p_floor"],
                    "p_boot_reps": bs["B"], "mu_star": mus,
                    "mu0_vs_global": {"sign": sign_test(m0 - gl), "t": paired_t(m0 - gl)},
                    "shrunk_vs_mu0": {"sign": sign_test(sh - m0), "t": paired_t(sh - m0)}})
    ph = holm([p["t"]["p"] for p in per])
    for j, p in enumerate(per):
        p["p_holm_t"] = ph[j]
        lines.append("| %s | %d | %.5f | %.5f | %.5f | %.5f | %+.5f | %+.5f | %.4f | %.2e | %.2e%s | %s | %s |"
                     % (p["name"], p["n_users"], p["global"], p["grouppop"], p["mu0"], p["shrunk"], p["delta"],
                        p["delta_shrunk_mu0"], p["sign"]["p"], p["t"]["p"], ph[j], " *" if ph[j] < 0.05 else "",
                        ("%.2e (resolution floor)" % p["p_boot_floor"] if p["p_boot_is_floor"]
                         else "%.5f" % p["p_boot"]), " ".join(p["mu_star"])))
    out["per_group"] = per
    out["family_size"] = G
    from collections import Counter
    mus_all = Counter("global" if r["mu"] is None else "%g" % r["mu"] for s in runs for r in s["rows"])
    out["mu_star_distribution"] = dict(mus_all)
    lines.append("\nmu* over %d group x seed fits: %s" % (sum(mus_all.values()), dict(sorted(mus_all.items()))))
    if "mu_lam2" in keys:
        mus2 = Counter("global" if r["mu_lam2"] is None else "%g" % r["mu_lam2"] for s in runs for r in s["rows"])
        out["mu_star_distribution_lam2"] = dict(mus2)
        lines.append("mu* at lambda2: %s" % dict(sorted(mus2.items())))
    bet = Counter("%g" % r["beta"] for s in runs for r in s["rows"])
    gs = Counter("%.1f" % r["g"] for s in runs for r in s["rows"])
    out["beta_distribution"], out["g_distribution"] = dict(bet), dict(gs)
    lines.append("beta* (bias): %s;  g* (mixture, weight on global): %s" % (dict(sorted(bet.items())), dict(sorted(gs.items()))))
    exp = {k: float(np.mean([r[k] for s in runs for r in s["rows"]]))
           for k in ("test_frac_items_spec90", "test_frac_items_spec50", "test_frac_unseen_in_group")}
    exp.update({k: float(np.mean([s[k] for s in runs])) for k in
                ("items_spec90", "items_spec50", "items_seen_in_1_group", "items_seen_in_all_groups")})
    exp["n_items"] = runs[0]["n_items"]
    out["exposure"] = exp
    lines.append("exposure (means): items with >= 90%% of train consumption in one group %.1f / %d, >= 50%% %.1f, seen in exactly one group %.1f, seen in every group %.1f; "
                 "share of test edges on spec90 items %.4f, spec50 %.4f, on items unseen in the group's train %.4f"
                 % (exp["items_spec90"], exp["n_items"], exp["items_spec50"], exp["items_seen_in_1_group"],
                    exp["items_seen_in_all_groups"], exp["test_frac_items_spec90"], exp["test_frac_items_spec50"],
                    exp["test_frac_unseen_in_group"]))
    return out


def run_stats() -> None:
    files = sorted(p for p in OUT.glob("region_controls_*.json") if p.name != "region_controls_ALL.json")
    lines = ["# Region controls: generated tables", "",
             "Generated by `setup/run_region_controls.py --stats` from the files listed. Do not edit by hand.", ""]
    allj: Dict[str, object] = {"files": [p.name for p in files], "partitions": {}}
    for p in files:
        d = json.loads(p.read_text())
        label = p.stem.replace("region_controls_", "")
        lines.append("\n## %s  (`logs/region_controls/%s`)" % (label, p.name))
        lines.append("partition meta: `%s`" % json.dumps(d["meta"], sort_keys=True))
        allj["partitions"][label] = {"meta": d["meta"], "runs": d["runs"], "stats": stats_for(d["runs"], label, lines)}
    (OUT / "region_controls_ALL.json").write_text(json.dumps(allj, indent=1))
    (OUT / "tables.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print("\n-> %s\n-> %s" % (OUT / "region_controls_ALL.json", OUT / "tables.md"))


# ------------------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--partition", default="region",
                    choices=["region", "sexage", "sexage_fixed", "adm2", "ridreth1"])
    ap.add_argument("--arm", default="benchmark_nnmb_tag_culture")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--lam", type=float, default=15.0)
    ap.add_argument("--lam2", type=float, default=None)
    ap.add_argument("--min-per-group", type=int, default=300)
    ap.add_argument("--shuffle", action="store_true")
    ap.add_argument("--split-unit", default="edge", choices=["edge", "pair"])
    ap.add_argument("--stats", action="store_true")
    ap.add_argument("--tag", default="", help="suffix for the output file name")
    ap.add_argument("--device", default="cpu", help="device for the closed-form fits only "
                    "(scoring and metrics stay on the CPU); 'cuda' for the 6,769-item NHANES arm")
    ap.add_argument("--out-dir", default=None,
                    help="where the per-partition json (and --stats output) goes; default "
                         "logs/region_controls. R-14 writes under logs/region_controls/allstates.")
    args = ap.parse_args()
    global OUT
    if args.out_dir is not None:
        OUT = Path(args.out_dir)
        if not OUT.is_absolute():
            OUT = ROOT / OUT
    if args.stats:
        run_stats()
        return

    torch.manual_seed(0)
    _ru.SPLIT_UNIT = args.split_unit
    global DEVICE
    DEVICE = torch.device(args.device)
    if DEVICE.type != "cpu":
        gate_device_fits()
    OUT.mkdir(parents=True, exist_ok=True)
    print("RUN CONFIG resolved: %s" % json.dumps(vars(args), sort_keys=True), flush=True)
    # --arm is a name under processed_data/ (default, unchanged) or a path to a .pt file; in the
    # latter case the NNMB manifest is read from the same directory as the graph (R-14 scratch
    # rebuilds never write into processed_data/).
    arm_is_path = args.arm.endswith(".pt") or "/" in args.arm or "\\" in args.arm
    if arm_is_path:
        arm_path = Path(args.arm)
        if not arm_path.is_absolute():
            arm_path = ROOT / arm_path
        arm_name, manifest_dir = arm_path.stem, arm_path.parent
    else:
        arm_path = ROOT / "processed_data" / ("%s.pt" % args.arm)
        arm_name, manifest_dir = args.arm, None
    g = torch.load(arm_path, weights_only=False)
    labels, names, meta = make_partition(g, args.partition, args.arm, args.min_per_group,
                                         manifest_dir=manifest_dir)
    meta["arm_path"] = str(arm_path)
    sizes = torch.bincount(labels[labels >= 0], minlength=len(names)).tolist()
    meta.update({"group_sizes": sizes, "n_users_in_partition": int((labels >= 0).sum()),
                 "n_users_total": int(labels.numel()), "split_unit": args.split_unit,
                 "mus": MUS, "betas": BETAS, "gs": GS, "K_select": KSEL, "Ks": list(KS),
                 "metric_version": METRIC_VERSION, "relevance_unit": "distinct_food_ids",
                 "selection_rule": "validation ndcg@20 of the group's users; strict improvement over "
                                   "the global model, ties keep the global model"})
    print("%s  partition=%s  groups=%d  users in partition %d / %d  lam=%g lam2=%s%s"
          % (args.arm, args.partition, len(names), meta["n_users_in_partition"], labels.numel(),
             args.lam, args.lam2, "  [SHUFFLE]" if args.shuffle else ""), flush=True)
    for n, s in zip(names, sizes):
        print("    %-40s %d" % (n, s))

    runs = []
    for seed in args.seeds:
        print("  === seed %d ===" % seed, flush=True)
        res = run_seed(g, labels, names, seed, args.lam, args.lam2, args.shuffle)
        if seed == 42 and args.partition == "region" and args.arm == "benchmark_nnmb_tag_culture" \
                and args.lam == 15.0 and args.split_unit == "edge":
            res["repro_max_abs_dev"] = check_repro(res, args.shuffle)
        runs.append(res)
        m = lambda k: float(np.mean([r[k] for r in res["rows"]]))
        print("  seed %d MACRO ndcg@20: global %.5f pop %.5f grouppop %.5f mu0 %.5f shrunk %.5f bias %.5f mix %.5f"
              % (seed, m("test_ndcg_global@20"), m("test_ndcg_pop@20"), m("test_ndcg_grouppop@20"),
                 m("test_ndcg_mu0@20"), m("test_ndcg_shrunk@20"), m("test_ndcg_bias@20"), m("test_ndcg_mix@20")),
              flush=True)

    name = "region_controls_%s%s%s.json" % (args.partition if args.arm == "benchmark_nnmb_tag_culture"
                                            else "%s_%s" % (args.partition, arm_name),
                                            "_SHUFFLE" if args.shuffle else "", args.tag)
    p = OUT / name
    p.write_text(json.dumps({"config": vars(args), "meta": meta, "runs": runs}, indent=1))
    print("\n-> %s" % p)


if __name__ == "__main__":
    main()
