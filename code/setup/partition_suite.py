#!/usr/bin/env python
"""The controls the enhancement plan asks for before the gain is attributed to the partition.

    python setup/partition_suite.py --seeds 42 43 44 45 46 47 48 49 50 51
    python setup/partition_suite.py --seeds 42 --central-only    # the three central columns only
    python setup/partition_suite_stats.py

WHAT IS NEW HERE, AND WHY EACH COLUMN EXISTS
    `setup/run_region_controls.py` already separates the partition from the penalty: global
    EASE, per-group popularity, an independent per-group fit, the shrunk fit, a per-group item
    bias and an additive mixture. The 2026-09-07 review accepts that decomposition and names
    six things it does not settle.

    balpool  (P3-23)  The pooled model is fitted on all users at once, so a state with 2,926
        users contributes more to the Gram matrix than one with 2,130 -- while macro NDCG gives
        every state the same weight. Part of the local model's advantage could be that local
        fitting silently aligns the training objective with the evaluation weighting. A pooled
        EASE fitted with each state's users carrying equal total mass removes that mismatch
        while remaining a single global item-item matrix. If the gap closes, the effect is
        compatible with objective alignment. If it does not, that tested weighting explanation
        is weakened; no causal mechanism is thereby identified.

    logo     (P3-15)  The shrinkage target B_0 is fitted on data that includes group r. The
        local information therefore enters both the regularised target and the regional loss,
        so the estimator is partially pooled toward itself. Refitting the target on every group
        BUT r removes the dependence, and the difference measures what the self-inclusion buys.

    lam*     (P3-11)  Both models were run at a single inherited lambda. If the local models get
        a per-group ridge and the pooled model does not, an asymmetric search could produce the
        result. Every model here is tuned on the same grid with the same selection metric,
        selection population and tie rule, and the budget each one received is reported.

    per-user arrays  (P3-14, P3-16, P3-25, P5-11, P3-20)  Group means cannot answer questions
        about users. Writing the per-user metric out once makes five of the plan's requests
        arithmetic rather than new experiments: the all-user estimand beside the macro one, a
        bootstrap that resamples users rather than seeds, stratification by profile length and
        item frequency, the worst-group and dispersion summary, and the cost of routing a
        share of users to the pooled model when their group label is missing.

PROTOCOL, held identical to the existing driver where they overlap
    60/20/20 distinct-pair split for repeated-event inputs; already-unique inputs retain the
    historical edge order. Train pairs are excluded at scoring; validation pairs remain test
    candidates, not scoring inputs. Binary ground truth = distinct test food ids; selection on the group's
    VALIDATION users at K = 20, strict improvement only, ties keep the incumbent.

THE GATE
    Before any new column is written, this file re-derives `global`, `mu0` and `shrunk` at
    lambda = 15 on seed 42 and asserts they equal `logs/region_controls/region_controls_region.json`
    to 2e-5. A new evaluator that does not reproduce the old one is not measuring the same thing.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import hashlib
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "setup"))

import RCSYS_utils as _ru  # noqa: E402
from RCSYS_utils import split_data_new  # noqa: E402
from linear_bases import ease_B, ease_region_shrunk_B, _binary_X  # noqa: E402
from ranking_metrics import binary_metrics_from_hits  # noqa: E402
import run_region_controls as rc  # noqa: E402
from evaluation_protocol import choose_split_unit, split_receipt

OUT = ROOT / "logs" / "partition_suite"
NEG = float(-(1 << 10))
KSEL = 20
KS: Tuple[int, ...] = (5, 10, 20)
# One grid, used by every model that has a ridge. Six points spanning three orders of
# magnitude; 15 (the inherited value) and 50 (Table 6's selection) are both in it.
LAMS: List[float] = [1.0, 5.0, 15.0, 50.0, 150.0, 500.0]
MUS: List[float] = [0.0, 1.0, 10.0, 100.0, 1000.0, 10000.0, 1e6]
GS: List[float] = [round(0.1 * i, 1) for i in range(11)]
REPRO_TOL = 2e-5
DEVICE = torch.device("cpu")
DOUBLE_GRID = True


# ------------------------------------------------------------------------------- evaluation
class UserEval:
    """Per-user recall/NDCG for a set of users, scored from a (n_users_subset, nI) matrix.

    The full-matrix evaluator in `run_region_controls` averages over the users present in an
    edge set. Restricting the score matrix to exactly those users is the same computation on
    fewer rows: exclusion is per (user, item), top-K is per row, and the mean is over the same
    users. `--central-only` checks that claim against the stored artefact rather than asserting it.
    """

    def __init__(self, nI: int, excl: Sequence[torch.Tensor]) -> None:
        self.nI = nI
        us = [e[0].long() for e in excl if e is not None and e.numel()]
        it = [e[1].long() for e in excl if e is not None and e.numel()]
        self.ex_u = torch.cat(us) if us else torch.zeros(0, dtype=torch.long)
        self.ex_i = torch.cat(it) if it else torch.zeros(0, dtype=torch.long)
        # exclusion as a per-user list, so a subset can be masked without building (nU, nI)
        self.by_user: Dict[int, torch.Tensor] = {}
        if self.ex_u.numel():
            order = torch.argsort(self.ex_u)
            u_s, i_s = self.ex_u[order], self.ex_i[order]
            uniq, counts = torch.unique_consecutive(u_s, return_counts=True)
            start = 0
            for u, c in zip(uniq.tolist(), counts.tolist()):
                self.by_user[u] = i_s[start:start + c]
                start += c

    def mask_rows(self, R: torch.Tensor, users: torch.Tensor) -> torch.Tensor:
        R = R.clone()
        for row, u in enumerate(users.tolist()):
            ex = self.by_user.get(u)
            if ex is not None:
                R[row, ex] = NEG
        return R

    def per_user(self, R_rows: torch.Tensor, users: torch.Tensor, edge: torch.Tensor,
                 ks: Sequence[int] = KS,
                 item_strata: Optional[torch.Tensor] = None) -> Dict[str, np.ndarray]:
        """`users` indexes the rows of R_rows; `edge` holds the held-out (user, item) pairs.

        Returns per-user recall@k and ndcg@k over the users in `users`, in that row order.
        Users with no held-out edge get NaN and are dropped by every consumer.
        """
        pos = {int(u): r for r, u in enumerate(users.tolist())}
        rows = torch.tensor([pos[int(u)] for u in edge[0].tolist()], dtype=torch.long)
        G = torch.zeros(len(users), self.nI, dtype=torch.bool)
        G[rows, edge[1].long()] = True
        n_rel = G.sum(1).float()
        kmax = max(ks)
        top = torch.topk(R_rows, kmax, dim=1).indices
        hits = G.gather(1, top).float()
        out: Dict[str, np.ndarray] = {}
        for k in ks:
            m = binary_metrics_from_hits(hits, n_rel, k)
            for name in ("recall", "ndcg"):
                v = m[name].clone().float()
                v[n_rel == 0] = float("nan")
                out["%s@%d" % (name, k)] = v.numpy()
        if item_strata is not None:
            # recall@20 restricted to held-out items in each item-frequency stratum
            top20 = top[:, :20]
            for s in range(int(item_strata.max()) + 1):
                sel = (item_strata == s).unsqueeze(0)
                Gs = G & sel
                n_s = Gs.sum(1).float()
                hs = Gs.gather(1, top20).float().sum(1)
                v = torch.where(n_s > 0, hs / n_s.clamp_min(1.0), torch.full_like(n_s, float("nan")))
                out["recall@20_itemband%d" % s] = v.numpy()
        return out


def nanmean(a: np.ndarray) -> float:
    return float(np.nanmean(a)) if np.isfinite(a).any() else float("nan")


# ------------------------------------------------------------------------------------- fits
def ease_B_weighted(X: torch.Tensor, w: torch.Tensor, lam: float) -> torch.Tensor:
    """EASE with a per-user weight: min ||W^{1/2}(X - XB)||_F^2 + lam||B||_F^2, diag(B) = 0.

    Stationarity gives the same closed form with G = X' W X in place of X'X, so a single
    reweighting of the Gram matrix is the whole change. w = 1 reproduces `ease_B` exactly and
    the gate below asserts it.
    """
    G = (X * w.unsqueeze(1)).T @ X
    G = 0.5 * (G + G.T)                       # symmetric by construction; enforce against drift
    G.diagonal().add_(float(lam))
    P = torch.linalg.inv(G)
    B = -P / torch.diagonal(P).unsqueeze(0)
    B.fill_diagonal_(0.0)
    return B


def balanced_weights(labels: torch.Tensor, G: int, mode: str,
                     X: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Per-user weights that give every group equal total training mass.

    mode 'user': each group's users sum to the same weight, so a state with 2,130 users counts
        as much as one with 2,926.
    mode 'edge': each group's TRAIN INTERACTIONS sum to the same weight, which also removes the
        profile-length imbalance between groups.
    """
    n = labels.numel()
    w = torch.zeros(n, dtype=torch.float64)
    for r in range(G):
        m = labels == r
        if mode == "user":
            mass = float(m.sum())
        else:
            assert X is not None
            mass = float(X[m].sum())
        if mass > 0:
            w[m] = 1.0 / mass
    w[labels < 0] = 0.0
    # scale so the mean weight over included users is 1: keeps lam on the same footing as the
    # unweighted fit, since G scales linearly with the weights.
    inc = labels >= 0
    w[inc] = w[inc] * float(inc.sum()) / float(w[inc].sum())
    return w


def _to(t: torch.Tensor) -> torch.Tensor:
    return t if DEVICE.type == "cpu" else t.to(DEVICE)


def fit_pooled(X: torch.Tensor, lam: float) -> torch.Tensor:
    """EASE, on DEVICE when one is set. `device_gate` checks the two agree before any use."""
    if DEVICE.type == "cpu":
        return ease_B(X, lam)
    return ease_B(_to(X), lam).cpu()


def fit_local(Xr: torch.Tensor, B0: torch.Tensor, lam: float, mu: float) -> torch.Tensor:
    if DEVICE.type == "cpu":
        return ease_region_shrunk_B(Xr, B0, lam, mu)
    return rc._shrunk_B_dev(_to(Xr), _to(B0), lam, mu).cpu()


def fit_balanced(X: torch.Tensor, w: torch.Tensor, lam: float) -> torch.Tensor:
    if DEVICE.type == "cpu":
        return ease_B_weighted(X, w, lam)
    return ease_B_weighted(_to(X), _to(w), lam).cpu()


def device_gate() -> None:
    """A GPU fit that does not equal the CPU library fit is not the same estimator."""
    if DEVICE.type == "cpu":
        return
    gen = torch.Generator().manual_seed(3)
    X = (torch.rand(600, 200, generator=gen) < 0.1).double()
    Xr = X.clone()
    Xr[300:] = 0.0
    B0 = ease_B(X, 15.0)
    d = float((B0 - fit_pooled(X, 15.0)).abs().max())
    assert d < 1e-9, d
    for mu in (0.0, 10.0, 1e4):
        d = max(d, float((ease_region_shrunk_B(Xr, B0, 15.0, mu)
                          - fit_local(Xr, B0, 15.0, mu)).abs().max()))
    w = torch.ones(600, dtype=torch.float64)
    d = max(d, float((ease_B_weighted(X, w, 15.0) - fit_balanced(X, w, 15.0)).abs().max()))
    assert d < 1e-9, d
    print("  device gate: %s fits equal the CPU library fits to %.1e  OK" % (DEVICE, d))


def fit_gate() -> None:
    gen = torch.Generator().manual_seed(11)
    X = (torch.rand(500, 40, generator=gen) < 0.15).double()
    a = ease_B(X, 15.0)
    b = ease_B_weighted(X, torch.ones(500, dtype=torch.float64), 15.0)
    d = float((a - b).abs().max())
    assert d < 1e-10, d
    print("  fit gate: weighted EASE at w = 1 equals ease_B to %.1e  OK" % d)


# -------------------------------------------------------------------------------- one seed
def run_seed(g, labels: torch.Tensor, names: List[str], seed: int,
             lam_fixed: float, central_only: bool,
             within_group_bands: bool = False, split_unit: str = 'auto') -> Tuple[dict, dict]:
    nU, nI = int(g["user"].num_nodes), int(g["food"].num_nodes)
    G = len(names)
    ei = g[("user", "eats", "food")].edge_index
    eli = g[("user", "eats", "food")].edge_label_index
    _ru.SPLIT_UNIT = choose_split_unit(ei, nI, split_unit)
    tr, va, te, ptr, ntr, *_ = split_data_new(ei, eli, seed=seed)
    receipt = split_receipt(tr, va, te, nI, _ru.SPLIT_UNIT, seed)
    X = _binary_X(nU, nI, tr)
    ev = UserEval(nI, [ptr, ntr])

    prof = X.sum(1)                                     # train interactions per user
    ideg = torch.bincount(tr[1], minlength=nI).float()  # global item train degree
    q = torch.quantile(ideg[ideg > 0], torch.tensor([1 / 3, 2 / 3], dtype=ideg.dtype))
    bands = torch.bucketize(ideg, q)                    # 0 rare, 1 mid, 2 common

    gu = [torch.nonzero(labels == r).flatten() for r in range(G)]
    va_r = [rc.sub(va, u) for u in gu]
    te_r = [rc.sub(te, u) for u in gu]
    Xr = [_binary_X(nU, nI, rc.sub(tr, u)) for u in gu]
    # --within-group-bands: an item's tercile by its training degree INSIDE the group, so an
    # item rare everywhere but common in one state is scored as common there. Items with no
    # within-group training degree land in band 0, as zero-degree items do under the global cut.
    if within_group_bands:
        bands_r = []
        for r in range(G):
            dr = torch.bincount(rc.sub(tr, gu[r])[1], minlength=nI).float()
            qr = torch.quantile(dr[dr > 0], torch.tensor([1 / 3, 2 / 3], dtype=dr.dtype))
            bands_r.append(torch.bucketize(dr, qr))
    else:
        bands_r = [bands] * G

    def score_rows(users: torch.Tensor, Xsrc: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        return (_to(Xsrc[users].float()) @ _to(B.float())).cpu()

    def val_macro(Bs: List[torch.Tensor], Xsrcs: List[torch.Tensor]) -> float:
        """macro-over-groups validation NDCG@20 for a per-group list of (B, X source)."""
        vals = []
        for r in range(G):
            users = torch.unique(va_r[r][0].long())
            R = ev.mask_rows(score_rows(users, Xsrcs[r], Bs[r]), users)
            vals.append(nanmean(ev.per_user(R, users, va_r[r], (KSEL,))["ndcg@20"]))
        return float(np.mean(vals))

    rec: Dict[str, object] = {"seed": seed, "n_users": nU, "n_items": nI,
                              "groups": names, "group_sizes": [int(u.numel()) for u in gu],
                              "split_receipt": receipt}
    peruser: Dict[str, np.ndarray] = {}
    t0 = time.time()

    # ---- pooled EASE: lambda tuned on macro validation NDCG over the shared grid ----------
    pooled: Dict[float, torch.Tensor] = {}
    pooled_val: Dict[str, float] = {}
    for lam in LAMS:
        pooled[lam] = fit_pooled(X, lam)
        pooled_val["%g" % lam] = val_macro([pooled[lam]] * G, [X] * G)
    lam_pool = max(LAMS, key=lambda l: pooled_val["%g" % l])
    rec["pooled_val_curve"], rec["lam_pooled"] = pooled_val, lam_pool

    # the inherited operating point, kept so the gate and the published table stay comparable
    B0_fixed = pooled[lam_fixed] if lam_fixed in pooled else fit_pooled(X, lam_fixed)
    rec["lam_fixed"] = lam_fixed

    if central_only:
        models = {"global": ([B0_fixed] * G, [X] * G)}
    else:
        models = {}
        # ---- balanced pooled EASE, both mass definitions, same lambda grid ---------------
        for mode in ("user", "edge"):
            w = balanced_weights(labels, G, mode, X)
            bv, bb, bl = -1.0, None, None
            curve = {}
            for lam in LAMS:
                B = fit_balanced(X, w, lam)
                v = val_macro([B] * G, [X] * G)
                curve["%g" % lam] = v
                if v > bv:
                    bv, bb, bl = v, B, lam
            rec["balpool_%s_val_curve" % mode] = curve
            rec["lam_balpool_%s" % mode] = bl
            models["balpool_%s" % mode] = ([bb] * G, [X] * G)
        models["global"] = ([B0_fixed] * G, [X] * G)
        models["global_tuned"] = ([pooled[lam_pool]] * G, [X] * G)

    # ---- per-group models ------------------------------------------------------------------
    sel: Dict[str, object] = {}
    mu0_B: List[Optional[torch.Tensor]] = [None] * G
    shr_B: List[Optional[torch.Tensor]] = [None] * G
    mu0t_B: List[Optional[torch.Tensor]] = [None] * G
    shrt_B: List[Optional[torch.Tensor]] = [None] * G
    logo_B: List[Optional[torch.Tensor]] = [None] * G
    mix_R: List[Optional[torch.Tensor]] = [None] * G
    n_val_evals = {"pooled": len(LAMS)}

    for r in range(G):
        users_v = torch.unique(va_r[r][0].long())
        Rg = ev.mask_rows(score_rows(users_v, X, B0_fixed), users_v)
        v_glob = nanmean(ev.per_user(Rg, users_v, va_r[r], (KSEL,))["ndcg@20"])

        def val_of(B: torch.Tensor, Xsrc: torch.Tensor) -> float:
            R = ev.mask_rows(score_rows(users_v, Xsrc, B), users_v)
            return nanmean(ev.per_user(R, users_v, va_r[r], (KSEL,))["ndcg@20"])

        # independent local fit at the inherited lambda, and the shrunk fit over the mu grid
        mu0_B[r] = fit_local(Xr[r], B0_fixed, lam_fixed, 0.0)
        best_mu, best_v, best_B = None, v_glob, None
        for mu in MUS:
            B = fit_local(Xr[r], B0_fixed, lam_fixed, mu)
            v = val_of(B, Xr[r])
            if v > best_v:
                best_mu, best_v, best_B = mu, v, B
        shr_B[r] = best_B                                   # None = validation kept the pooled model
        sel.setdefault("mu", []).append(best_mu)

        if not central_only:
            # symmetric tuning: the local ridge gets exactly the grid the pooled ridge got
            bl, bv, bB = None, -1.0, None
            _ = DOUBLE_GRID
            for lam in LAMS:
                B = fit_local(Xr[r], B0_fixed, lam, 0.0)
                v = val_of(B, Xr[r])
                if v > bv:
                    bl, bv, bB = lam, v, B
            mu0t_B[r], _ = bB, bl
            sel.setdefault("lam_local", []).append(bl)

            # shrunk with both knobs on the shared grids
            bl2, bm2, bv2, bB2 = None, None, v_glob, None
            for lam in (LAMS if DOUBLE_GRID else []):
                for mu in MUS:
                    B = fit_local(Xr[r], pooled[lam], lam, mu)
                    v = val_of(B, Xr[r])
                    if v > bv2:
                        bl2, bm2, bv2, bB2 = lam, mu, v, B
            shrt_B[r] = bB2
            sel.setdefault("lam_shrunk", []).append(bl2)
            sel.setdefault("mu_shrunk", []).append(bm2)

            # leave-one-group-out shrinkage target
            keep = torch.ones(nU, dtype=torch.bool)
            keep[gu[r]] = False
            B0_r = fit_pooled(X * keep.unsqueeze(1).double(), lam_fixed)
            bmL, bvL, bBL = None, v_glob, None
            for mu in MUS:
                B = fit_local(Xr[r], B0_r, lam_fixed, mu)
                v = val_of(B, Xr[r])
                if v > bvL:
                    bmL, bvL, bBL = mu, v, B
            logo_B[r] = bBL
            sel.setdefault("mu_logo", []).append(bmL)

            # additive mixture on the raw scores, weight g on the pooled model
            R_mu0_v = score_rows(users_v, Xr[r], mu0_B[r])
            R_g_v = score_rows(users_v, X, B0_fixed)
            bg, mv = 1.0, v_glob
            for gg in sorted(GS, reverse=True):
                if gg == 1.0:
                    continue
                R = ev.mask_rows(gg * R_g_v + (1.0 - gg) * R_mu0_v, users_v)
                v = nanmean(ev.per_user(R, users_v, va_r[r], (KSEL,))["ndcg@20"])
                if v > mv:
                    bg, mv = gg, v
            mix_R[r] = bg
            sel.setdefault("g_mix", []).append(bg)

    if not central_only:
        n_val_evals.update({"balpool": len(LAMS), "local_mu0": len(LAMS),
                            "shrunk_mu_only": len(MUS), "shrunk_both": len(LAMS) * len(MUS) if DOUBLE_GRID else 0,
                            "logo": len(MUS), "mixture": len(GS) - 1})
    rec["selections"], rec["n_val_evals_per_group"] = sel, n_val_evals

    # ---- test evaluation, per user ----------------------------------------------------------
    def eval_named(name: str, Bs: List[Optional[torch.Tensor]], Xsrcs: List[torch.Tensor],
                   fallback_B: torch.Tensor, fallback_X: torch.Tensor) -> None:
        cols: Dict[str, List[np.ndarray]] = {}
        uids: List[np.ndarray] = []
        for r in range(G):
            users = torch.unique(te_r[r][0].long())
            B = Bs[r] if Bs[r] is not None else fallback_B
            Xs = Xsrcs[r] if Bs[r] is not None else fallback_X
            R = ev.mask_rows(score_rows(users, Xs, B), users)
            m = ev.per_user(R, users, te_r[r], KS, item_strata=bands_r[r])
            for k, v in m.items():
                cols.setdefault(k, []).append(v)
            if name == "global":
                uids.append(users.numpy())
        for k, v in cols.items():
            peruser["%s|%s" % (name, k)] = np.concatenate(v)
        if uids:
            peruser["_user_id"] = np.concatenate(uids)
            peruser["_group"] = np.concatenate(
                [np.full(len(u), r) for r, u in enumerate(uids)])
            peruser["_profile"] = prof[torch.tensor(peruser["_user_id"])].numpy()

    for name, (Bs, Xs) in models.items():
        eval_named(name, list(Bs), list(Xs), Bs[0], Xs[0])
    if not central_only:
        eval_named("mu0", mu0_B, Xr, B0_fixed, X)
        eval_named("shrunk", shr_B, Xr, B0_fixed, X)
        eval_named("mu0_tuned", mu0t_B, Xr, B0_fixed, X)
        if DOUBLE_GRID:
            eval_named("shrunk_tuned", shrt_B, Xr, B0_fixed, X)
        eval_named("logo", logo_B, Xr, B0_fixed, X)
        # the mixture needs both score matrices, so it is evaluated on its own
        cols: Dict[str, List[np.ndarray]] = {}
        for r in range(G):
            users = torch.unique(te_r[r][0].long())
            gg = float(mix_R[r])
            R = ev.mask_rows(gg * score_rows(users, X, B0_fixed)
                             + (1.0 - gg) * score_rows(users, Xr[r], mu0_B[r]), users)
            m = ev.per_user(R, users, te_r[r], KS, item_strata=bands_r[r])
            for k, v in m.items():
                cols.setdefault(k, []).append(v)
        for k, v in cols.items():
            peruser["mix|%s" % k] = np.concatenate(v)
    else:
        eval_named("mu0", mu0_B, Xr, B0_fixed, X)
        eval_named("shrunk", shr_B, Xr, B0_fixed, X)

    rec["seconds"] = time.time() - t0
    return rec, peruser


# ---------------------------------------------------------------------------------- the gate
def gate_against_driver(rec: dict, peruser: Dict[str, np.ndarray]) -> float:
    """Seed 42 macro means for global / mu0 / shrunk must equal the stored driver artefact."""
    p = ROOT / "logs" / "region_controls" / "region_controls_region.json"
    art = json.loads(p.read_text())
    row42 = [s for s in art["runs"] if s["seed"] == 42][0]["rows"]
    grp = peruser["_group"]
    dev = 0.0
    for name, key in (("global", "test_ndcg_global@20"), ("mu0", "test_ndcg_mu0@20"),
                      ("shrunk", "test_ndcg_shrunk@20")):
        v = peruser["%s|ndcg@20" % name]
        for r, row in enumerate(row42):
            mine = nanmean(v[grp == r])
            dev = max(dev, abs(mine - float(row[key])))
    assert dev < REPRO_TOL, "seed-42 reproduction off by %.2e (tol %.0e)" % (dev, REPRO_TOL)
    print("  gate: seed-42 global/mu0/shrunk reproduce %s to %.2e  OK" % (p.name, dev))
    return dev


# ---------------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--arm", default="benchmark_nnmb_tag_culture")
    ap.add_argument("--partition", default="region")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--lam", type=float, default=15.0, help="the inherited operating point")
    ap.add_argument("--min-per-group", type=int, default=300)
    ap.add_argument("--central-only", action="store_true",
                    help="pooled, independent local and shrunk only -- the three columns "
                         "the reproduction gate checks; used for sensitivity arms")
    ap.add_argument("--subject-zip", default=None,
                    help="path to the archived deposit, for the independent label check")
    ap.add_argument("--graph-dir", default=None, help="directory holding <arm>.pt; default processed_data/")
    ap.add_argument("--device", default="cpu",
                    help="device for closed-form fits and scoring; ranking metrics use the CPU")
    ap.add_argument("--no-double-grid", action="store_true",
                    help="skip the lambda x mu grid, which dominates the cost on wide catalogues")
    ap.add_argument("--tag", default="")
    ap.add_argument("--within-group-bands", action="store_true",
                    help="cut the item-frequency terciles by within-group training degree "
                         "instead of global degree (only the *_itemband* columns change)")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--split-unit", choices=['auto', 'edge', 'pair'], default='auto')
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    global OUT
    if args.out_dir:
        OUT = Path(args.out_dir)
        if not OUT.is_absolute():
            OUT = ROOT / OUT
    OUT.mkdir(parents=True, exist_ok=True)

    global DEVICE, DOUBLE_GRID
    DEVICE = torch.device(args.device)
    DOUBLE_GRID = not args.no_double_grid
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    if args.subject_zip:
        rc.SUBJECT_ZIP = Path(args.subject_zip)
    fit_gate()
    device_gate()
    gdir = Path(args.graph_dir) if args.graph_dir else (ROOT / "processed_data")
    if not gdir.is_absolute():
        gdir = ROOT / gdir
    g = torch.load(gdir / ("%s.pt" % args.arm), weights_only=False)
    labels, names, meta = rc.make_partition(g, args.partition, args.arm, args.min_per_group,
                                            manifest_dir=gdir)
    print("%s / %s: %d groups, %d users\n" % (args.arm, args.partition, len(names),
                                              int((labels >= 0).sum())))

    runs, arrays = [], {}
    for seed in args.seeds:
        print("  === seed %d ===" % seed, flush=True)
        rec, pu = run_seed(g, labels, names, seed, args.lam, args.central_only,
                           args.within_group_bands, args.split_unit)
        if seed == 42 and args.partition == "region" and args.arm == "benchmark_nnmb_tag_culture" \
                and args.graph_dir is None and rec['split_receipt']['unit'] == 'edge':
            rec["gate_dev"] = gate_against_driver(rec, pu)
        runs.append(rec)
        for k, v in pu.items():
            arrays["s%d|%s" % (seed, k)] = v
        grp = pu["_group"]
        line = []
        for name in ("global", "balpool_user", "mu0", "shrunk", "mix", "logo"):
            key = "%s|ndcg@20" % name
            if key in pu:
                line.append("%s %.5f" % (name, float(np.mean(
                    [nanmean(pu[key][grp == r]) for r in range(len(names))]))))
        print("    macro: " + "  ".join(line), flush=True)
        print("    %.1f s" % rec["seconds"], flush=True)
        seed_stem = "suite_%s_%s_s%d%s" % (args.arm, args.partition, seed,
                                              ('_' + args.tag) if args.tag else '')
        (OUT / (seed_stem + '.json')).write_text(json.dumps(rec, indent=1))
        np.savez_compressed(OUT / (seed_stem + '.npz'), **pu)

    tag = ("_" + args.tag) if args.tag else ""
    jp = OUT / ("suite_%s_%s%s.json" % (args.arm, args.partition, tag))
    np_p = OUT / ("suite_%s_%s%s.npz" % (args.arm, args.partition, tag))
    sources = [Path(__file__), ROOT / 'setup/evaluation_protocol.py',
               ROOT / 'code/RCSYS_utils.py', ROOT / 'code/linear_bases.py',
               ROOT / 'code/ranking_metrics.py', ROOT / 'setup/run_region_controls.py']
    jp.write_text(json.dumps({"meta": meta, "lams": LAMS, "mus": MUS,
                              "protocol": "conference-pair-isolated-v1",
                              "arguments": vars(args), "double_grid": DOUBLE_GRID,
                              "graph_sha256": hashlib.sha256((gdir / (args.arm + '.pt')).read_bytes()).hexdigest(),
                              "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                              "arm": args.arm, "partition": args.partition,
                              "seeds": args.seeds, "runs": runs}, indent=1))
    np.savez_compressed(np_p, **arrays)
    print("\n-> %s\n-> %s" % (jp, np_p))
    return 0


if __name__ == "__main__":
    sys.exit(main())
