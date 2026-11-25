"""Linear item-item bases: EASE, ELSA, a SANSA-inspired surrogate, and ablations.

    from linear_bases import build_base
    U, I = build_base("ease", nU, nI, train_edge_index, lam=10.0)

WHY
    EASE (Steck, WWW 2019) beats both the popularity list and this project's repaired GNN on
    both arms. Two questions follow, and both are certain at a journal: *"why not the newer
    linear models?"* and *"does your reranker only look good because your base is bad?"*

    Every base here reaches the reranker through an IDENTICAL code path -- (X, B.T) reproduces
    the score matrix X @ B exactly, so `slate_rerank.py` is unchanged and any difference is
    attributable to the base and to nothing else.

THE BASES

    ease     Steck, WWW 2019, 10.1145/3308558.3313710. Exact closed form.

    elsa     Vancura, Alves, Kasalicky & Kordik, RecSys '22, 10.1145/3523227.3551482.
             **The published algorithm**, implemented from `recombee/ELSA`, `elsa/elsa.py`:
             B = A A^T - I, rows of A L2-normalised, A trained by NAdam(lr=0.1) on an NMSE
             reconstruction loss, Xavier-uniform init, 20 epochs.

             NOT an approximation of EASE -- it optimises its own objective, so it can in
             principle beat EASE, and `lowrank` neither reproduces nor bounds it.

             ⚠️ NOT the `elsa` package on PyPI, which is `pyvec/elsa`, "Helper module for
             Frozen-Flask based websites". A pure name collision; `pip install elsa` would
             silently install a web tool.

    sansa    Historical configuration alias for a SANSA-inspired dense-inverse surrogate.
             The published method is Spisak et al., RecSys '23, 10.1145/3604915.3608827.
             This implementation forms an exact dense triangular inverse, prunes entries
             per column, then forms B. It does not implement the reference UMR procedure.
             Factor residuals do not bound held-out ranking accuracy; this variant cannot
             establish an accuracy ceiling for published SANSA. The density parameter
             controls retained entries per inverse-factor column, not final B density.

    lowrank  Rank-d truncated SVD of EASE's B. An ablation, not a published method: it asks
             whether EASE's own solution is low-rank at this catalogue size.

    sparse   Top-k per column of EASE's B. Also an ablation, and **distinct from `sansa`**:
             SANSA sparsifies L^-1 and then forms B, which leaves B far denser than
             sparsifying B directly -- measured at density 0.5, B keeps 2,428 of 2,450
             nonzeros. Sparsifying the wrong factor would measure the wrong thing.

    dlae     Steck, NeurIPS 2020, Eq. (3)/(5). Dropout-weighted L2, no diagonal constraint.
    edlae    Steck, NeurIPS 2020, Eq. (7)-(9). Dropout-weighted L2 WITH the zero diagonal.
    rlae     Moon, Kim & Lee, SIGIR '23, 10.1145/3539618.3591704, Eq. (20)-(22). Zero-diagonal
             equality relaxed to diag(B) <= xi.
    rdlae    Same paper, Eq. (23)-(25): the relaxation on top of the dropout weighting.
             These four change the OBJECTIVE or CONSTRAINT and stay closed form; they are the
             group section 2.8 separates from the construction-variants above (R-13).

CORRECTNESS GATES (`tests/test_linear_bases.py`)
    Every approximation must reduce to its exact form at its trivial setting: full rank,
    k = n_items, density = 1.0. An approximation that does not converge to the thing it
    approximates is not measuring what it claims.
"""

from __future__ import annotations

import numpy as np
import torch


def _binary_X(num_users: int, num_items: int, train_edge_index) -> torch.Tensor:
    """Binary user-item matrix. Binary, not multiset: the NHANES arm is a multiset of eating
    events with 27.87% duplicate (user, food) pairs, and a frequency-weighted X would make any
    comparison against a popularity baseline circular."""
    X = torch.zeros(num_users, num_items, dtype=torch.float64)
    if train_edge_index is not None and train_edge_index.numel():
        e = train_edge_index.cpu()
        X[e[0].long(), e[1].long()] = 1.0
    return X


def ease_B(X: torch.Tensor, lam: float) -> torch.Tensor:
    """EASE's closed form. B_ij = -P_ij / P_jj for i != j, B_jj = 0, with P = (X'X + lam I)^-1."""
    G = X.T @ X
    G.diagonal().add_(float(lam))
    P = torch.linalg.inv(G)
    B = -P / torch.diagonal(P).unsqueeze(0)
    B.fill_diagonal_(0.0)
    return B


# --------------------------------------------------------------------------- closed-form
# successors that change EASE's OBJECTIVE or CONSTRAINT (R-13, 2026-09-06). ELSA also has its
# own objective; the local SANSA surrogate changes the factor construction. These four remain
# closed form. Equation numbers refer to the two source papers so the code is checkable:
#
#   [S20]  Steck, "Autoencoders that don't overfit towards the Identity", NeurIPS 2020.
#          https://proceedings.neurips.cc/paper/2020/hash/e33d974aae13e4d877477d51d8bafdc4-Abstract.html
#   [M23]  Moon, Kim & Lee, "It's Enough: Relaxing Diagonal Constraints in Linear Autoencoders
#          for Recommendation", SIGIR 2023, DOI 10.1145/3539618.3591704.
#
# Both papers regularise with a DIAGONAL weight matrix in place of EASE's scalar lam:
#
#     Lambda = p/(1-p) * dMat(diag(X'X)) + lam I                         [M23] Eq. (8)-(9) text,
#                                                                           Eq. (23) text
#
# [S20] Eq. (4) writes Lambda without the "+ lam I" (dropout only, q = 1-p). The "+ lam I" form is
# [M23]'s, and it is the one used here because it is what makes p -> 0 recover EASE exactly: at
# p = 0, Lambda = lam I and every closed form below collapses to EASE's. Without lam the p -> 0
# limit is a singular Gramian, not EASE. The dropout part is per INPUT feature i, so the penalty
# on B_ij is weighted by Lambda_ii (row i), which is why Lambda multiplies B from the left in
# ||Lambda^{1/2} B||_F^2 and why (X'X + Lambda) appears in every stationarity condition.


def dropout_lambda(X: torch.Tensor, lam: float, drop_p: float) -> torch.Tensor:
    """Diagonal of Lambda = p/(1-p) * diag(X'X) + lam, as a vector of length n_items.

    [M23] Eq. (8)-(9) text; [S20] Eq. (4) is the lam = 0 case. diag(X'X)_i is item i's train
    count on a binary X, so the dropout term shrinks popular items more, which [S20] Sec. 3.2
    names as the difference between dropout and weight decay.
    """
    if not (0.0 <= drop_p < 1.0):
        raise ValueError("drop_p must be in [0, 1); got %r" % drop_p)
    d = torch.diagonal(X.T @ X)
    return (drop_p / (1.0 - drop_p)) * d + float(lam)


def dlae_B(X: torch.Tensor, lam: float, drop_p: float) -> torch.Tensor:
    """DLAE: dropout-denoising linear autoencoder, NO diagonal constraint. Closed form.

    OBJECTIVE   min_B ||X - XB||_F^2 + ||Lambda^{1/2} B||_F^2              [S20] Eq. (3), [M23] Eq. (8)
    SOLUTION    B = (X'X + Lambda)^-1 X'X = I - (X'X + Lambda)^-1 Lambda     [S20] Eq. (5), [M23] Eq. (9)

    The diagonal is NOT zero: [S20] Sec. 3.1 is the observation that dropout alone only penalises
    the identity, it does not prevent it. Kept as the unconstrained end of the family so that the
    constraint's contribution is measured rather than assumed. (Nothing downstream is inflated by
    the non-zero diagonal: `get_metrics` excludes train items before ranking, and X_ui = 0 for
    every unseen item, so B_ii never reaches a scored candidate.)
    """
    n = X.shape[1]
    Lam = dropout_lambda(X, lam, drop_p)
    G = X.T @ X
    M = G + torch.diag(Lam)
    P = torch.linalg.inv(M)
    return torch.eye(n, dtype=P.dtype) - P * Lam.unsqueeze(0)      # P @ dMat(Lam)


def edlae_B(X: torch.Tensor, lam: float, drop_p: float) -> torch.Tensor:
    """EDLAE with full emphasis: dropout-weighted L2 PLUS the zero-diagonal constraint. Closed form.

    OBJECTIVE   min_B ||X - XB||_F^2 + ||Lambda^{1/2} B||_F^2  s.t. diag(B) = 0
                                                                [S20] Eq. (7), [M23] Eq. (10)
    SOLUTION    B = I - C dMat(1 ./ diag(C)),  C = (X'X + Lambda)^-1
                                                                [S20] Eq. (8)-(9), [M23] Eq. (11)

    i.e. B_ij = -C_ij / C_jj off the diagonal, B_jj = 0: EASE's form with lam I replaced by
    Lambda. [S20] Eq. (6) is the general a >= b emphasis; b = 0 ("full emphasis") is the case
    that removes the diagonal entirely and is the only case with this closed form (Sec. 4.1.1).

    GATE  drop_p = 0 gives Lambda = lam I and this IS `ease_B(X, lam)`; `tests/test_linear_bases.py`
    pins the equality at p = 0 and the approach as p -> 0.
    """
    n = X.shape[1]
    Lam = dropout_lambda(X, lam, drop_p)
    G = X.T @ X
    C = torch.linalg.inv(G + torch.diag(Lam))
    d = torch.diagonal(C).clone().clamp_min(1e-12)
    B = torch.eye(n, dtype=C.dtype) - C / d.unsqueeze(0)
    B.fill_diagonal_(0.0)
    return B


def rdlae_B(X: torch.Tensor, lam: float, xi: float, drop_p: float = 0.0) -> torch.Tensor:
    """RDLAE / RLAE: the zero-diagonal EQUALITY relaxed to an INEQUALITY diag(B) <= xi. Closed form.

    OBJECTIVE   min_B ||X - XB||_F^2 + ||Lambda^{1/2} B||_F^2  s.t. diag(B) <= xi   [M23] Eq. (23)
    SOLUTION    B = I - P' dMat(diag(Lambda) + mu),  P' = (X'X + Lambda)^-1        [M23] Eq. (24)
                mu_j = 0                          if 1 - P'_jj Lambda_jj <= xi
                     = (1 - xi)/P'_jj - Lambda_jj  otherwise                        [M23] Eq. (25)

    The KKT multiplier mu_j is active only where the unconstrained (DLAE) diagonal 1 - P'_jj
    Lambda_jj would exceed xi; there it is set to pin B_jj = xi exactly. drop_p = 0 is RLAE,
    [M23] Eq. (20)-(22) (Lambda = lam I). Two theorems fix the endpoints and are the gates:
        xi >= 1  ->  mu = 0        ->  DLAE   ([M23] Theorem 4.1)
        xi  = 0  ->  mu = 1/P'_jj - Lambda_jj  ->  EDLAE  ([M23] Theorem 4.2)
    so the xi grid interpolates between "no constraint" and "EASE's constraint", and at
    drop_p = 0, xi = 0 this is `ease_B` exactly.
    """
    if xi < 0.0:
        raise ValueError("xi must be >= 0; got %r" % xi)
    n = X.shape[1]
    Lam = dropout_lambda(X, lam, drop_p)
    G = X.T @ X
    P = torch.linalg.inv(G + torch.diag(Lam))
    d = torch.diagonal(P).clone().clamp_min(1e-12)
    mu = ((1.0 - xi) / d - Lam).clamp_min(0.0)         # Eq. (25): active iff 1 - P_jj Lam_j > xi
    return torch.eye(n, dtype=P.dtype) - P * (Lam + mu).unsqueeze(0)


def rlae_B(X: torch.Tensor, lam: float, xi: float) -> torch.Tensor:
    """RLAE = RDLAE without dropout, [M23] Eq. (20)-(22). Kept as a named entry point so the
    model list in `setup/eval_bases.py` can carry the constraint relaxation on its own, separate
    from the dropout weighting."""
    return rdlae_B(X, lam, xi, drop_p=0.0)


def _truncate_rank(B: torch.Tensor, rank: int) -> torch.Tensor:
    """Rank-`rank` truncated SVD of B, with the zero diagonal restored.

    Tests a low-rank EASE ablation, not ELSA's objective. The diagonal is re-zeroed because
    truncation does not preserve it, and a non-zero diagonal lets the model reproduce its own
    input -- the constraint EASE exists to impose.
    """
    if rank >= min(B.shape):
        return B.clone()
    U, S, Vh = torch.linalg.svd(B, full_matrices=False)
    out = (U[:, :rank] * S[:rank]) @ Vh[:rank]
    out.fill_diagonal_(0.0)
    return out


def _truncate_sparse(B: torch.Tensor, k: int) -> torch.Tensor:
    """Keep the k largest-magnitude entries per column of B, zero the rest.

    Tests a sparse EASE ablation, not published SANSA. Per COLUMN, because B_ij = -P_ij/P_jj is column-scaled --
    a row-wise threshold would cut across the scaling and measure something else.
    """
    n = B.shape[0]
    if k >= n:
        return B.clone()
    out = torch.zeros_like(B)
    idx = B.abs().topk(k, dim=0).indices
    out.scatter_(0, idx, B.gather(0, idx))
    out.fill_diagonal_(0.0)
    return out


def elsa_B(X: torch.Tensor, rank: int, epochs: int = 20, lr: float = 0.1,
           seed: int = 42, verbose: bool = False) -> torch.Tensor:
    """ELSA's weight matrix, implemented from the reference source rather than approximated.

    Vancura, Alves, Kasalicky & Kordik, RecSys '22, DOI 10.1145/3523227.3551482.
    Algorithm read from `recombee/ELSA`, `elsa/elsa.py`:

        A = F.normalize(weights, dim=-1)          # L2, per item row
        return (x @ A) @ A.T - x                  # i.e. x @ (A A^T - I)

        loss = F.mse_loss(F.normalize(pred, dim=-1),
                          F.normalize(target, dim=-1))     # NMSE
        optimiser = torch.optim.NAdam(params, lr=0.1)
        init = Xavier uniform ;  default 20 epochs

    **This is ELSA's algorithm, not a proxy for it, and not the `elsa` package on PyPI.**
    That package is `pyvec/elsa`, "Helper module for Frozen-Flask based websites" -- a pure
    name collision, and `pip install elsa` would have silently installed a web tool. The
    recommender is not published under that name.

    ELSA is NOT an approximation of EASE's B: it optimises its own reconstruction objective
    directly. So it can in principle beat EASE, and the `lowrank` ablation does not bound it --
    a distinction worth keeping, because the two look similar and are not.
    """
    g = torch.Generator().manual_seed(seed)
    n_items = X.shape[1]
    W = torch.empty(n_items, rank, dtype=torch.float32)
    torch.nn.init.xavier_uniform_(W, generator=g)
    W = torch.nn.Parameter(W)
    opt = torch.optim.NAdam([W], lr=lr)
    Xf = X.float()
    for ep in range(epochs):
        opt.zero_grad()
        A = torch.nn.functional.normalize(W, dim=-1)
        pred = (Xf @ A) @ A.T - Xf
        loss = torch.nn.functional.mse_loss(
            torch.nn.functional.normalize(pred, dim=-1),
            torch.nn.functional.normalize(Xf, dim=-1), reduction="mean")
        loss.backward()
        opt.step()
        if verbose:
            print("    elsa epoch %2d  nmse %.6e" % (ep, float(loss)))
    with torch.no_grad():
        A = torch.nn.functional.normalize(W, dim=-1)
        B = (A @ A.T).double()
        B.fill_diagonal_(0.0)      # the -x term is exactly the -I; folding it in keeps every
                                   # base a pure item-item matrix scored as X @ B
    return B


def sansa_B(X: torch.Tensor, lam: float, density: float = 0.05) -> torch.Tensor:
    """SANSA-inspired dense-inverse surrogate; historical API name retained for replay.

    Spisak, Bartyzal, Hoskovec & Peska, RecSys '23, DOI 10.1145/3604915.3608827.
    Pipeline read from `glami/sansa`, `src/sansa/core/{factorizers,inverters}.py`:

        G = X'X + lam I  ->  Cholesky  G = L L'
        L_inv ~= approximate sparse inverse of L      (Schultz init, then UMR refinement,
                                                       dropped to `target_density`)
        P = L_inv' L_inv ~= G^-1
        B = -P / diag(P),  diag(B) = 0                (as EASE)

    This local variant replaces the reference inverse approximation with an exact dense
    triangular solve followed by per-column magnitude pruning:

        SANSA   = exact Cholesky -> APPROXIMATE sparse L^-1 -> sparsify -> B
        this    = exact Cholesky -> EXACT          L^-1     -> sparsify -> B

    No ranking-accuracy ordering follows from the inverse residual. Results from this
    variant must be labelled surrogate results and cannot bound published SANSA. Nominal
    density sets k = round(density * n) entries per factor column; triangular zeros can
    reduce realised factor density, and final B can be substantially denser.

    Note this is NOT `_truncate_sparse`. That sparsifies B; SANSA sparsifies L^-1 and then
    forms B from it, which yields a different and generally denser B at the same nominal
    density. Sparsifying the wrong factor would have measured the wrong thing.
    """
    n = X.shape[1]
    G = X.T @ X
    G.diagonal().add_(float(lam))
    L = torch.linalg.cholesky(G)                       # lower triangular, G = L L'
    L_inv = torch.linalg.solve_triangular(
        L, torch.eye(n, dtype=G.dtype), upper=False)   # exact, not iterated
    if density < 1.0:                                  # local per-column pruning of L^-1
        k = max(1, int(round(density * n)))
        keep = torch.zeros_like(L_inv, dtype=torch.bool)
        idx = L_inv.abs().topk(k, dim=0).indices
        keep.scatter_(0, idx, True)
        L_inv = L_inv * keep
    P = L_inv.T @ L_inv
    d = torch.diagonal(P).clone()
    d[d.abs() < 1e-12] = 1e-12                         # a fully-dropped column would divide by 0
    B = -P / d.unsqueeze(0)
    B.fill_diagonal_(0.0)
    return B


def ease_region_shrunk_B(X_r: torch.Tensor, B0: torch.Tensor, lam: float,
                         mu: float) -> torch.Tensor:
    """Per-region EASE, shrunk toward the global solution. Closed form. (Proposal A)

    OBJECTIVE, for a region r with interaction matrix X_r and global EASE solution B0:

        min_{B_r}  ||X_r - X_r B_r||_F^2 + lam ||B_r||_F^2 + mu ||B_r - B0||_F^2
        s.t.       diag(B_r) = 0

    MOTIVATION. Observed groups may have different item co-occurrence patterns. A pooled
    model and independent group models are useful endpoints; shrinkage interpolates between
    them and can reduce estimation variance in smaller groups. This motivation is not an
    empirical claim that pooled relevance is exhausted or independent fits always fail.

    DERIVATION.  Stationarity gives

        (X_r'X_r + (lam + mu) I) B_r = X_r'X_r + mu B0 - diagMat(nu)

    With G = X_r'X_r, M = G + (lam+mu) I, P = M^-1 and C = P (G + mu B0), imposing
    diag(B_r) = 0 fixes nu_j = C_jj / P_jj, hence

        B_r = C - P diagMat( diag(C) / diag(P) )

    ENDPOINTS, which are the correctness gates:
        mu -> infinity   B_r -> B0            (global EASE)
        mu = 0           independent per-region EASE

    This changes EASE's regularized objective through the group-specific data and target
    matrix B0. Observed group membership is a conditioning variable, not a direct measure
    of an individual's cultural preferences. ELSA also uses its own training objective.
    """
    n = X_r.shape[1]
    G = X_r.T @ X_r
    M = G + (lam + mu) * torch.eye(n, dtype=G.dtype)
    P = torch.linalg.inv(M)
    C = P @ (G + mu * B0)
    d = torch.diagonal(P).clone().clamp_min(1e-12)
    B = C - P * (torch.diagonal(C) / d).unsqueeze(0)
    B.fill_diagonal_(0.0)
    return B


def item_laplacian(side: torch.Tensor, knn: int = 20) -> torch.Tensor:
    """Normalised graph Laplacian of a kNN graph over item side-information.

    `side` is (n_items, d) -- nutrient flags, tag flags or a regional signature. Cosine
    similarity, symmetrised kNN graph, then L = I - D^-1/2 W D^-1/2. Sparsifying to kNN
    matters: a dense similarity graph makes L nearly rank-one and the penalty degenerates to a
    global shrinkage, which is what lambda already does.
    """
    S = torch.nn.functional.normalize(side.double(), dim=1)
    W = (S @ S.T).clamp_min(0.0)
    W.fill_diagonal_(0.0)
    n = W.shape[0]
    if knn < n:
        keep = torch.zeros_like(W, dtype=torch.bool)
        keep.scatter_(1, W.topk(knn, dim=1).indices, True)
        W = W * (keep | keep.T)                      # symmetrise: i~j if either picks the other
    d = W.sum(1).clamp_min(1e-9).pow(-0.5)
    return torch.eye(n, dtype=W.dtype) - d.unsqueeze(1) * W * d.unsqueeze(0)


def ease_structured_B(X: torch.Tensor, lam: float, L: torch.Tensor, gamma: float) -> torch.Tensor:
    """EASE with a graph-Laplacian penalty on the item-item weights. Still closed form.

    OBJECTIVE
        min_B  ||X - X B||_F^2  +  lam ||B||_F^2  +  gamma * tr(B' L B),   s.t. diag(B) = 0

    The third term penalises weight mass that disagrees with an item-item graph built from
    DOMAIN side-information -- nutrient flags, tags, regional signature -- rather than from
    interactions. It is the natural thing to try once the interaction axis is measured to be
    nearly exhausted (Gini 0.85; a 2019 linear model beating a 2025 GNN by 62%): if
    co-occurrence has run out, structure the model has not yet been told about is where any
    remaining signal must live.

    DERIVATION (so the implementation is checkable, not asserted)
        Stationarity:  (X'X + lam I + gamma L) B = X'X - diagMat(mu)
        Write M = X'X + lam I + gamma L,  P = M^-1,  and X'X = M - lam I - gamma L:
            B = I - lam P - gamma P L - P diagMat(mu)
        Imposing diag(B) = 0 gives mu_j = (1 - lam P_jj - gamma (PL)_jj) / P_jj, hence
            B_ij = delta_ij - lam P_ij - gamma (PL)_ij - P_ij mu_j

        At gamma = 0 the (PL) terms vanish and this collapses to B_ij = -P_ij / P_jj, which is
        EASE exactly. `tests/test_linear_bases.py` pins that.

    WHAT IT IS AND IS NOT
        This is OUR extension, not Steck's, and not ELSA's or SANSA's -- both of those change
        how B is CONSTRUCTED while solving the same problem. This changes the problem. It stays
        closed form, so it inherits EASE's freedom from optimisation nondeterminism, which is
        the property that made EASE the right comparator in the first place.

        **Kill condition, stated before the sweep: if gamma > 0 never beats gamma = 0 on
        validation, the side-information adds nothing over co-occurrence and that is the
        finding.** It would be a negative result about domain structure on this data, which is
        worth reporting and must not be tuned away.
    """
    n = X.shape[1]
    G0 = X.T @ X
    M = G0 + lam * torch.eye(n, dtype=G0.dtype) + gamma * L
    P = torch.linalg.inv(M)
    PL = P @ L
    d = torch.diagonal(P).clone().clamp_min(1e-12)
    mu = (1.0 - lam * d - gamma * torch.diagonal(PL)) / d
    B = torch.eye(n, dtype=P.dtype) - lam * P - gamma * PL - P * mu.unsqueeze(0)
    B.fill_diagonal_(0.0)
    return B


def itemknn_B(X: torch.Tensor, k: int) -> torch.Tensor:
    """Cosine item-item kNN, truncated to the k nearest neighbours per item.

    Kept bit-compatible with `setup/tuned_baselines.py:itemknn`, which produced the 0.12469
    NHANES figure already on disk, so the two are comparable rather than two implementations
    of the same name. In particular the truncation is per ROW (axis=1), which makes S
    asymmetric even though cosine similarity is not -- changing that would silently change the
    model.

    ItemKNN matters here because it is the OTHER classical baseline that beats this project's
    GNN (+34.7% ndcg on NHANES), and because it is not a linear autoencoder at all: if it also
    beats the GNN, the finding is about the data rather than about EASE's particular form.
    """
    Xc = X.float()
    norm = Xc.norm(dim=0, keepdim=True).clamp_min(1e-9)
    Xn = Xc / norm
    S = (Xn.T @ Xn).double()
    S.fill_diagonal_(0.0)
    n = S.shape[0]
    if k < n:
        keep = torch.zeros_like(S, dtype=torch.bool)
        idx = S.topk(k, dim=1).indices          # per ROW, as in tuned_baselines.py
        keep.scatter_(1, idx, True)
        S = S * keep
    return S


def build_base(kind: str, num_users: int, num_items: int, train_edge_index,
               lam: float = 10.0, rank: int = 256, topk: int = 64, device="cpu",
               elsa_epochs: int = 20, elsa_lr: float = 0.1, elsa_seed: int = 42,
               sansa_density: float = 0.05, knn_k: int = 200,
               side=None, gamma: float = 0.0, lap_knn: int = 20,
               drop_p: float = 0.0, xi: float = 0.0):
    """Return (users_emb, items_emb) whose dot product is the named model's score matrix.

    `get_metrics` and `slate_rerank` both compute `users_emb @ items_emb.T`, so writing
    users_emb = X and items_emb = B.T reproduces X @ B exactly and every base runs through the
    IDENTICAL downstream code path. That is the property that makes the comparison attributable.
    """
    X = _binary_X(num_users, num_items, train_edge_index)
    if kind == "structured":
        if side is None:
            raise ValueError("kind='structured' needs `side` (item side-information)")
        L = item_laplacian(side, knn=lap_knn)
        B = ease_structured_B(X, lam, L, gamma)
        return X.float().to(device), B.T.contiguous().float().to(device)
    if kind == "itemknn":
        B = itemknn_B(X, k=knn_k)
        return X.float().to(device), B.T.contiguous().float().to(device)
    if kind in ("dlae", "edlae", "rlae", "rdlae"):
        # The objective-changing successors (R-13). Same (X, B.T) contract as every other base.
        if kind == "dlae":
            B = dlae_B(X, lam, drop_p)
        elif kind == "edlae":
            B = edlae_B(X, lam, drop_p)
        elif kind == "rlae":
            B = rlae_B(X, lam, xi)
        else:
            B = rdlae_B(X, lam, xi, drop_p)
        return X.float().to(device), B.T.contiguous().float().to(device)
    if kind == "sansa":
        B = sansa_B(X, lam, density=sansa_density)
        return X.float().to(device), B.T.contiguous().float().to(device)
    if kind == "elsa":
        # ELSA is not derived from EASE's B -- it trains its own factor -- so it does not go
        # through ease_B at all.
        B = elsa_B(X, rank=rank, epochs=elsa_epochs, lr=elsa_lr, seed=elsa_seed)
        return X.float().to(device), B.T.contiguous().float().to(device)
    B = ease_B(X, lam)
    if kind == "ease":
        pass
    elif kind == "lowrank":
        B = _truncate_rank(B, rank)
    elif kind == "sparse":
        B = _truncate_sparse(B, topk)
    else:
        raise ValueError("unknown linear base %r (ease | structured | elsa | sansa | itemknn | "
                         "lowrank | sparse | dlae | edlae | rlae | rdlae)" % kind)
    return X.float().to(device), B.T.contiguous().float().to(device)


def save_emb(path, users_emb, items_emb) -> None:
    """Write the checkpoint format `slate_rerank.py` already loads: {user_emb, item_emb}."""
    torch.save({"user_emb": users_emb.cpu(), "item_emb": items_emb.cpu()}, path)
