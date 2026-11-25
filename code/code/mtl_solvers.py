"""Multi-task gradient combination methods for the MOPI-HFRS objective. (E1)

    from mtl_solvers import combine, METHODS

WHY THIS EXISTS
    `RCSYS_utils.pareto_loss` computes per-task gradients for {bpr, sim, health} and combines
    them with exactly one rule: Sener & Koltun's Frank-Wolfe min-norm solver (MGDA). The
    published paper reports that one method and compares it to nothing. This module makes the
    combination rule a parameter so the multi-objective claim can be tested rather than
    assumed.

TWO INTEGRATION SHAPES, AND THEY ARE NOT INTERCHANGEABLE
    Some methods produce WEIGHTS over the losses (alpha_i, then loss = sum alpha_i * L_i and a
    single backward). Others produce a COMBINED GRADIENT directly and must be written into
    `param.grad`. Returning the wrong shape silently changes the optimiser's step, so
    `combine()` always returns the pair (weights, grad) with exactly one of them not None, and
    the caller must handle both.

BIT-IDENTITY OF THE INCUMBENT
    `method='mgda'` reproduces the incumbent path exactly -- same l2 gradient normalisation,
    same FW solver, same application of the weights to the UNNORMALISED losses. Any change in
    a reported number under 'mgda' is a bug in this module, not a finding. `setup/`'s
    acceptance test pins this.

THE BASELINE THAT MUST BE IN THE COMPARISON
    `method='equal'` -- fixed uniform weights, no solver at all. The MTL literature repeatedly
    finds unitary scalarisation competitive with sophisticated balancing, so a four-way
    comparison that omits it is not a test. If MGDA does not beat 'equal' on this problem,
    that is a finding about the audited system's central claim, and it is the cheapest
    possible way to learn it.
"""

from __future__ import annotations

import torch

from min_norm_solvers import MinNormSolver, gradient_normalizers

METHODS = ("mgda", "equal", "pcgrad", "cagrad")


# ------------------------------------------------------------------ flat helpers
def _flatten(gs):
    """list[Tensor] -> 1-D Tensor. Shapes are recovered by _unflatten."""
    return torch.cat([g.reshape(-1) for g in gs])


def _unflatten(v, like):
    out, i = [], 0
    for g in like:
        n = g.numel()
        out.append(v[i:i + n].view_as(g))
        i += n
    assert i == v.numel(), "flat/unflat length mismatch: %d vs %d" % (i, v.numel())
    return out


# ------------------------------------------------------------------ the methods
def _mgda(grads, losses, tasks):
    """The incumbent, unchanged. Returns weights, never a gradient."""
    gn = gradient_normalizers(grads, losses, "l2")
    gs = {t: [g / gn[t].to(g.device) for g in grads[t]] for t in tasks}
    sol, _ = MinNormSolver.find_min_norm_element_FW([gs[t] for t in tasks])
    return {t: float(sol[i]) for i, t in enumerate(tasks)}, None


def _equal(grads, losses, tasks):
    """Unitary scalarisation. No solver. The baseline the comparison needs."""
    w = 1.0 / len(tasks)
    return {t: w for t in tasks}, None


def _pcgrad(grads, losses, tasks):
    """Yu et al., Gradient Surgery for Multi-Task Learning (PCGrad).

    For each task i, project g_i onto the normal plane of g_j whenever they conflict
    (dot < 0), for every other task j in random order, then sum the projected gradients.
    Returns a combined GRADIENT.
    """
    flat = {t: _flatten(grads[t]).clone() for t in tasks}
    out = {}
    for i in tasks:
        g = flat[i].clone()
        order = [t for t in tasks if t != i]
        perm = torch.randperm(len(order)).tolist()
        for k in perm:
            j = order[k]
            gj = flat[j]
            dot = torch.dot(g, gj)
            if dot < 0:
                g = g - dot / (gj.norm() ** 2 + 1e-12) * gj
        out[i] = g
    combined = torch.stack([out[t] for t in tasks], dim=0).sum(dim=0)
    return None, _unflatten(combined, grads[tasks[0]])


def _cagrad(grads, losses, tasks, c=0.5, iters=20, lr=10.0):
    """Liu et al., Conflict-Averse Gradient descent (CAGrad).

    Finds w on the simplex minimising  F(w) = g_w . g_0 + phi * ||g_w||, where g_0 is the
    average gradient and phi = c * ||g_0||, then returns  g_0 + (phi / ||g_w||) * g_w.
    Solved by projected gradient ascent on w, which is the reference implementation's
    approach. Returns a combined GRADIENT.
    """
    G = torch.stack([_flatten(grads[t]) for t in tasks], dim=0)   # (T, P)
    g0 = G.mean(dim=0)
    g0_norm = g0.norm()
    GG = G @ G.t()                                                # (T, T)
    T = len(tasks)

    w = torch.full((T,), 1.0 / T, dtype=G.dtype)
    phi = c * g0_norm + 1e-12
    for _ in range(iters):
        gw_norm = torch.sqrt(torch.clamp(w @ GG @ w, min=1e-12))
        # d/dw [ w'GG 1/T + phi * sqrt(w'GG w) ]
        grad_w = GG.mean(dim=1) + phi * (GG @ w) / gw_norm
        w = w - lr * grad_w
        # project onto the simplex
        u, _ = torch.sort(w, descending=True)
        css = torch.cumsum(u, dim=0)
        rho = torch.nonzero(u * torch.arange(1, T + 1, dtype=u.dtype) > (css - 1),
                            as_tuple=False)[-1, 0]
        theta = (css[rho] - 1) / (rho + 1).to(u.dtype)
        w = torch.clamp(w - theta, min=0.0)

    gw = (w.unsqueeze(1) * G).sum(dim=0)
    gw_norm = gw.norm() + 1e-12
    combined = g0 + (phi / gw_norm) * gw
    return None, _unflatten(combined, grads[tasks[0]])


_DISPATCH = {"mgda": _mgda, "equal": _equal, "pcgrad": _pcgrad, "cagrad": _cagrad}


def combine(grads, losses, tasks, method="mgda"):
    """Combine per-task gradients.

    Parameters
    ----------
    grads  : dict[str, list[Tensor]]  per-task, per-parameter gradients (detached)
    losses : dict[str, Tensor]        per-task scalar losses
    tasks  : sequence[str]            fixed task order -- MUST be stable across calls
    method : one of METHODS

    Returns
    -------
    (weights, combined_grad) -- exactly one is not None.
      weights       : dict[str, float]  caller forms sum w_i * L_i and backwards once
      combined_grad : list[Tensor]      caller writes these into param.grad directly
    """
    if method not in _DISPATCH:
        raise ValueError("unknown mtl method %r; expected one of %s" % (method, METHODS))
    tasks = tuple(tasks)
    return _DISPATCH[method](grads, losses, tasks)
