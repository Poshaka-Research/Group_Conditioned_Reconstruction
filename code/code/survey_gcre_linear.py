"""Exact row-space solve for the inherited pooled-target reconstruction objective."""
import torch
def row_space_shrunk(X,B0,lam,mu):
    a=float(lam+mu);n,m=X.shape
    A=X@X.T;A.diagonal().add_(a);L=torch.linalg.cholesky(A)
    if mu:
        rhs=torch.cat([X,X@B0],dim=1);solution=torch.cholesky_solve(rhs,L)
        H=X.T@solution[:,:m]
        C=H+(mu/a)*(B0-X.T@solution[:,m:])
    else:
        H=X.T@torch.cholesky_solve(X,L);C=H.clone()
    diagonal_P=((1-H.diagonal())/a).clamp_min(1e-12)
    correction=C.diagonal()/(a*diagonal_P)
    B=C+H*correction[None,:];B.fill_diagonal_(0)
    return B
