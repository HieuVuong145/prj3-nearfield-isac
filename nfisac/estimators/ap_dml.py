"""Alternating-projection DML (Ziskind & Wax 1988) on the known-waveform cost.

Search space: a finite candidate set of (u, w) points (typically local windows around
coarse detections).  Each step maximises g([A_others, c]) over all candidates c with the
other targets fixed, using the vectorised Schur-complement scan of
:meth:`KnownXCost.conditional_scan`.

1. Sequential initialisation: targets are added one at a time (k = 1..K), each the best
   candidate given the ones already chosen.  Because the scan is conditional, a second
   target inside the main lobe of the first can still be picked (no MUSIC-style merge).
2. Cycles: each target is re-optimised with the others fixed, until no index changes.
   g never decreases (the current point is always in the candidate set).
"""
from __future__ import annotations

import numpy as np

from nfisac.estimators.refine_dml import KnownXCost


def ap_dml(
    cost: KnownXCost,
    u_cand: np.ndarray,
    w_cand: np.ndarray,
    K: int,
    n_cycles: int = 10,
    init_idx: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """Run AP-DML over a candidate set.

    Parameters
    ----------
    u_cand, w_cand : (Gc,) candidate coordinates
    K : number of targets
    init_idx : optional (K,) starting candidate indices (skips the sequential init)

    Returns
    -------
    idx : (K,) chosen candidate indices
    info : {"g_history": [...], "cycles": int}
    """
    C = cost.steer(u_cand, w_cand)
    if init_idx is None:
        idx: list[int] = []
        for _ in range(K):
            g = cost.conditional_scan(C[:, idx], C)
            if idx:
                g[idx] = -np.inf
            idx.append(int(np.argmax(g)))
    else:
        idx = [int(i) for i in init_idx]
    hist = [cost.g(u_cand[idx], w_cand[idx])[0]]
    cycles = 0
    for cycles in range(1, n_cycles + 1):
        changed = False
        for k in range(K):
            others = idx[:k] + idx[k + 1:]
            g = cost.conditional_scan(C[:, others], C)
            if others:
                g[others] = -np.inf
            best = int(np.argmax(g))
            if best != idx[k] and g[best] > g[idx[k]] * (1 + 1e-12):
                idx[k] = best
                changed = True
        hist.append(cost.g(u_cand[idx], w_cand[idx])[0])
        if not changed:
            break
    return np.array(idx), {"g_history": hist, "cycles": cycles}


__all__ = ["ap_dml"]
