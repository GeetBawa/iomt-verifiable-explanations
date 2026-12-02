"""Model-agnostic permutation-sampling Shapley values (interventional / marginal value function).

v(S) = E_b[ f(x_S, b_{not S}) ] with b drawn from a background set.
For each sampled permutation (and its reverse: antithetic pairs) one random background row b is used and the
d+1 'staircase' hybrid rows are scored in ONE batched call. Marginal contributions telescope, therefore
sum_i phi_i = f(x) - mean_p f(b_p) holds exactly (efficiency) for every instance.
"""
import itertools, math
import numpy as np


def sampling_shapley(f, x, background, n_perm=64, rng=None):
    """f: (m,d)->(m,) scalar model output. Returns (phi[d], base_value, f_x)."""
    rng = rng or np.random.RandomState(0)
    d = x.shape[0]; half = max(1, n_perm // 2)
    perms, bgs = [], []
    for _ in range(half):
        p = rng.permutation(d); b = background[rng.randint(len(background))]
        perms += [p, p[::-1]]; bgs += [b, b]
    perms = np.array(perms); bgs = np.array(bgs); n = len(perms)
    ranks = np.empty_like(perms); rows = np.arange(n)[:, None]
    ranks[rows, perms] = np.arange(d)[None, :]                      # position of each feature in each permutation
    j = np.arange(d + 1)[None, :, None]
    mask = ranks[:, None, :] < j                                    # (n, d+1, d): feature already 'switched on'
    batch = np.where(mask, x[None, None, :], bgs[:, None, :]).reshape(-1, d)
    out = f(batch).reshape(n, d + 1)
    contrib = np.diff(out, axis=1)                                  # contribution of perm[j] at step j
    phi = np.zeros(d)
    np.add.at(phi, perms.ravel(), contrib.ravel())
    phi /= n
    return phi, float(out[:, 0].mean()), float(out[0, -1])


def exact_shapley(f, x, background):
    """Exact Shapley for small d with v(S)=mean_b f(x_S,b_notS). Enumerates 2^d coalitions."""
    d = x.shape[0]; B = len(background)
    masks = np.array(list(itertools.product([0, 1], repeat=d)), bool)       # (2^d, d)
    hyb = np.where(masks[:, None, :], x[None, None, :], background[None, :, :])  # (2^d,B,d)
    v = f(hyb.reshape(-1, d)).reshape(len(masks), B).mean(1)
    idx = {tuple(m): i for i, m in enumerate(masks)}
    phi = np.zeros(d)
    for i in range(d):
        for m in masks:
            if m[i]:
                continue
            s = int(m.sum()); w = math.factorial(s) * math.factorial(d - s - 1) / math.factorial(d)
            m2 = m.copy(); m2[i] = True
            phi[i] += w * (v[idx[tuple(m2)]] - v[idx[tuple(m)]])
    return phi, float(v[idx[tuple([False] * d)]]), float(v[idx[tuple([True] * d)]])
