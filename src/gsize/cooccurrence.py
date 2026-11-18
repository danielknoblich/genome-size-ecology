"""Co-occurrence networks and the size-shuffling null model (H2b)."""

import numpy as np
from scipy.stats import hypergeom

from gsize import config
from gsize.stats import benjamini_hochberg

FDR = 0.001        # an edge needs Benjamini-Hochberg q < 0.001 ...
MIN_RATIO = 2.0    # ... AND at least twice as many shared samples as expected by chance


def edges_one_habitat(pa, cols, real):
    """Co-occurrence edges among the mOTUs of one habitat.

    pa     presence/absence matrix (rows = mOTUs, columns = samples), CSC float32
    cols   the samples (columns) of this habitat
    real   True for real mOTUs (False for the 'unassigned' pseudo-row)

    Tested: mOTUs in >= MIN_PREV of these samples. For every pair:
      O  = samples containing both
      E  = richness-aware expectation  sum_s p_i(s) p_j(s),  p_i(s) = min(1, k_i r_s / sum r)
           (rich samples contain more of everything; without this, pairs would "co-occur"
           just because they share rich samples)
      p  = hypergeometric test of O
    Edge = O / E >= 2 AND Benjamini-Hochberg q < 0.001.
    Memory trick: p-values are computed only for candidate pairs (O / E >= 2); all other
    pairs count as p = 1 in the correction. That can only make q larger (conservative).

    Returns (a, b, ratio, n_tested, n_pairs): a, b = row numbers of the two partners.
    """
    X = pa[:, cols].tocsr()
    k_all = np.asarray(X.sum(axis=1)).ravel()              # samples per mOTU
    rows = np.flatnonzero((k_all >= config.MIN_PREV) & real)
    X = X[rows]
    n, S = X.shape
    m_pairs = n * (n - 1) // 2
    if n < 2:
        return np.array([], int), np.array([], int), np.array([]), n, m_pairs
    k = k_all[rows]
    r = np.asarray(X.sum(axis=0)).ravel()                  # richness among tested mOTUs
    R = r.sum()
    O = (X @ X.T).toarray()                                # observed co-occurrences, n x n
    E2 = np.zeros((n, n), np.float32)                      # expected, built in sample chunks
    for s0 in range(0, S, 4000):
        P = np.minimum(1, np.outer(k, r[s0:s0 + 4000]) / R).astype(np.float32)
        E2 += P @ P.T
    ii, jj, rr, pp = [], [], [], []
    for b0 in range(0, n, 2000):                           # row blocks: only pairs with j > i
        ratio = O[b0:b0 + 2000] / np.maximum(E2[b0:b0 + 2000], 1e-9)
        bi, bj = np.nonzero(ratio >= MIN_RATIO)
        bi = bi + b0
        keep = bj > bi
        bi, bj = bi[keep], bj[keep]
        ii.append(bi); jj.append(bj); rr.append(ratio[bi - b0, bj])
        pp.append(hypergeom.sf(O[bi, bj] - 1, S, k[bi], k[bj]))
    del O, E2
    i, j, ratio, p = map(np.concatenate, (ii, jj, rr, pp))
    keep = benjamini_hochberg(p, m=m_pairs) < FDR
    return rows[i[keep]], rows[j[keep]], ratio[keep], n, m_pairs


def shuffle_within_groups(y, groups, n_perm, rng, dtype=np.float32):
    """n_perm shuffled copies of y, in which values are swapped only among members of the
    same group (e.g. the same genus). Whatever relatedness explains stays; the rest is broken.

    Trick: sorting by (group code + random number in [0, 1)) puts the members of each group
    in random order, while the groups themselves stay in the same place.
    """
    y = np.asarray(y)
    gid = groups.astype(float)
    slots = np.argsort(gid, kind='stable')
    perms = np.empty((n_perm, len(y)), dtype)
    for k in range(n_perm):
        perms[k, slots] = y[np.argsort(gid + rng.random(len(y)))]
    return perms
