"""Where each mOTU lives: occupancy per habitat, main habitat, and the ecology features."""

import numpy as np
import pandas as pd

from gsize import config


def habitat_counts(pa, motu_ids, sample_habitat, habitats, use):
    """In how many samples of each habitat every mOTU occurs.

    pa              presence/absence matrix (rows = mOTUs, columns = samples)
    sample_habitat  sub-habitat of every sample (same order as the columns)
    habitats        the habitats to count
    use             True for the samples to use (e.g. enough richness)
    Returns (counts, n): counts = DataFrame mOTUs x habitats, n = samples per habitat.
    """
    pa = pa.tocsc()                                       # fast column selection
    counts, n = {}, {}
    for h in habitats:
        cols = np.flatnonzero(use & (sample_habitat == h))
        counts[h] = np.asarray(pa[:, cols].sum(axis=1)).ravel()
        n[h] = len(cols)
    return pd.DataFrame(counts, index=motu_ids), pd.Series(n)


def main_habitat(occ, counts):
    """Main habitat = the habitat with the highest OCCUPANCY (share of its samples).

    Occupancy, not the raw count: habitats have very different sample numbers, and with
    counts the big habitats would always win. The mOTU must occur in at least MIN_PREV
    samples of its main habitat, otherwise it gets none (NaN).
    Also returns habitat specificity = highest occupancy / sum of occupancies (1 = one habitat only).
    """
    best = occ.to_numpy().argmax(axis=1)
    main = pd.Series(np.asarray(occ.columns)[best], index=occ.index)
    n_main = counts.to_numpy()[np.arange(len(counts)), best]
    main[n_main < config.MIN_PREV] = np.nan
    specificity = occ.max(axis=1) / occ.sum(axis=1).replace(0, np.nan)
    return main, n_main, specificity


def features(motus, occ, n, broad_env_of, degree, specificity):
    """Ecology features of each mOTU in `motus` (an index). None of them uses genome sizes.

    occ            occupancy per habitat (mOTUs x habitats)
    n              samples per habitat
    broad_env_of   broad environment of each habitat (Marine, Human, ...)
    degree         number of co-occurrence partners of each mOTU (any habitat)
    specificity    habitat specificity (see main_habitat)
    """
    occ = occ.loc[motus]
    cnt = occ * n                                         # occurrences per habitat
    f = pd.DataFrame(index=motus)
    for h in occ.columns:                                 # 1. occupancy in every habitat
        f['occ: ' + h] = occ[h]
    env = broad_env_of.reindex(occ.columns)               # 2. share of samples per broad environment
    frac = pd.DataFrame({e: cnt.loc[:, (env == e).to_numpy()].sum(axis=1) / n[(env == e).to_numpy()].sum()
                         for e in env.unique()})
    for e in frac.columns:
        f['env frac: ' + e] = frac[e]
    # 3. evenness over broad environments (Shannon, 0 = one environment, 1 = all equally)
    p = frac.div(frac.sum(axis=1).replace(0, 1), axis=0)
    f['evenness'] = -(p * np.log(p.where(p > 0))).fillna(0).sum(axis=1) / np.log(len(frac.columns))
    f['log prevalence'] = np.log10(cnt.sum(axis=1).clip(lower=1))   # 4. how widespread
    f['habitat specificity'] = specificity.reindex(motus).fillna(0)  # 5. how specialised
    f['network degree'] = degree.reindex(motus).to_numpy()           # 6. how many partners
    return f
