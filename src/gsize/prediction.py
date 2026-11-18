"""Shared pieces of the prediction test (H3): folds, features, random forest, bootstrap.

The key idea: whole genera / families / orders are hidden in turn ("grouped
cross-validation"), which simulates a species with no close known relative. Every
feature that uses genome sizes is computed from TRAINING mOTUs only.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from gsize.stats import r2

RANKS = ['phylum', 'class', 'order', 'family', 'genus']
LEVELS = ['genus', 'family', 'order']          # the lineage that is hidden


def folds(groups, k=5, seed=0):
    """Split mOTUs into k folds so that each group (e.g. family) is entirely in one fold.
    Returns a list of (train positions, test positions)."""
    rng = np.random.default_rng(seed)
    u = np.array(groups.unique(), dtype=object)   # plain numpy array: safe to shuffle
    rng.shuffle(u)
    f = groups.map({g: i % k for i, g in enumerate(u)}).to_numpy()
    assert not pd.isna(f).any(), 'every mOTU must be in exactly one fold'
    return [(np.flatnonzero(f != i), np.flatnonzero(f == i)) for i in range(k)]


def taxonomy_mean(rows, train, level, is_train):
    """Mean log2 size of the training mOTUs at the lowest rank that has any.
    Returns (mean, depth), depth = 1 (phylum) ... 5 (genus), 0 = only the global mean.

    Training rows: their own hidden group (and all lower ranks) is left out, so they see
    exactly what a test row sees ("leave-own-group-out"). Without this, the model would
    learn that taxonomy is very reliable, which is false for the hidden test groups.
    """
    pred = pd.Series(train['y'].mean(), index=rows.index)
    depth = pd.Series(0, index=rows.index)
    for dd, rank in enumerate(RANKS, 1):
        if is_train and RANKS.index(rank) >= RANKS.index(level):
            continue                                       # inside the own (hidden) group
        s_ = rows[rank].map(train.groupby(rank)['y'].sum()).fillna(0).to_numpy()
        n_ = rows[rank].map(train.groupby(rank)['y'].size()).fillna(0).to_numpy()
        if is_train:                                       # remove the own group's members
            s_ = s_ - rows[level].map(train.groupby(level)['y'].sum()).to_numpy()
            n_ = n_ - rows[level].map(train.groupby(level)['y'].size()).to_numpy()
        ok = n_ > 0.5
        pred[ok] = s_[ok] / n_[ok]
        depth[ok] = dd
    return pred, depth


def relative_features(finder, d, idx, train_idx, level, is_train, with_depth=True):
    """Relatives features of the mOTUs at positions idx of table d:
    size of and distance to the nearest training relative on the tree, taxonomy mean
    (and its depth). Training rows cannot use relatives from their own hidden group."""
    rows, train = d.iloc[idx], d.iloc[train_idx]
    group = dict(zip(d.index, d[level])) if is_train else None
    dist, nn = finder.nearest(rows.index, train.index, group=group)
    f = pd.DataFrame(index=rows.index)
    f['nearest relative size'] = d['y'].reindex(nn).to_numpy()
    f['nearest relative distance'] = dist
    f['taxonomy mean'], depth = taxonomy_mean(rows, train, level, is_train)
    if with_depth:
        f['taxonomy depth'] = depth
    # no allowed relative at all (does not happen in practice): training mean, largest distance
    f['nearest relative size'] = f['nearest relative size'].fillna(train['y'].mean())
    f['nearest relative distance'] = f['nearest relative distance'].fillna(np.nanmax(dist))
    return f


def partner_pairs(edge_a, edge_b, motu_ids, d):
    """All co-occurrence pairs between mOTUs of table d, in both directions, as row
    positions in d. A pair found in several habitats is listed once."""
    code = pd.Series(np.arange(len(motu_ids)), index=motu_ids)
    pos = np.full(len(motu_ids), -1)
    pos[code[d.index].to_numpy()] = np.arange(len(d))
    ia, ib = pos[edge_a], pos[edge_b]
    keep = (ia >= 0) & (ib >= 0)
    e = pd.DataFrame({'a': np.concatenate([ia[keep], ib[keep]]),
                      'b': np.concatenate([ib[keep], ia[keep]])})
    return e.drop_duplicates()


def partner_mean(pairs, y, train_idx, group):
    """Mean log2 size of each mOTU's partners with KNOWN size (training mOTUs) from OTHER
    groups, and how many there are. Indexed by row position."""
    e = pairs[np.isin(pairs['b'], train_idx) & (group[pairs['a']] != group[pairs['b']])]
    g = pd.Series(y[e['b']]).groupby(e['a'].to_numpy())
    return g.mean(), g.size()


def random_forest(n_trees=300):
    """The random forest used everywhere: standard settings, not tuned."""
    return RandomForestRegressor(n_estimators=n_trees, min_samples_leaf=3, max_features=0.5,
                                 n_jobs=-1, random_state=0)


def group_bootstrap(d, level, models, rng, n_boot=1000):
    """Bootstrap R² of each model over held-out GROUPS (the independent units), averaged
    over the repeats in d['repeat']. Returns {model: array of n_boot R² values}.

    Fast version: instead of resampling rows, each bootstrap sample is a vector of how
    often each group is drawn (W), and R² is computed from per-group sums.
    """
    groups = d[level].unique()
    gi_map = {g: i for i, g in enumerate(groups)}
    L = len(groups)
    W = rng.multinomial(L, np.ones(L) / L, size=n_boot)    # how often each group is drawn
    boot = {m: np.zeros(n_boot) for m in models}
    n_rep = d['repeat'].nunique()
    for _, g in d.groupby('repeat'):
        gi = g[level].map(gi_map).to_numpy()
        n = np.bincount(gi, minlength=L)
        sy, sy2 = np.bincount(gi, g['y'], L), np.bincount(gi, g['y'] ** 2, L)
        sst = W @ sy2 - (W @ sy) ** 2 / (W @ n)
        for m in boot:
            boot[m] += (1 - (W @ np.bincount(gi, (g['y'] - g[m]) ** 2, L)) / sst) / n_rep
    return boot


def summarise(pred, models):
    """R² per hidden level and model: pooled over folds, mean over repeats."""
    return (pred.groupby(['level', 'repeat'])
            .apply(lambda g: pd.Series({m: r2(g['y'], g[m]) for m in models}))
            .groupby('level').mean().reindex(LEVELS))
