# =============================================================================
# Step 6 — H1: is genome size inherited?
#
# Analysis set: HQ bacterial mOTUs that are in the tree and have a main habitat.
# Target: log2(genome size), so a doubling counts the same for small and large genomes.
#   1. "Honest" R² per taxonomic rank: predict each mOTU by the mean of the OTHER members
#      of its group (leave-one-out). A group with one member cannot predict itself, so it
#      falls back to the rank above.
#   2. Nearest relative on the tree: copy its genome size.
#   3. How that copy gets worse with distance: R² per distance bin (+ 95% bootstrap CI).
#
# Outputs (results/tables/):
#   h1_by_rank.tsv       honest R² per rank (+ nearest relative), with 95% bootstrap CI
#   h1_by_distance.tsv   R², CI, typical error and share of same-genus relatives per distance bin
#   analysis_set.tsv.gz  the analysis set with log2 size and nearest-relative columns
#                        (input of all later steps)
# Runtime: ~1 minute.
# =============================================================================

# %% Setup
import numpy as np
import pandas as pd

from gsize import config, load
from gsize.stats import r2
from gsize.tree import RelativeFinder

RANKS = ['phylum', 'class', 'order', 'family', 'genus']

t = pd.read_csv(config.TABLES / 'motu_table.tsv.gz', sep='\t', index_col='MOTU')
hq = t[t['hq'] & (t['domain'] == 'Bacteria') & t['in_tree'] & t['main_habitat'].notna()].copy()
hq['y'] = np.log2(hq['genome_size_mb'])
print(f'{len(hq):,} HQ bacterial mOTUs')

# %% 1. Honest R² per rank (leave-one-out group mean, fallback to the rank above)
y = hq['y']
pred = (y.sum() - y) / (len(y) - 1)                       # start: global mean without itself
honest, n_groups = {}, {}
for rank in RANKS:
    s = hq.groupby(rank)['y'].transform('sum')
    n = hq.groupby(rank)['y'].transform('size')
    pred = ((s - y) / (n - 1)).where(n >= 2).fillna(pred)   # mean of the others in the group
    honest[rank], n_groups[rank] = r2(y, pred), hq[rank].nunique()
    hq[f'pred_{rank}'] = pred
by_rank = pd.DataFrame({'honest_R2': honest, 'n_groups': n_groups})

# %% 2. Nearest relative on the tree
finder = RelativeFinder(str(load.tree_file()), hq.index)
d, nn = finder.nearest(hq.index, hq.index)
hq['nn_dist'] = d
hq['nn_pred'] = hq['y'].reindex(nn).to_numpy()
hq['nn_same_genus'] = hq['genus'].reindex(nn).to_numpy() == hq['genus'].to_numpy()
tree_r2 = r2(hq['y'], hq['nn_pred'])
by_rank.loc['nearest relative', 'honest_R2'] = tree_r2

# 95% bootstrap CI per row (species resampled 1,000 times; the same resamples for every row)
rng = np.random.default_rng(0)
idx = [rng.integers(0, len(y), len(y)) for _ in range(1000)]
yv = y.to_numpy()
for name, col in [(r, f'pred_{r}') for r in RANKS] + [('nearest relative', 'nn_pred')]:
    p = hq[col].to_numpy()
    by_rank.loc[name, ['ci_low', 'ci_high']] = np.percentile([r2(yv[i], p[i]) for i in idx], [2.5, 97.5])
print(by_rank.round(3))
print(f'nearest relative: median distance {np.median(d):.3f}, same genus {hq["nn_same_genus"].mean():.0%}')

# %% 3. Decay with distance, with 95% bootstrap CI per bin
BINS = [0, 0.05, 0.1, 0.2, 0.3, 0.5, np.inf]
LAB = ['<0.05', '0.05–0.1', '0.1–0.2', '0.2–0.3', '0.3–0.5', '>0.5']
hq['nn_bin'] = pd.cut(hq['nn_dist'], BINS, labels=LAB, right=False)
rng = np.random.default_rng(0)
rows = []
for b in LAB:
    g = hq[hq['nn_bin'] == b]
    yo, yp = g['y'].to_numpy(), g['nn_pred'].to_numpy()
    boot = [r2(yo[i], yp[i]) for i in (rng.integers(0, len(g), len(g)) for _ in range(1000))]
    rows.append({'bin': b, 'n': len(g), 'R2': r2(yo, yp),
                 'ci_low': np.percentile(boot, 2.5), 'ci_high': np.percentile(boot, 97.5),
                 'same_genus': g['nn_same_genus'].mean(),
                 # typical error = median of |predicted / true - 1|, in %
                 'typical_error_pct': 100 * np.median(np.abs(2 ** (yp - yo) - 1))})
by_dist = pd.DataFrame(rows).set_index('bin')
print(by_dist.round(3))
print(f"share with the nearest relative > 0.2 away: {(hq['nn_dist'] > 0.2).mean():.1%}")

by_rank.to_csv(config.TABLES / 'h1_by_rank.tsv', sep='\t')
by_dist.to_csv(config.TABLES / 'h1_by_distance.tsv', sep='\t')
hq.to_csv(config.TABLES / 'analysis_set.tsv.gz', sep='\t')
