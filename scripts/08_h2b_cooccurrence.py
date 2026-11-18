# =============================================================================
# Step 8 — H2b: do co-occurring microbes have similar genome sizes beyond relatedness?
#
# 1. EDGES: co-occurrence network within each kept sub-habitat
#    (definition in src/gsize/cooccurrence.py: >= 2x the richness-aware expectation and
#    hypergeometric BH q < 0.001).
# 2. COHERENCE: mean |difference in log2 size| between HQ partners, compared with sizes
#    shuffled 200 times within family / genus / genus x MAG status. Shuffling within a
#    group keeps everything relatedness explains; what remains is "beyond relatedness".
#    Genus x MAG: partners often come from the same study and are both MAGs, and MAGs come
#    out too small, so MAG status must be held constant too.
# 3. Pairs by relatedness (same genus / family / order / different order): are pairs that
#    co-occur more similar than pairs of the same relatedness that do not?
#
# Outputs (results/tables/):
#   edges.npz                  all edges (row numbers into data/prepared/motu_ids.txt.gz;
#                              integer codes, because 48 M text IDs would need ~6 GB)
#   networks.tsv               samples, tested mOTUs, edges and density per habitat
#   h2b_coherence.tsv          % more similar than each null, per habitat and pooled
#   h2b_by_relatedness.tsv     partners vs non-partners at the same relatedness
# Runtime: ~10 minutes, ~3.5 GB of memory.
# =============================================================================

# %% Setup
import time

import numpy as np
import pandas as pd

from gsize import config, load
from gsize.cooccurrence import edges_one_habitat, shuffle_within_groups
from gsize.stats import benjamini_hochberg

N_PERM = 200
EDGE_FILE = config.TABLES / 'edges.npz'

pa, motu_ids, _ = load.presence_absence()
pa = pa.tocsc().astype(np.float32)
real = motu_ids != config.UNASSIGNED
smp = pd.read_csv(config.TABLES / 'sample_habitats.tsv.gz', sep='\t')
habs = pd.read_csv(config.TABLES / 'subhabitats.tsv', sep='\t', index_col=0)
HABS = habs.index[habs['kept']].tolist()

# %% 1. Edges per habitat (cached: delete results/tables/edges.npz to recompute)
if not EDGE_FILE.exists():
    A, B, RAT, HAB, stats = [], [], [], [], []
    for h_i, h in enumerate(HABS):
        t0 = time.time()
        cols = np.flatnonzero(smp['pass_richness'] & (smp['sub_habitat'] == h))
        a, b, rat, n, m = edges_one_habitat(pa, cols, real)
        A.append(a); B.append(b); RAT.append(rat); HAB.append(np.full(len(a), h_i, np.int16))
        stats.append({'habitat': h, 'samples': len(cols), 'motus_tested': n, 'pairs': m,
                      'edges': len(a), 'density': len(a) / m})
        print(f'{h:25s} {len(cols):6,} samples {n:6,} mOTUs {len(a):11,} edges '
              f'({len(a) / m:.2%})  {time.time() - t0:5.0f} s', flush=True)
    np.savez_compressed(EDGE_FILE, a=np.concatenate(A).astype(np.int32),
                        b=np.concatenate(B).astype(np.int32),
                        ratio=np.concatenate(RAT).astype(np.float32), hab=np.concatenate(HAB),
                        habs=np.array(HABS))
    pd.DataFrame(stats).to_csv(config.TABLES / 'networks.tsv', sep='\t', index=False)
z = np.load(EDGE_FILE)
edges = pd.DataFrame({'a': z['a'], 'b': z['b'], 'hab': z['hab']})
HAB_NAMES = list(z['habs'])
print(f'{len(edges):,} edges in {edges["hab"].nunique()} habitats')

# %% 2. Coherence: are HQ partners more similar in size than relatedness predicts?
hq = pd.read_csv(config.TABLES / 'analysis_set.tsv.gz', sep='\t', index_col='MOTU')
hq['genus_x_mag'] = hq['genus'] + np.where(hq['is_mag'].astype(bool), ' | MAG', ' | non-MAG')
hq['all'] = 'all'
code = pd.Series(np.arange(len(motu_ids)), index=motu_ids)
POS = np.full(len(motu_ids), -1)                          # row number in motu_ids -> row in hq
POS[code[hq.index].to_numpy()] = np.arange(len(hq))
y = hq['y'].to_numpy()
eh = edges[(POS[edges['a'].to_numpy()] >= 0) & (POS[edges['b'].to_numpy()] >= 0)].copy()
eh['ia'], eh['ib'] = POS[eh['a'].to_numpy()], POS[eh['b'].to_numpy()]
print(f'{len(eh):,} edges between HQ mOTUs')

rng0 = np.random.default_rng(0)
NULL_Y = {rank: shuffle_within_groups(y, pd.factorize(hq[rank])[0], N_PERM, rng0)
          for rank in ['all', 'family', 'genus', 'genus_x_mag']}


def coherence(e, rank):
    """Observed mean size difference of the pairs in e vs the shuffled sizes of null `rank`."""
    ia, ib = e['ia'].to_numpy(), e['ib'].to_numpy()
    obs = np.mean(np.abs(y[ia] - y[ib]))
    P = NULL_Y[rank]
    null = np.array([np.mean(np.abs(P[k, ia] - P[k, ib])) for k in range(N_PERM)])
    return {'n_pairs': len(e), 'effect_pct': 100 * (1 - obs / null.mean()),
            'z': (obs - null.mean()) / null.std(), 'p_perm': (np.sum(null <= obs) + 1) / (N_PERM + 1)}


rows = []
for h in HABS + ['ALL habitats pooled']:
    e = eh if h.startswith('ALL') else eh[eh['hab'] == HAB_NAMES.index(h)]
    if len(e) < 100:
        continue
    row = {'habitat': h}
    for rank in ['all', 'family', 'genus', 'genus_x_mag']:
        row.update({f'{rank}_{k}': v for k, v in coherence(e, rank).items()})
    rows.append(row)
    print(f"{h:25s} pairs {row['family_n_pairs']:9,} | beyond family {row['family_effect_pct']:5.1f}% "
          f"| beyond genus x MAG {row['genus_x_mag_effect_pct']:5.1f}% (z {row['genus_x_mag_z']:.1f})",
          flush=True)
coh = pd.DataFrame(rows).set_index('habitat')
hab_rows = coh.index != 'ALL habitats pooled'             # BH over habitats, strictest null
coh.loc[hab_rows, 'genus_x_mag_q'] = benjamini_hochberg(coh.loc[hab_rows, 'genus_x_mag_p_perm'])
coh.to_csv(config.TABLES / 'h2b_coherence.tsv', sep='\t')


# %% 3. Co-occurring vs non-co-occurring pairs at the same relatedness (pooled over habitats)
def pair_absdiff_sum(v):
    """Sum of |v_i - v_j| over all pairs i < j, without listing the pairs (sorted-values trick)."""
    v = np.sort(v)
    k = np.arange(1, len(v) + 1)
    return np.sum(v * (2 * k - len(v) - 1)), len(v) * (len(v) - 1) // 2


def within(df, rank):
    """Sum and number of all pairwise differences within groups of `rank`."""
    s = n = 0
    for _, g in df.groupby(rank):
        a, b = pair_absdiff_sum(g['y'].to_numpy())
        s, n = s + a, n + b
    return s, n


CATS = ['same genus', 'same family', 'same order', 'different order']
tot = {c: [0.0, 0, 0.0, 0] for c in CATS}       # all-pairs sum, count, edge sum, edge count
for h in HABS:
    cols = np.flatnonzero(smp['pass_richness'] & (smp['sub_habitat'] == h))
    k = np.asarray(pa[:, cols].sum(axis=1)).ravel()
    tested = hq[hq.index.isin(motu_ids[(k >= config.MIN_PREV) & real])]
    S_all = pair_absdiff_sum(tested['y'].to_numpy())
    S_o, S_f, S_g = within(tested, 'order'), within(tested, 'family'), within(tested, 'genus')
    allp = {'same genus': S_g, 'same family': (S_f[0] - S_g[0], S_f[1] - S_g[1]),
            'same order': (S_o[0] - S_f[0], S_o[1] - S_f[1]),
            'different order': (S_all[0] - S_o[0], S_all[1] - S_o[1])}
    e = eh[eh['hab'] == HAB_NAMES.index(h)]
    A, B = hq.iloc[e['ia'].to_numpy()], hq.iloc[e['ib'].to_numpy()]
    cat = np.where(A['genus'].to_numpy() == B['genus'].to_numpy(), 'same genus',
          np.where(A['family'].to_numpy() == B['family'].to_numpy(), 'same family',
          np.where(A['order'].to_numpy() == B['order'].to_numpy(), 'same order', 'different order')))
    dif = np.abs(A['y'].to_numpy() - B['y'].to_numpy())
    for c in CATS:
        tot[c][0] += allp[c][0]; tot[c][1] += allp[c][1]
        tot[c][2] += dif[cat == c].sum(); tot[c][3] += (cat == c).sum()
rel = pd.DataFrame({c: {'edges': v[3], 'mean_absdiff_edges': v[2] / v[3],
                        'mean_absdiff_non_edges': (v[0] - v[2]) / (v[1] - v[3])}
                    for c, v in tot.items()}).T
rel['pct_edges'] = 100 * (2 ** rel['mean_absdiff_edges'] - 1)
rel['pct_non_edges'] = 100 * (2 ** rel['mean_absdiff_non_edges'] - 1)
print(rel.round(3))
rel.to_csv(config.TABLES / 'h2b_by_relatedness.tsv', sep='\t')
