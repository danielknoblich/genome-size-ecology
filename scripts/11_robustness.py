# =============================================================================
# Step 11 — robustness: do the main results hold in 7 versions of the data?
#
# Versions:
#   main                          HQ bacteria (completeness >= 90, contamination < 5)
#   MAGs only / RefSeq isolates only   genome-type bias in both directions
#   strict QC (>= 95 / < 2), loose QC (>= 80 / < 5)   choice of quality thresholds
#   no SAR11                      without Pelagibacteraceae (dominant small-genome marine family)
#   no largest study / habitat    the biggest study of EVERY sub-habitat removed
#                                 (occupancy, main habitats and networks recomputed)
#
# Metrics (95% intervals where possible):
#   H1   honest genus R², nearest-relative R²
#   H2a  within-family % difference for 5 contrasts (cluster-robust CI)
#   H2b  % more similar than within genus x MAG status (95% range of the permutation null)
#   H3   ecology alone - relatives, and combined - relatives (= what ecology ADDS), for hidden
#        genera, families and orders (bootstrap over held-out groups). Lighter setting than
#        step 9 to keep the runtime down: 1 split, 200 trees, no taxonomy depth, no partner count.
#
# Output (results/tables/): robustness.tsv  (one row per version)
# Runtime: ~25 minutes on 8 CPU cores, ~4 GB of memory.
# =============================================================================

# %% Setup
import time

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from gsize import config, ecology, load
from gsize.cooccurrence import edges_one_habitat, shuffle_within_groups
from gsize.prediction import (RANKS, folds, group_bootstrap, partner_mean, partner_pairs,
                              random_forest, relative_features)
from gsize.stats import pct, r2
from gsize.tree import RelativeFinder

N_PERM = 200
CONTRASTS = [('Soil vs freshwater', 'Freshwater: lake', 'Soil'),
             ('Marine sediment vs surface', 'Marine: surface', 'Marine: sediment'),
             ('Deep vs surface ocean', 'Marine: surface', 'Marine: deep'),
             ('Mouth vs human gut', 'Human: gut', 'Human: oral'),
             ('Pig vs human gut', 'Human: gut', 'Animal: pig gut')]

# %% Data shared by all versions
pa, motu_ids, _ = load.presence_absence()
pa = pa.tocsc().astype(np.float32)
real = motu_ids != config.UNASSIGNED
smp = pd.read_csv(config.TABLES / 'sample_habitats.tsv.gz', sep='\t')
habs = pd.read_csv(config.TABLES / 'subhabitats.tsv', sep='\t', index_col=0)
HABS = habs.index[habs['kept']].tolist()
T = pd.read_csv(config.TABLES / 'motu_table.tsv.gz', sep='\t', index_col='MOTU')
T['is_mag'] = T['is_mag'].astype(bool)
T['y'] = np.log2(T['genome_size_mb'])
base_ok = (T['domain'] == 'Bacteria') & T['in_tree'] & T['genome_size_mb'].notna()
# one tree search for all versions: tips = the loosest set (loose QC) that any version uses
finder = RelativeFinder(str(load.tree_file()),
                        T.index[base_ok & (T['completeness'] >= 80) & (T['contamination'] < 5)])


def occupancy(use):
    """Occupancy per kept habitat, using only the samples in `use`."""
    counts, n = ecology.habitat_counts(pa, motu_ids, smp['sub_habitat'].to_numpy(), HABS, use)
    return counts / n.clip(lower=1), n, counts


def all_edges(use):
    """Co-occurrence edges of all kept habitats, using only the samples in `use`."""
    A, B = [], []
    for h in HABS:
        a, b, *_ = edges_one_habitat(pa, np.flatnonzero(use & (smp['sub_habitat'] == h).to_numpy()), real)
        A.append(a); B.append(b)
    return np.concatenate(A), np.concatenate(B)


# %% Metrics
def h1(d):
    """Honest genus R² (leave-one-out, fallback to the rank above) and nearest-relative R²."""
    y = d['y']
    pred = (y.sum() - y) / (len(y) - 1)
    for rank in RANKS:
        s, n = d.groupby(rank)['y'].transform('sum'), d.groupby(rank)['y'].transform('size')
        pred = ((s - y) / (n - 1)).where(n >= 2).fillna(pred)
    _, nn = finder.nearest(d.index, d.index)
    return {'H1 genus R²': r2(y, pred), 'H1 nearest relative R²': r2(y, d['y'].reindex(nn))}


def h2a(d):
    """Within-family % difference for the 5 key contrasts (cluster-robust 95% CI)."""
    out = {}
    for label, a, b in CONTRASTS:
        x = d[d['main_habitat'].isin([a, b])].copy()
        x['is_B'] = (x['main_habitat'] == b).astype(int)
        both = x.groupby('family')['is_B'].nunique()
        x = x[x['family'].isin(both.index[both == 2])]
        if x['family'].nunique() < 5:
            continue
        m = smf.ols('y ~ is_B + C(family)', data=x).fit(
            cov_type='cluster', cov_kwds={'groups': pd.factorize(x['family'])[0]})
        lo, hi = m.conf_int().loc['is_B']
        out[f'H2a {label}'] = pct(m.params['is_B'])
        out[f'H2a {label} lo'], out[f'H2a {label} hi'] = pct(lo), pct(hi)
        out[f'H2a {label} n'] = x['family'].nunique()
    return out


def h2b(d, A, B):
    """Partners more similar than sizes shuffled within genus x MAG status (%)."""
    # edges between mOTUs of this version, as row positions in d (as in step 8, an edge found
    # in several habitats counts once per habitat)
    pos = np.full(len(motu_ids), -1)
    pos[pd.Series(np.arange(len(motu_ids)), index=motu_ids)[d.index].to_numpy()] = np.arange(len(d))
    ia, ib = pos[A], pos[B]
    keep = (ia >= 0) & (ib >= 0)
    ia, ib = ia[keep], ib[keep]
    y = d['y'].to_numpy()
    groups = pd.factorize(d['genus'] + np.where(d['is_mag'], '|MAG', '|non'))[0]
    P = shuffle_within_groups(y, groups, N_PERM, np.random.default_rng(0), dtype=float)
    obs = np.mean(np.abs(y[ia] - y[ib]))
    null = np.array([np.mean(np.abs(P[k, ia] - P[k, ib])) for k in range(N_PERM)])
    eff = lambda nm: 100 * (1 - obs / nm)
    return {'H2b beyond genus×MAG (%)': eff(null.mean()),
            # larger null mean -> larger effect, so the 2.5% null quantile gives the LOWER end
            'H2b beyond genus×MAG (%) lo': eff(np.percentile(null, 2.5)),
            'H2b beyond genus×MAG (%) hi': eff(np.percentile(null, 97.5)), 'H2b n pairs': len(ia)}


def h3(d, eco, A, B):
    """What ecology adds to relatives (and ecology alone vs relatives), 1 split, 200 trees."""
    pairs = partner_pairs(A, B, motu_ids, d)
    y = d['y']
    out = {}
    for level in ['genus', 'family', 'order']:
        grp = d[level].to_numpy()
        preds = []
        for tr, te in folds(d[level], 5, 0):
            y_tr = y.iloc[tr]
            pm, _ = partner_mean(pairs, y.to_numpy(), tr, grp)

            def feats(idx, is_train):
                rel = relative_features(finder, d, idx, tr, level, is_train, with_depth=False)
                ec = eco.iloc[idx].copy()
                ec['partner mean size'] = pm.reindex(idx).fillna(y_tr.mean()).to_numpy()
                return rel, ec
            rel_tr, eco_tr = feats(tr, True)
            rel_te, eco_te = feats(te, False)
            res = pd.DataFrame({'y': y.iloc[te].to_numpy(), level: grp[te], 'repeat': 0})
            for name, Xtr, Xte in [('rel', rel_tr, rel_te), ('eco', eco_tr, eco_te),
                                   ('comb', pd.concat([rel_tr, eco_tr], axis=1),
                                    pd.concat([rel_te, eco_te], axis=1))]:
                res[name] = random_forest(200).fit(Xtr, y_tr).predict(Xte)
            preds.append(res)
        P = pd.concat(preds)
        boot = group_bootstrap(P, level, ['rel', 'eco', 'comb'], np.random.default_rng(1))
        add, diff = boot['comb'] - boot['rel'], boot['eco'] - boot['rel']
        out[f'H3 {level}: combined - relatives'] = r2(P['y'], P['comb']) - r2(P['y'], P['rel'])
        out[f'H3 {level}: combined - relatives lo'] = np.percentile(add, 2.5)
        out[f'H3 {level}: combined - relatives hi'] = np.percentile(add, 97.5)
        out[f'H3 {level}: R² combined'] = r2(P['y'], P['comb'])
        out[f'H3 {level}: ecology - relatives'] = r2(P['y'], P['eco']) - r2(P['y'], P['rel'])
        out[f'H3 {level}: ecology - relatives lo'] = np.percentile(diff, 2.5)
        out[f'H3 {level}: ecology - relatives hi'] = np.percentile(diff, 97.5)
        out[f'H3 {level}: R² ecology'] = r2(P['y'], P['eco'])
        out[f'H3 {level}: R² relatives'] = r2(P['y'], P['rel'])
    return out


def evaluate(name, d, occ, n, A, B):
    t0 = time.time()
    degree = pd.Series(np.bincount(np.concatenate([A, B]), minlength=len(motu_ids)), index=motu_ids)
    eco = ecology.features(d.index, occ, n, habs['broad_env'], degree, d['habitat_specificity'])
    row = {'version': name, 'n_motus': len(d)}
    row.update(h1(d)); row.update(h2a(d)); row.update(h2b(d, A, B)); row.update(h3(d, eco, A, B))
    print(f'{name:28s} n={len(d):6,}  {time.time() - t0:5.0f} s', flush=True)
    return row


def hq_set(t, comp=config.MIN_COMPLETENESS, cont=config.MAX_CONTAMINATION):
    return t[base_ok & (t['completeness'] >= comp) & (t['contamination'] < cont) & t['main_habitat'].notna()]


# %% Run all versions
use_all = smp['pass_richness'].to_numpy() & smp['sub_habitat'].isin(HABS).to_numpy()
occ0, n0, _ = occupancy(use_all)
z = np.load(config.TABLES / 'edges.npz')
A0, B0 = z['a'], z['b']
main = hq_set(T)
rows = [evaluate('main', main, occ0, n0, A0, B0)]
for name, d in [('MAGs only', main[main['genome_type'] == 'MAG']),
                ('RefSeq isolates only', main[main['genome_type'] == 'RefSeq isolate']),
                ('strict QC (≥95 / <2)', hq_set(T, 95, 2)),
                ('loose QC (≥80 / <5)', hq_set(T, 80, 5)),
                ('no SAR11', main[main['family'] != 'Pelagibacteraceae'])]:
    rows.append(evaluate(name, d, occ0, n0, A0, B0))

# largest study of every habitat removed: everything habitat-based is recomputed
use_ns = use_all.copy()
for h in HABS:
    in_h = use_all & (smp['sub_habitat'] == h).to_numpy()
    big = smp.loc[in_h, 'study'].value_counts().index[0]
    use_ns &= ~(in_h & (smp['study'] == big).to_numpy())
occ1, n1, counts1 = occupancy(use_ns)
T1 = T.copy()
main_hab, _, spec = ecology.main_habitat(occ1, counts1)
T1['main_habitat'], T1['habitat_specificity'] = main_hab, spec
A1, B1 = all_edges(use_ns)
rows.append(evaluate('no largest study / habitat', hq_set(T1), occ1, n1, A1, B1))

tab = pd.DataFrame(rows).set_index('version')
tab.to_csv(config.TABLES / 'robustness.tsv', sep='\t')
print(tab.T.round(3).to_string())
