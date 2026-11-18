# =============================================================================
# Step 10 — H3 sensitivity: two tougher tests of "ecology adds to relatives"
#
# Same design as step 9 (same folds, seeds and forests), with two changes:
#   1. Stronger RELATIVES model: sizes AND distances of the 5 nearest relatives on the
#      tree, their plain mean and a distance-weighted mean, plus the taxonomy mean and
#      its depth. -> if relatives were used too weakly before, "ecology adds" shrinks now.
#   2. ECOLOGY without partner genome sizes: partners are often relatives (H2b), so their
#      sizes could smuggle ancestry into the ecology model. Left: occupancy, broad
#      environments, evenness, prevalence, specificity, number of partners (no sizes).
#
# Outputs (results/tables/):
#   predictions_sensitivity.tsv.gz   every held-out prediction (cached: delete to recompute)
#   h3_sensitivity_summary.tsv       R² per hidden level and model
#   h3_sensitivity_diff.tsv          combined - relatives, ecology alone - relatives (95% CI)
#   h3_sensitivity_model_ci.tsv      R² of each random forest with its bootstrap 95% CI
# Runtime: ~10 minutes on 8 CPU cores.
# =============================================================================

# %% Setup
import numpy as np
import pandas as pd

from gsize import config, ecology, load
from gsize.prediction import LEVELS, folds, group_bootstrap, random_forest, summarise, taxonomy_mean
from gsize.tree import RelativeFinder

K = 5                                                     # number of nearest relatives
PRED_FILE = config.TABLES / 'predictions_sensitivity.tsv.gz'

hq = pd.read_csv(config.TABLES / 'analysis_set.tsv.gz', sep='\t', index_col='MOTU')
occ = pd.read_csv(config.TABLES / 'occupancy.tsv.gz', sep='\t', index_col='MOTU')
smp = pd.read_csv(config.TABLES / 'sample_habitats.tsv.gz', sep='\t')
habs = pd.read_csv(config.TABLES / 'subhabitats.tsv', sep='\t', index_col=0)
z = np.load(config.TABLES / 'edges.npz')
motu_ids = np.loadtxt(config.PREPARED / 'motu_ids.txt.gz', dtype=str)

# %% Ecology features WITHOUT any genome sizes (same definitions as step 9)
n_samp = (smp[smp['pass_richness'] & smp['sub_habitat'].isin(occ.columns)]
          .groupby('sub_habitat').size().reindex(occ.columns))
degree = pd.Series(np.bincount(np.concatenate([z['a'], z['b']]), minlength=len(motu_ids)),
                   index=motu_ids)
eco = ecology.features(hq.index, occ, n_samp, habs['broad_env'], degree, hq['habitat_specificity'])
print(f'{len(hq):,} HQ mOTUs, {eco.shape[1]} ecology features (no partner sizes)')
finder = RelativeFinder(str(load.tree_file()), hq.index)


# %% Relatives features: the 5 nearest relatives (+ taxonomy mean as before)
def relative_feats(idx, train_idx, level, is_train):
    rows, tr = hq.iloc[idx], hq.iloc[train_idx]
    group = dict(zip(hq.index, hq[level])) if is_train else None   # hide own group (training rows)
    D, N = finder.nearest_k(list(rows.index), list(tr.index), k=K, group=group)
    S = hq['y'].reindex(N.ravel()).to_numpy().reshape(N.shape)      # their genome sizes
    f = pd.DataFrame(index=rows.index)
    for j in range(K):
        f[f'relative {j + 1} size'] = S[:, j]
        f[f'relative {j + 1} distance'] = D[:, j]
    f['mean size of 5 relatives'] = np.nanmean(S, axis=1)
    w = 1 / (D + 0.01)                                    # closer relatives count more
    f['distance-weighted mean size'] = (np.nansum(w * S, axis=1)
                                        / np.nansum(np.where(np.isnan(S), 0, w), axis=1))
    f['taxonomy mean'], f['taxonomy depth'] = taxonomy_mean(rows, tr, level, is_train)
    # missing relatives (rare): sizes = training mean, distances = the largest distance
    for c in f.columns:
        if 'size' in c:
            f[c] = f[c].fillna(tr['y'].mean())
        elif 'distance' in c:
            f[c] = f[c].fillna(np.nanmax(D))
    return f


# %% Grouped cross-validation (same folds and seeds as step 9)
if not PRED_FILE.exists():
    out = []
    for level in LEVELS:
        for rep in range(2):
            for k, (tr, te) in enumerate(folds(hq[level], 5, 100 * rep)):
                y_tr = hq['y'].iloc[tr]
                rel_tr, rel_te = relative_feats(tr, tr, level, True), relative_feats(te, tr, level, False)
                eco_tr, eco_te = eco.iloc[tr], eco.iloc[te]
                res = pd.DataFrame({'motu': hq.index[te], 'level': level, 'repeat': rep, 'fold': k,
                                    'y': hq['y'].iloc[te].to_numpy(),
                                    'nn_dist_train': rel_te['relative 1 distance'].to_numpy()})
                for m, (Xtr, Xte) in {'rf_relatives': (rel_tr, rel_te), 'rf_ecology': (eco_tr, eco_te),
                                      'rf_combined': (pd.concat([rel_tr, eco_tr], axis=1),
                                                      pd.concat([rel_te, eco_te], axis=1))}.items():
                    res[m] = random_forest(300).fit(Xtr, y_tr).predict(Xte)
                out.append(res)
                print(f'{level}: repeat {rep + 1}, fold {k + 1}/5 done', flush=True)
    pd.concat(out, ignore_index=True).to_csv(PRED_FILE, sep='\t', index=False)
pred = pd.read_csv(PRED_FILE, sep='\t')

# %% R² per level + bootstrap over held-out groups (same procedure and seed as step 9)
MODELS = ['rf_relatives', 'rf_ecology', 'rf_combined']
summ = summarise(pred, MODELS)
rng = np.random.default_rng(0)
rows, ci_rows = [], []
for level in LEVELS:
    d = pred[pred['level'] == level].merge(hq[[level]], left_on='motu', right_index=True)
    boot = group_bootstrap(d, level, MODELS, rng)
    for m, b in boot.items():
        ci_rows.append({'level': level, 'model': m, 'R2': summ.loc[level, m],
                        'ci_low': np.percentile(b, 2.5), 'ci_high': np.percentile(b, 97.5)})
    for name, dd in [('combined - relatives', boot['rf_combined'] - boot['rf_relatives']),
                     ('ecology alone - relatives', boot['rf_ecology'] - boot['rf_relatives'])]:
        rows.append({'level': level, 'comparison': name, 'median': np.median(dd),
                     'ci_low': np.percentile(dd, 2.5), 'ci_high': np.percentile(dd, 97.5)})
diff = pd.DataFrame(rows)
summ.to_csv(config.TABLES / 'h3_sensitivity_summary.tsv', sep='\t')
diff.to_csv(config.TABLES / 'h3_sensitivity_diff.tsv', sep='\t', index=False)
pd.DataFrame(ci_rows).to_csv(config.TABLES / 'h3_sensitivity_model_ci.tsv', sep='\t', index=False)
print(summ.round(3))
print(diff.round(3).to_string(index=False))
