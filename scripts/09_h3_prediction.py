# =============================================================================
# Step 9 — H3: does ecology add predictive information, most when relatives are distant?
#
# Grouped cross-validation: whole genera, families or orders are hidden in turn
# (5 folds, 2 repeats with different splits). For every hidden mOTU, three random
# forests predict log2 genome size:
#   relatives:  nearest training relative on the tree (size + distance),
#               taxonomy mean (lowest rank with training members) + its depth
#   ecology:    occupancy in each sub-habitat, share of samples per broad environment,
#               evenness, prevalence, habitat specificity, number of network partners,
#               mean size of co-occurrence partners (training mOTUs of other groups only)
#   combined:   both
# Training rows get "leave-own-group-out" relatives and partners, so they look exactly
# like test rows. Genome sizes of test mOTUs are never used for any feature.
#
# Outputs (results/tables/):
#   predictions.tsv.gz    every held-out prediction (cached: delete to recompute)
#   h3_summary.tsv        R² per hidden level and model
#   h3_diff.tsv           ecology alone - relatives, combined - relatives (bootstrap 95% CI)
#   h3_model_ci.tsv       R² of each random forest with its bootstrap 95% CI (for the figure)
#   h3_by_type_env.tsv    R² by genome type and broad environment (hidden families)
# Runtime: ~10 minutes on 8 CPU cores, ~4 GB of memory.
# =============================================================================

# %% Setup
import numpy as np
import pandas as pd

from gsize import config, ecology, load
from gsize.prediction import (LEVELS, folds, group_bootstrap, partner_mean, partner_pairs,
                              random_forest, relative_features, summarise)
from gsize.stats import r2
from gsize.tree import RelativeFinder

PRED_FILE = config.TABLES / 'predictions.tsv.gz'

hq = pd.read_csv(config.TABLES / 'analysis_set.tsv.gz', sep='\t', index_col='MOTU')
occ = pd.read_csv(config.TABLES / 'occupancy.tsv.gz', sep='\t', index_col='MOTU')
smp = pd.read_csv(config.TABLES / 'sample_habitats.tsv.gz', sep='\t')
habs = pd.read_csv(config.TABLES / 'subhabitats.tsv', sep='\t', index_col=0)
z = np.load(config.TABLES / 'edges.npz')
motu_ids = np.loadtxt(config.PREPARED / 'motu_ids.txt.gz', dtype=str)
print(f'{len(hq):,} HQ mOTUs, {len(z["a"]):,} edges')

# %% Ecology features (no genome sizes involved)
n_samp = (smp[smp['pass_richness'] & smp['sub_habitat'].isin(occ.columns)]
          .groupby('sub_habitat').size().reindex(occ.columns))
degree = pd.Series(np.bincount(np.concatenate([z['a'], z['b']]), minlength=len(motu_ids)),
                   index=motu_ids)                        # partners in any habitat
eco = ecology.features(hq.index, occ, n_samp, habs['broad_env'], degree, hq['habitat_specificity'])

pairs = partner_pairs(z['a'], z['b'], motu_ids, hq)       # HQ partner pairs (row positions)
print(f'{len(pairs) // 2:,} HQ-HQ partner pairs')
finder = RelativeFinder(str(load.tree_file()), hq.index)
y = hq['y'].to_numpy()

# %% Grouped cross-validation
if not PRED_FILE.exists():
    out = []
    for level in LEVELS:
        grp = hq[level].to_numpy()
        for rep in range(2):
            for k, (tr, te) in enumerate(folds(hq[level], 5, 100 * rep)):
                y_tr = hq['y'].iloc[tr]
                rel_tr = relative_features(finder, hq, tr, tr, level, is_train=True)
                rel_te = relative_features(finder, hq, te, tr, level, is_train=False)
                pm, pn = partner_mean(pairs, y, tr, grp)

                def eco_block(idx):
                    f = eco.iloc[idx].copy()
                    f['partner mean size'] = pm.reindex(idx).fillna(y_tr.mean()).to_numpy()
                    f['n sized partners'] = pn.reindex(idx).fillna(0).to_numpy()
                    return f
                eco_tr, eco_te = eco_block(tr), eco_block(te)
                res = pd.DataFrame({'motu': hq.index[te], 'level': level, 'repeat': rep, 'fold': k,
                                    'y': y[te],
                                    'nn_dist_train': rel_te['nearest relative distance'].to_numpy(),
                                    'global mean': y_tr.mean(),
                                    'taxonomy mean': rel_te['taxonomy mean'].to_numpy(),
                                    'nearest relative': rel_te['nearest relative size'].to_numpy()})
                for m, (Xtr, Xte) in {'rf_relatives': (rel_tr, rel_te),
                                      'rf_ecology': (eco_tr, eco_te),
                                      'rf_combined': (pd.concat([rel_tr, eco_tr], axis=1),
                                                      pd.concat([rel_te, eco_te], axis=1))}.items():
                    res[m] = random_forest(300).fit(Xtr, y_tr).predict(Xte)
                out.append(res)
            print(f'{level}: repeat {rep + 1}/2 done', flush=True)
    pd.concat(out, ignore_index=True).to_csv(PRED_FILE, sep='\t', index=False)
pred = pd.read_csv(PRED_FILE, sep='\t')

# %% R² per hidden level and model (pooled over folds, mean over the 2 repeats)
MODELS = ['global mean', 'taxonomy mean', 'nearest relative', 'rf_relatives', 'rf_ecology', 'rf_combined']
summ = summarise(pred, MODELS)
print(summ.round(3).T)
summ.to_csv(config.TABLES / 'h3_summary.tsv', sep='\t')

# %% Differences between models, 95% CI from a bootstrap over held-out groups
rng = np.random.default_rng(0)
rows, ci_rows = [], []
for level in LEVELS:
    d = pred[pred['level'] == level].merge(hq[[level]], left_on='motu', right_index=True)
    boot = group_bootstrap(d, level, ['rf_relatives', 'rf_ecology', 'rf_combined'], rng)
    for m, b in boot.items():
        ci_rows.append({'level': level, 'model': m, 'R2': summ.loc[level, m],
                        'ci_low': np.percentile(b, 2.5), 'ci_high': np.percentile(b, 97.5)})
    for name, dd in [('ecology alone - relatives', boot['rf_ecology'] - boot['rf_relatives']),
                     ('combined - relatives', boot['rf_combined'] - boot['rf_relatives'])]:
        rows.append({'level': level, 'comparison': name, 'groups': d[level].nunique(),
                     'median': np.median(dd), 'ci_low': np.percentile(dd, 2.5),
                     'ci_high': np.percentile(dd, 97.5), 'share_positive': (dd > 0).mean()})
diff = pd.DataFrame(rows)
print(diff.round(3).to_string(index=False))
diff.to_csv(config.TABLES / 'h3_diff.tsv', sep='\t', index=False)
pd.DataFrame(ci_rows).to_csv(config.TABLES / 'h3_model_ci.tsv', sep='\t', index=False)

# %% MAG caveat: model skill by genome type and broad environment (hidden families)
fam = pred[pred['level'] == 'family'].merge(hq[['genome_type', 'broad_env']],
                                            left_on='motu', right_index=True)
rows = []
for col in ['genome_type', 'broad_env']:
    for val, g in fam.groupby(col):
        rows.append({'split': col, 'group': val, 'n': len(g) // 2,
                     **{m: r2(g['y'], g[m]) for m in ['nearest relative', 'rf_relatives',
                                                      'rf_ecology', 'rf_combined']}})
by_type = pd.DataFrame(rows)
print(by_type.round(2).to_string(index=False))
by_type.to_csv(config.TABLES / 'h3_by_type_env.tsv', sep='\t', index=False)
