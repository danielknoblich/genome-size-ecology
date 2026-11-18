# =============================================================================
# Step 7 — H2a: does habitat go with genome size AMONG RELATIVES?
#
# Habitats differ in genome size, but each habitat is dominated by different lineages.
# To separate the two, each contrast "B vs A" (main habitats) is fitted three times:
#   all mOTUs:      log2 size ~ is_B                (ignores ancestry)
#   within family:  log2 size ~ is_B + C(family)    (compares only members of the same family)
#   within genus:   log2 size ~ is_B + C(genus)     (strictest: members of the same genus)
# Only families / genera present on both sides count. 95% CIs are cluster-robust
# (by family / genus), p-values Holm-corrected over all contrasts (family level).
# Robustness: family level + MAG status as a covariate (MAGs come out ~20% smaller).
# Contrasts with < 10 families on both sides are dropped.
#
# Output (results/tables/): h2a_contrasts.tsv  (effects on the log2 scale; % = 100 * (2^beta - 1))
# Runtime: ~1 minute.
# =============================================================================

# %% Setup
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

from gsize import config
from gsize.stats import pct

MIN_FAMILIES = 10

hq = pd.read_csv(config.TABLES / 'analysis_set.tsv.gz', sep='\t', index_col='MOTU')
hq['is_mag'] = hq['is_mag'].astype(bool)

# (label, A = reference, B = comparison)
CONTRASTS = [
    ('Ocean: deep vs surface', 'Marine: surface', 'Marine: deep'),
    ('Ocean: coastal vs surface', 'Marine: surface', 'Marine: coastal'),
    ('Marine sediment vs surface water', 'Marine: surface', 'Marine: sediment'),
    ('Freshwater (lake) vs marine surface', 'Marine: surface', 'Freshwater: lake'),
    ('Freshwater (lake) vs coastal', 'Marine: coastal', 'Freshwater: lake'),
    ('Soil vs freshwater (lake)', 'Freshwater: lake', 'Soil'),
    ('Soil vs plant-associated', 'Plant-associated', 'Soil'),
    ('Built environment vs soil', 'Soil', 'Built environment'),
    ('Sewage vs human gut', 'Human: gut', 'Wastewater/sewage'),
    ('Human: oral vs gut', 'Human: gut', 'Human: oral'),
    ('Human: skin vs gut', 'Human: gut', 'Human: skin'),
    ('Gut: pig vs human', 'Human: gut', 'Animal: pig gut'),
    ('Gut: other mammal vs human', 'Human: gut', 'Animal: other mammal'),
    ('Rumen vs ruminant feces', 'Animal: ruminant feces', 'Animal: rumen'),
]


def fit(d, group=None, extra=''):
    """Effect of habitat B on log2 size; with `group`, only within that group (fixed effects)."""
    if group is None:
        m = smf.ols('y ~ is_B' + extra, data=d).fit(cov_type='HC1')
    else:
        both = d.groupby(group)['is_B'].nunique()
        d = d[d[group].isin(both.index[both == 2])]       # groups present in both habitats
        if d[group].nunique() < 3:
            return None
        m = smf.ols(f'y ~ is_B + C({group})' + extra, data=d).fit(
            cov_type='cluster', cov_kwds={'groups': pd.factorize(d[group])[0]})
    lo, hi = m.conf_int().loc['is_B']
    return {'beta': m.params['is_B'], 'lo': lo, 'hi': hi, 'p': m.pvalues['is_B'],
            'n_groups': d[group].nunique() if group else np.nan, 'n_motus': len(d)}


# %% Fit every contrast
rows = []
for label, a, b in CONTRASTS:
    d = hq[hq['main_habitat'].isin([a, b])].copy()
    d['is_B'] = (d['main_habitat'] == b).astype(int)
    both_fam = (d.groupby('family')['is_B'].nunique() == 2).sum()
    if both_fam < MIN_FAMILIES:
        print(f'skip {label}: only {both_fam} families on both sides')
        continue
    row = {'contrast': label, 'A': a, 'B': b,
           'n_A': int((d['is_B'] == 0).sum()), 'n_B': int(d['is_B'].sum())}
    for name, grp, extra in [('naive', None, ''), ('family', 'family', ''), ('genus', 'genus', ''),
                             ('family_mag', 'family', ' + is_mag')]:
        res = fit(d, grp, extra)
        if res:
            row.update({f'{name}_{k}': v for k, v in res.items()})
    rows.append(row)
res = pd.DataFrame(rows).set_index('contrast')
res['family_p_holm'] = multipletests(res['family_p'], method='holm')[1]
res.to_csv(config.TABLES / 'h2a_contrasts.tsv', sep='\t')

# %% Readable summary: % difference of B relative to A
show = res[['n_A', 'n_B', 'family_n_groups', 'genus_n_groups']].copy()
for k in ['naive', 'family', 'genus', 'family_mag']:
    show[f'{k} %'] = pct(res[f'{k}_beta']).round(1)
show['family CI'] = [f'[{pct(l):.0f}, {pct(h):.0f}]' for l, h in zip(res['family_lo'], res['family_hi'])]
show['Holm p'] = res['family_p_holm'].map(lambda p: f'{p:.2g}')
pd.set_option('display.width', 250)
print(show.to_string())
