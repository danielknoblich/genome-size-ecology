# =============================================================================
# Step 5 — one table with everything we know about each mOTU
#
# For every mOTU: taxonomy, genome size and quality, genome type, whether it is in the
# tree, and where it lives (occupancy in each kept sub-habitat, main habitat, specificity).
# Only samples with >= 50 detected mOTUs in a kept sub-habitat are used.
#
# High quality (HQ) = completeness >= 90% and contamination < 5% (MIMAG standard).
# The analysis set of all later steps = HQ bacteria that are in the tree and have a main habitat.
#
# Outputs (results/tables/):
#   motu_table.tsv.gz   one row per mOTU
#   occupancy.tsv.gz    share of each habitat's samples in which each mOTU occurs
# Runtime: ~1 minute.
# =============================================================================

# %% Setup
import re

import numpy as np
import pandas as pd

from gsize import config, ecology, load

pa, motu_ids, sample_ids = load.presence_absence()
smp = pd.read_csv(config.TABLES / 'sample_habitats.tsv.gz', sep='\t')
habs = pd.read_csv(config.TABLES / 'subhabitats.tsv', sep='\t', index_col=0)
KEPT = habs.index[habs['kept']].tolist()
use = (smp['pass_richness'] & smp['sub_habitat'].isin(KEPT)).to_numpy()
print(f'{use.sum():,} samples in {len(KEPT)} kept sub-habitats')

# %% Occupancy per habitat
counts, n = ecology.habitat_counts(pa, motu_ids, smp['sub_habitat'].to_numpy(), KEPT, use)
counts = counts.drop(index=config.UNASSIGNED)
counts.index.name = 'MOTU'
occ = counts / n                                          # share of the habitat's samples

# %% mOTU table
t = load.motus().reindex(occ.index)                       # taxonomy, genome size and quality
t['genome_type'] = np.where(t['is_mag'] == True, 'MAG',
                            np.where(t['GENOME'].str.contains('_GCF-'), 'RefSeq isolate',
                                     'GenBank non-MAG'))
t['hq'] = (t['completeness'] >= config.MIN_COMPLETENESS) & (t['contamination'] < config.MAX_CONTAMINATION)
with open(load.tree_file()) as fh:
    tips = set(re.findall(r'[(,]([^():,;]+):', fh.read()))   # tip labels = mOTU IDs
t['in_tree'] = t.index.isin(tips)
t['prevalence'] = counts.sum(axis=1)                      # samples (kept habitats) with the mOTU
t['main_habitat'], t['n_in_main_habitat'], t['habitat_specificity'] = ecology.main_habitat(occ, counts)
t['broad_env'] = t['main_habitat'].map(habs['broad_env'])

t.to_csv(config.TABLES / 'motu_table.tsv.gz', sep='\t')
occ.to_csv(config.TABLES / 'occupancy.tsv.gz', sep='\t')

hqb = t[t['hq'] & (t['domain'] == 'Bacteria') & t['in_tree'] & t['main_habitat'].notna()]
print(f'analysis set (HQ bacteria in the tree with a main habitat): {len(hqb):,} mOTUs')
print(hqb.groupby('main_habitat')['genome_size_mb'].agg(['size', 'median']).round(2)
      .sort_values('median').to_string())
