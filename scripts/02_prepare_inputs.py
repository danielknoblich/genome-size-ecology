# =============================================================================
# Step 2 — build the analysis inputs from the downloaded files
#
# The analysis uses the mOTUs v4.0 atlas: 117,412 mOTUs x 112,121 samples.
# The public profiles are version 4.1, which only ADDS 2,893 samples and 2,152 mOTUs
# (species clusters and the counts of the old samples are unchanged). So we keep exactly
# the v4.0 samples and mOTUs, listed in resources/atlas_v4.0_*_ids.txt.gz.
# One v4.0 sample and one v4.0 mOTU are missing from v4.1 because they had no reads
# at all; they stay in the lists and simply get an empty row / column.
#
# Outputs (data/prepared/):
#   presence_absence.npz       0/1 matrix, rows = mOTUs, columns = samples
#   motu_ids.txt.gz            row labels
#   sample_ids.txt.gz          column labels
#   motus.tsv.gz               one row per mOTU: representative genome, GTDB taxonomy,
#                              genome size, completeness, contamination, MAG status
#   tree_bacteria.nwk          bacterial tree, tip labels = mOTU IDs
# Runtime: ~2 minutes; needs ~4 GB of memory (the genome metadata table is large).
# =============================================================================

# %% Setup
import gzip
import shutil

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix, load_npz, save_npz

from gsize import config

config.PREPARED.mkdir(parents=True, exist_ok=True)

# %% 1. Read counts (v4.1) -> presence/absence for the v4.0 samples and mOTUs
counts = load_npz(config.RAW / 'motus41.profiles_sparse.npz').tocoo()
motus41 = np.loadtxt(config.RAW / 'motus41.profiles_motu_index.csv.gz', dtype=str)
samples41 = np.loadtxt(config.RAW / 'motus41.profiles_sample_index.csv.gz', dtype=str)
print(f'v4.1 profiles: {counts.shape[0]:,} mOTUs x {counts.shape[1]:,} samples')

motu_ids = np.loadtxt(config.RESOURCES / 'atlas_v4.0_motu_ids.txt.gz', dtype=str)
sample_ids = np.loadtxt(config.RESOURCES / 'atlas_v4.0_sample_ids.txt.gz', dtype=str)
print(f'v4.0 atlas:    {len(motu_ids):,} mOTUs x {len(sample_ids):,} samples')
print('  v4.0 mOTUs not in v4.1:  ', ', '.join(sorted(set(motu_ids) - set(motus41))))
print('  v4.0 samples not in v4.1:', ', '.join(sorted(set(sample_ids) - set(samples41))))

# For every v4.1 row (column): its position in the v4.0 matrix, or -1 if it is new in v4.1.
new_row = pd.Series(np.arange(len(motu_ids)), index=motu_ids).reindex(motus41)
new_col = pd.Series(np.arange(len(sample_ids)), index=sample_ids).reindex(samples41)
new_row = new_row.fillna(-1).astype(int).to_numpy()
new_col = new_col.fillna(-1).astype(int).to_numpy()

# The sparse matrix is a list of (row, column, count) entries.
# Keep the entries whose mOTU and sample both exist in v4.0, and move them to their
# v4.0 positions. Present = at least one read, so every kept entry becomes a 1.
r = new_row[counts.row]
c = new_col[counts.col]
keep = (r >= 0) & (c >= 0) & (counts.data > 0)
pa = coo_matrix((np.ones(keep.sum(), dtype=np.int8), (r[keep], c[keep])),
                shape=(len(motu_ids), len(sample_ids))).tocsr()
print(f'presence/absence: {pa.shape[0]:,} x {pa.shape[1]:,}, {pa.nnz:,} detections')

save_npz(config.PREPARED / 'presence_absence.npz', pa)
np.savetxt(config.PREPARED / 'motu_ids.txt.gz', motu_ids, fmt='%s')
np.savetxt(config.PREPARED / 'sample_ids.txt.gz', sample_ids, fmt='%s')

# %% 2. One row per mOTU: its representative genome from the genome metadata
meta = pd.read_csv(config.RAW / 'mOTUs4.0_genome-metadata-20250702.alpha.tsv.gz', sep='\t',
                   usecols=['MOTU4', 'GENOME', 'IS_REP', 'DOMAIN', 'PHYLUM', 'CLASS', 'ORDER',
                            'FAMILY', 'GENUS', 'SPECIES', 'GENOME_SIZE', 'COMPLETENESS',
                            'CONTAMINATION', 'IS_MAG'])
reps = meta[meta['IS_REP'] == 1]                      # 1 representative genome per mOTU
assert reps['MOTU4'].is_unique

motus = pd.DataFrame({
    'MOTU': reps['MOTU4'],
    'GENOME': reps['GENOME'],
    'domain': reps['DOMAIN'], 'phylum': reps['PHYLUM'], 'class': reps['CLASS'],
    'order': reps['ORDER'], 'family': reps['FAMILY'], 'genus': reps['GENUS'],
    'species': reps['SPECIES'],                       # GTDB R220 taxonomy
    'genome_size_mb': reps['GENOME_SIZE'] / 1e6,
    'completeness': reps['COMPLETENESS'],
    'contamination': reps['CONTAMINATION'],
    'is_mag': reps['IS_MAG'].astype(bool),
}).set_index('MOTU').sort_index()
print(f'mOTUs with a representative genome: {len(motus):,} ({motus["is_mag"].mean():.0%} MAGs)')
motus.to_csv(config.PREPARED / 'motus.tsv.gz', sep='\t')

# %% 3. Tree: unzip (tip labels are already mOTU IDs)
with gzip.open(config.RAW / 'mOTUs4.0_bacteria.nwk.gz', 'rb') as src, \
        open(config.PREPARED / 'tree_bacteria.nwk', 'wb') as dst:
    shutil.copyfileobj(src, dst)

print(f'\nPrepared inputs are in {config.PREPARED}')
