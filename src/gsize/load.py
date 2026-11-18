"""Load the prepared analysis inputs (made by scripts/02_prepare_inputs.py)."""

import numpy as np
import pandas as pd
from scipy.sparse import load_npz

from gsize import config


def presence_absence():
    """Presence/absence of every mOTU in every sample.

    Returns (pa, motu_ids, sample_ids):
      pa          sparse 0/1 matrix, rows = mOTUs, columns = samples (CSR format)
      motu_ids    array of mOTU IDs, one per row
      sample_ids  array of sample IDs, one per column
    The row 'mOTUv4.0_unassigned' (reads without a species) is still included;
    analyses drop it where needed.
    """
    pa = load_npz(config.PREPARED / 'presence_absence.npz').tocsr()
    motu_ids = np.loadtxt(config.PREPARED / 'motu_ids.txt.gz', dtype=str)
    sample_ids = np.loadtxt(config.PREPARED / 'sample_ids.txt.gz', dtype=str)
    assert pa.shape == (len(motu_ids), len(sample_ids))
    return pa, motu_ids, sample_ids


def motus():
    """One row per mOTU: representative genome, GTDB taxonomy, genome size and quality."""
    return pd.read_csv(config.PREPARED / 'motus.tsv.gz', sep='\t', index_col='MOTU')


def tree_file():
    """Path of the bacterial tree (Newick; tip labels are mOTU IDs)."""
    return config.PREPARED / 'tree_bacteria.nwk'
