"""Where files live, and every analysis setting in one place.

Each setting has a one-line reason. The full reasoning is in docs/methods.md.
"""

import os
from pathlib import Path

# ----------------------------------------------------------------------------
# Folders
# ----------------------------------------------------------------------------
# The repository folder (two levels above this file: src/gsize/config.py).
REPO = Path(__file__).resolve().parents[2]

# Data and results live inside the repository by default (both are in .gitignore).
# To keep the ~400 MB of data somewhere else, set the environment variable
# GSIZE_DATA_DIR before running, e.g.  export GSIZE_DATA_DIR=/Volumes/disk/gsize-data
DATA = Path(os.environ.get('GSIZE_DATA_DIR', REPO / 'data'))
RAW = DATA / 'raw'              # downloaded files, exactly as published
PREPARED = DATA / 'prepared'    # the analysis inputs, built from RAW by 02_prepare_inputs.py
RESULTS = Path(os.environ.get('GSIZE_RESULTS_DIR', REPO / 'results'))
TABLES = RESULTS / 'tables'
FIGURES = RESULTS / 'figures'
RESOURCES = REPO / 'resources'  # small files that ship with the repository

# ----------------------------------------------------------------------------
# Genome quality
# ----------------------------------------------------------------------------
MIN_COMPLETENESS = 90      # MIMAG "high quality": incomplete genomes look too small
MAX_CONTAMINATION = 5      # MIMAG "high quality": contaminated genomes look too large

# ----------------------------------------------------------------------------
# Samples and habitats
# ----------------------------------------------------------------------------
UNASSIGNED = 'mOTUv4.0_unassigned'  # pseudo-row for reads not assigned to any species
MIN_RICHNESS = 50          # a sample needs >= 50 detected mOTUs (shallow samples are noise)
MIN_SAMPLES_HABITAT = 100  # a sub-habitat is analysed only with >= 100 such samples
DEEP_M = 200               # ocean deeper than 200 m = "deep" (below the sunlit zone)
MIN_PREV = 20              # an mOTU needs >= 20 samples in a habitat to count there
