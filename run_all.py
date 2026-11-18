"""Run the whole analysis, from the download to the figures, and print the key numbers.

    uv run python run_all.py

Steps run in order and stop at the first error. Steps that cache their slow part
(co-occurrence edges, random-forest predictions) reuse it; delete results/ for a full rerun.
The optional NCBI download (step 3) is skipped: its result ships with the repository.
Takes about 50 minutes on a laptop with 8 cores and 16 GB of memory.
"""

import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

from gsize import config

REPO = Path(__file__).resolve().parent
STEPS = ['01_download', '02_prepare_inputs', '04_habitats', '05_motu_table',
         '06_h1_inheritance', '07_h2a_habitat_within_lineage', '08_h2b_cooccurrence',
         '09_h3_prediction', '10_h3_sensitivity', '11_robustness', '12_figures']

start = time.time()
for step in STEPS:
    t0 = time.time()
    print(f'\n=== {step} ===', flush=True)
    result = subprocess.run([sys.executable, str(REPO / 'scripts' / f'{step}.py')], cwd=REPO)
    if result.returncode != 0:
        sys.exit(f'{step} failed (exit code {result.returncode})')
    print(f'--- {step} done in {(time.time() - t0) / 60:.1f} min', flush=True)

# %% Key numbers (compare with the README)
T = config.TABLES
h1 = pd.read_csv(T / 'h1_by_rank.tsv', sep='\t', index_col=0)['honest_R2']
h2a = pd.read_csv(T / 'h2a_contrasts.tsv', sep='\t', index_col=0)
coh = pd.read_csv(T / 'h2b_coherence.tsv', sep='\t', index_col=0).loc['ALL habitats pooled']
diff = pd.read_csv(T / 'h3_diff.tsv', sep='\t').set_index(['comparison', 'level'])['median']
pct = lambda b: 100 * (2 ** b - 1)

print(f'\nAll steps done in {(time.time() - start) / 60:.0f} min. Key numbers:')
print(f'  H1   genus R² {h1["genus"]:.2f}, nearest relative R² {h1["nearest relative"]:.2f}')
print(f'  H2a  soil vs freshwater within genus {pct(h2a.loc["Soil vs freshwater (lake)", "genus_beta"]):+.0f}%, '
      f'pig vs human gut within genus {pct(h2a.loc["Gut: pig vs human", "genus_beta"]):+.0f}%')
print(f'  H2b  partners more similar than within genus x MAG: {coh["genus_x_mag_effect_pct"]:.1f}%')
print('  H3   ecology adds to relatives (R²): ' + ', '.join(
    f'{lvl} {diff[("combined - relatives", lvl)]:+.2f}' for lvl in ['genus', 'family', 'order']))
