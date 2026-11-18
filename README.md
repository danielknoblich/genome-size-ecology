# Written in ancestry, read through ecology: what predicts bacterial genome size?

> **Relatives predict most of a microbe's genome size, but where and with whom it lives
> adds information they miss — most of all when no close relative is known.**

Bacterial genomes range more than 100-fold in size. Part of this is inherited, and part is
thought to reflect ecology (small genomes in the open ocean, large ones in soil). Because
relatives also tend to live in similar places, the two are tangled up. This project
separates them in the public mOTUs v4 atlas: **117,411 species (mOTUs) in 112,121
metagenomes**.

<!-- TODO stage 3: key figure (docs/figures/h3.png) -->

## Question and hypotheses

| | Hypothesis | Test | Result |
|---|---|---|---|
| **H1** | Genome size is inherited | Predict each species from its relatives (leave-one-out), by taxonomic rank and by tree distance | Close relatives explain ~80% (genus R² 0.83); distant ones barely help |
| **H2a** | Habitat matters among relatives | Genome size ~ habitat + family / genus | Ocean differences are lineage effects; soil (+12%), sediment and pig gut (−8%) remain within genera |
| **H2b** | Co-occurring species have similar sizes beyond relatedness | Size difference of co-occurrence partners vs sizes shuffled within genus × MAG status | Small but robust (3.3% more similar), mainly in host-associated habitats and soil |
| **H3** | Ecology adds predictive information, most when relatives are distant | Random forests with relatives / ecology / both; whole genera, families or orders hidden | Ecology adds at every level: R² +0.09 (new genus), +0.21 (new family), +0.42 (new order) |

These are associations, not causes. MAG bias and rule-based habitat labels are controlled;
all results hold in seven robustness versions. Details: [docs/methods.md](docs/methods.md).

## Quick start

You need [uv](https://docs.astral.sh/uv/) (it installs the right Python and packages).

```bash
git clone https://github.com/danielknoblich/genome-size-ecology.git
cd genome-size-ecology
uv sync
uv run python scripts/01_download.py         # ~320 MB of public data, checksum-verified
uv run python scripts/02_prepare_inputs.py   # rebuilds the exact v4.0 analysis inputs
```

<!-- TODO stage 2/3: run_all.py, total runtime, memory -->

Data and results are written to `data/` and `results/` inside the repository. To put them
elsewhere, set `GSIZE_DATA_DIR` and `GSIZE_RESULTS_DIR`.

## Pipeline

| Step | Script | What it does | Runtime |
|---|---|---|---|
| 1 | `01_download.py` | Downloads the public data and checks every file's MD5 checksum | ~1 min |
| 2 | `02_prepare_inputs.py` | Keeps the v4.0 samples and mOTUs, presence/absence, one row per mOTU, tree | ~20 s, 3 GB RAM |

<!-- TODO stage 2: habitats, mOTU table, H1, H2a, H2b, H3, sensitivity, robustness, figures -->

## Data

All inputs are public and are downloaded by `01_download.py` (sources and checksums:
[resources/downloads.tsv](resources/downloads.tsv)).

| Data | Source | Licence |
|---|---|---|
| Species profiles of 115k metagenomes (mOTUs v4.1; the v4.0 subset is used) | [Zenodo 10.5281/zenodo.21509551](https://doi.org/10.5281/zenodo.21509551) | CC BY 4.0 |
| Genome metadata of mOTUs-db 4.0 (size, completeness, contamination, MAG status, GTDB R220 taxonomy) | [Sunagawa lab server](https://sunagawalab.ethz.ch/share/MOTUS/database/4.0/data/) | CC BY 4.0 |
| Bacterial tree of the mOTUs v4 representative genomes | [Zenodo 10.5281/zenodo.17670533](https://doi.org/10.5281/zenodo.17670533) | CC BY 4.0 |
| Habitat tags per sample (SPIRE microntology) | [SPIRE](https://spire.embl.de) · [microntology](https://github.com/grp-schmidt/microntology) | see source |
| Sample descriptions for untagged samples | [NCBI BioSample](https://www.ncbi.nlm.nih.gov/biosample) | public domain |

`resources/` also contains the lists of the 117,412 mOTU and 112,121 sample IDs of the v4.0
atlas, so that the analysis uses exactly the same samples as the original.

<!-- TODO: citations of the mOTUs papers -->

## Repository layout

```
scripts/      the pipeline, numbered in run order
src/gsize/    shared code: settings (config.py), loading, tree search, statistics, plots
resources/    small files shipped with the repository (download list, sample and mOTU IDs)
docs/         methods and judgement calls
data/         downloaded and prepared data (created by the scripts, not in git)
results/      tables and figures (created by the scripts, not in git)
```

## Context

Project of the ETH Zürich block course *Microbial Community Genomics* (551-1119-00L,
autumn 2026) in the [Sunagawa lab](https://sunagawalab.ethz.ch). Thanks to Adrián A. Davín
and Martin Sperfeld for supervision and data.

## Licence

Code: [MIT](LICENSE). The data belong to their authors and are used under their licences
(see above).
