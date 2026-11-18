# Written in ancestry, read through ecology: what predicts bacterial genome size?

> **Relatives predict most of a microbe's genome size, but where and with whom it lives
> adds information they miss — most of all when no close relative is known.**

Bacterial genomes range more than 100-fold in size. Part of this is inherited, and part is
thought to reflect ecology (small genomes in the open ocean, large ones in soil). Because
relatives also tend to live in similar places, the two are tangled up. This project
separates them in the public mOTUs v4 atlas: **117,411 species (mOTUs) in 112,121
metagenomes**, of which 35,714 high-quality bacterial species are analysed.

<p align="center">
  <img src="docs/figures/h1_by_rank.png" width="48%" alt="R² of predicting genome size from relatives, by taxonomic rank">
  <img src="docs/figures/h3_prediction.png" width="48%" alt="R² of random forests using relatives, ecology or both, for hidden genera, families and orders">
</p>

*Left: the closer the relatives, the better they predict genome size (honest leave-one-out R²).
Right: when whole genera, families or orders are hidden, a random forest that also knows
where and with whom a species lives (black) beats one that only knows its relatives (red).
Error bars: 95% bootstrap intervals.*

## Question and hypotheses

| | Hypothesis | Test | Result |
|---|---|---|---|
| **H1** | Genome size is inherited | Predict each species from its relatives (leave-one-out), by taxonomic rank and by tree distance | Close relatives explain ~80% (genus R² 0.83); distant ones barely help |
| **H2a** | Habitat matters among relatives | Genome size ~ habitat + family / genus | Ocean differences are lineage effects; soil (+12%) and pig gut (−8%) remain within genera |
| **H2b** | Co-occurring species have similar sizes beyond relatedness | Size difference of co-occurrence partners vs sizes shuffled within genus × MAG status | Small but robust (3.3% more similar), mainly in host-associated habitats and soil |
| **H3** | Ecology adds predictive information, most when relatives are distant | Random forests with relatives / ecology / both; whole genera, families or orders hidden | Ecology adds at every level: R² +0.09 (new genus), +0.20 (new family), +0.42 (new order) |

These are associations, not causes. MAG bias and rule-based habitat labels are controlled,
and all results hold in seven robustness versions of the data. All methods and judgement
calls: [docs/methods.md](docs/methods.md).

## Quick start

You need [uv](https://docs.astral.sh/uv/) (it installs the right Python version and packages)
and about 1 GB of free disk space.

```bash
git clone https://github.com/danielknoblich/genome-size-ecology.git
cd genome-size-ecology
uv sync
uv run python run_all.py
```

`run_all.py` downloads the public data (~320 MB, checksum-verified), runs every step and
prints the key numbers at the end. It takes about **50 minutes** on a laptop with 8 cores and
16 GB of memory (peak use ~4.5 GB). Tables go to `results/tables/`, figures to `results/figures/`.
To keep data or results elsewhere, set `GSIZE_DATA_DIR` and `GSIZE_RESULTS_DIR`.

Each script can also be run on its own (`uv run python scripts/06_h1_inheritance.py`); they are
written in `# %%` cells, so they can be stepped through in an editor such as Positron or VS Code.

## Pipeline

| Step | Script | What it does | Runtime |
|---|---|---|---|
| 1 | `01_download.py` | Downloads the public data and checks every file's MD5 checksum | ~1 min |
| 2 | `02_prepare_inputs.py` | Keeps the v4.0 samples and mOTUs; presence/absence, one row per mOTU, tree | ~20 s |
| 3 | `03_fetch_ncbi.py` | *Optional.* Re-downloads the NCBI sample descriptions that ship in `resources/` | ~1–2 h |
| 4 | `04_habitats.py` | One sub-habitat per sample (SPIRE tags, then NCBI text; ordered keyword rules) | ~10 s |
| 5 | `05_motu_table.py` | Genome quality, genome type, occupancy per habitat, main habitat | ~10 s |
| 6 | `06_h1_inheritance.py` | **H1**: honest R² of relatives by rank and by tree distance | ~30 s |
| 7 | `07_h2a_habitat_within_lineage.py` | **H2a**: 14 habitat contrasts, all / within family / within genus | ~5 s |
| 8 | `08_h2b_cooccurrence.py` | **H2b**: co-occurrence networks; partner size similarity vs shuffled sizes | ~10 min |
| 9 | `09_h3_prediction.py` | **H3**: random forests (relatives / ecology / both), hidden genera, families, orders | ~10 min |
| 10 | `10_h3_sensitivity.py` | H3 with 5 relatives and ecology without partner sizes | ~10 min |
| 11 | `11_robustness.py` | All key results in 7 versions of the data | ~25 min |
| 12 | `12_figures.py` | All figures from the result tables | ~10 s |

Shared code lives in `src/gsize/`: settings and thresholds (`config.py`), loading (`load.py`,
`samples.py`), habitats and ecology features (`ecology.py`), the exact nearest-relative search on
the tree (`tree.py`), co-occurrence networks (`cooccurrence.py`), the prediction set-up
(`prediction.py`), statistics (`stats.py`) and figure style (`plotting.py`).

## Data

All inputs are public and downloaded by `01_download.py` (sources and checksums:
[resources/downloads.tsv](resources/downloads.tsv)).

| Data | Source | Licence |
|---|---|---|
| Species profiles of 115k metagenomes (mOTUs v4.1; the v4.0 subset is used) | [Zenodo 10.5281/zenodo.21509551](https://doi.org/10.5281/zenodo.21509551) | CC BY 4.0 |
| Genome metadata of mOTUs-db 4.0 (size, completeness, contamination, MAG status, GTDB R220 taxonomy) | [Sunagawa lab server](https://sunagawalab.ethz.ch/share/MOTUS/database/4.0/data/) | CC BY 4.0 |
| Bacterial tree of the mOTUs v4 representative genomes | [Zenodo 10.5281/zenodo.17670533](https://doi.org/10.5281/zenodo.17670533) | CC BY 4.0 |
| Habitat tags per sample (SPIRE microntology) | [SPIRE](https://spire.embl.de) · [microntology](https://github.com/grp-schmidt/microntology) | see source |
| Sample descriptions for samples without SPIRE tags | [NCBI BioSample](https://www.ncbi.nlm.nih.gov/biosample) | public domain |

`resources/` also contains the IDs of the 117,412 mOTUs and 112,121 samples of the v4.0 atlas
and the NCBI sample descriptions used (downloaded November 2026), so the analysis uses exactly
the same data as the original.

If you use these data, please cite the mOTUs database: Dmitrijeva M. et al. (2025) *The mOTUs
online database provides web-accessible genomic context to taxonomic profiling of microbial
communities.* Nucleic Acids Research 53: D797–D805.
[doi:10.1093/nar/gkae1004](https://doi.org/10.1093/nar/gkae1004), and the Zenodo records above.

## Repository layout

```
run_all.py    runs the whole analysis
scripts/      the pipeline, numbered in run order
src/gsize/    shared code (see above)
resources/    small files shipped with the repository (download list, IDs, NCBI descriptions)
docs/         methods and judgement calls; README figures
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
