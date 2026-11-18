# Methods and judgement calls

Every choice that could change a result, with the reason and the alternative.
Format: **what was done** — why. *Alternative / what would change.*
Settings live in [`src/gsize/config.py`](../src/gsize/config.py); script numbers refer to `scripts/`.

## Data (steps 1–2)

- **mOTUs v4.0 atlas: 117,411 species-level mOTUs × 112,121 metagenomes**, presence/absence (≥ 1 read).
  The public profiles are v4.1, which only adds samples and mOTUs, so the v4.0 samples and mOTUs
  are taken from it (lists in `resources/`); the counts are identical to v4.0.
- **Genome size, completeness, contamination, MAG status and GTDB R220 taxonomy** come from the
  representative genome of each mOTU (mOTUs-db 4.0 genome metadata).
- **Target = log2(genome size)** — genome sizes are skewed; on log2 a doubling counts the same for
  small and large genomes, and effects read as % differences (100 · (2^β − 1)).
- **Genome type**: MAG, RefSeq isolate (accession with `GCF`), or GenBank non-MAG (single-cell
  genomes and other isolates).

## Genome quality

- **High quality (HQ) = completeness ≥ 90%, contamination < 5%** (MIMAG standard) — incomplete
  genomes look too small, contaminated ones too large. *Strict (≥ 95 / < 2) and loose (≥ 80 / < 5)
  versions are in the robustness check.*
- The filter keeps 58% of mOTUs (RefSeq isolates 98%, MAGs 50%, GenBank non-MAG 40%) and is not
  neutral: it removes 44% of marine mOTUs and 75% of SAR11. **All results are about well-assembled genomes.**
- **MAGs come out ~22% smaller than non-MAGs of the same family** (technical bias). It is controlled
  everywhere: MAG covariate (H2a), genus × MAG null (H2b), MAG-only and isolate-only versions (robustness).
- **HQ applies to genome sizes only, not to ecology** — a low-quality genome still tells where a
  species lives and with whom. All mOTUs count for occupancy and co-occurrence; only HQ mOTUs carry sizes.
- **Bacteria only** in all tree-based analyses (the tree covers bacteria).

## Habitats (step 4)

- **One sub-habitat per sample from SPIRE microntology tags (curated) first, NCBI BioSample text
  second**, with ordered keyword rules; **host-associated rules come first** (a gut sample can also
  carry tags like "wastewater"). Word boundaries matter ("industrialized" contains "dust").
  *Rule-based labels can misclassify single samples; 11,407 samples stay unlabelled, and
  "gut metagenome" samples without a host are left out.*
- **Ocean depth > 200 m = deep** (lower limit of the sunlit zone). Depth from NCBI fields, titles,
  or layer codes (SRF / DCM / MES).
- **A sample needs ≥ 50 detected mOTUs** (shallow samples are noise); **a sub-habitat needs ≥ 100
  such samples** → 19 sub-habitats, 77,715 samples. Vague labels (other, depth unknown, human other,
  food) are never analysed.
- **Main habitat = highest OCCUPANCY** (share of the habitat's samples), not the highest count —
  otherwise big habitats (human gut, 53k samples) would always win. The mOTU must occur in ≥ 20
  samples there. *This under-assigns huge, heterogeneous habitats; 86% of mOTUs get the same main
  habitat either way.*
- **Analysis set: 35,714 HQ bacterial mOTUs in the tree with a main habitat.**

## H1 — inheritance (step 6)

- **Honest R² = leave-one-out group mean** (each mOTU predicted by the other members of its group),
  falling back to the rank above for single-member groups — otherwise 1-member genera would
  "predict themselves" and R² would look better than it is.
- **Nearest relative by an exact tree walk** (`src/gsize/tree.py`) instead of a distance matrix
  (66k² ≈ 35 GB); checked against brute force. The tree has 59 slightly negative branch lengths
  (a FastTree artifact), so the early-stop shortcut is switched off automatically.
- 95% CIs: bootstrap over species (1,000 resamples).

## H2a — habitat among relatives (step 7)

- **log2 size ~ habitat + family (or genus) fixed effects**: only relatives are compared; only groups
  present in both habitats count. Cluster-robust 95% CIs (by group); Holm correction over 14
  contrasts. Contrasts with < 10 shared families are dropped.
- **Genus level is always shown next to family.** Family = more groups (power); genus = strictest
  and possibly over-correcting (habitat shifts can create new genera). Dropping it would hide that
  the mouth effect vanishes within genera (−26% → 0%). Effects that survive both levels (soil,
  sediment, pig gut) are the strongest claims.

## H2b — co-occurrence (step 8)

- **Edge = co-occurs ≥ 2× more than a richness-aware expectation AND hypergeometric BH q < 0.001**,
  within each sub-habitat, among mOTUs in ≥ 20 of its samples. The richness-aware expectation
  (p_i(s) = min(1, k_i r_s / Σr)) removes the artifact that rich samples contain more of everything.
  It is the analytical version of a fixed-row-and-column-sum null. *A permutation (curveball) null
  was not run.*
- p-values only for candidate pairs (ratio ≥ 2); all other pairs count as p = 1 in the BH correction
  (can only make q larger → conservative). 48.6 M edges; networks are dense (6–25% of pairs), so
  "partner" means "co-occurs more than expected", not interaction.
- **Test = sizes shuffled 200× within family / genus / genus × MAG status.** Shuffling within a
  group keeps what relatedness explains. Genus × MAG because partners often come from the same
  study and are both MAGs (which come out too small).
- Pooled effect: an edge found in several habitats counts once per habitat.

## H3 — prediction (step 9)

- **Grouped cross-validation: 5 folds, whole genera / families / orders hidden, 2 repeats** with
  different splits — simulates "no close relative is known".
- **Leave-own-group-out features for TRAINING rows.** Without this, training rows see very close
  relatives while test rows only see distant ones; the model then trusts relatives too much and the
  combined model got worse than ecology alone. Training rows therefore get relatives, taxonomy means
  and partners from outside their own hidden group, exactly like test rows.
- **No leakage**: every feature that uses genome sizes (nearest relative, taxonomy mean, partner
  sizes) comes from training mOTUs only. Ecology features (occupancy, broad environments, evenness,
  prevalence, specificity, number of partners) contain no genome sizes.
- **Random forest: 300 trees, min_samples_leaf = 3, max_features = 0.5, not tuned** (standard
  settings; tuning would need nested CV).
- **R² (not AUC)**: the target is continuous. 95% CIs by bootstrapping held-out GROUPS (the
  independent units), not species.
- **Main message = "ecology ADDS to relatives"** (combined − relatives), significant at every level.
  "Ecology alone beats relatives" holds only for hidden orders.
- **Sensitivity (step 10)**: a stronger relatives model (5 nearest relatives, weighted mean) and
  ecology without partner sizes (partners are often relatives). Ecology still adds at every level.

## Robustness (step 11)

Seven versions: main; MAGs only; RefSeq isolates only; strict QC; loose QC; no SAR11
(Pelagibacteraceae); and the largest study of every habitat removed (occupancy, main habitats and
networks recomputed). H3 here uses a lighter setting (1 split, 200 trees), so its values differ
slightly from step 9. All headline results hold; the only exception is "ecology alone > relatives
for hidden orders" among MAGs only (+0.08, interval includes 0).

## Limitations

1. Associations, not causes (e.g. large-genome lineages may simply colonise soil better).
2. MAG bias is controlled but cannot be removed.
3. Habitat labels are rule-based; some habitats come from few studies.
4. Occupancy-based main habitats under-assign large, heterogeneous habitats.
5. Co-occurrence uses an analytical null only; dense networks.
6. The HQ filter removes half of the MAGs and most SAR11.
7. Random forests are not tuned.
