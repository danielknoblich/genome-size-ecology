# =============================================================================
# Step 4 — one sub-habitat per sample
#
# Labels come from two sources, in this order:
#   1. SPIRE microntology tags (curated habitat terms, e.g. "aquatic:marine | ...")
#   2. NCBI BioSample text, for samples without SPIRE tags
# Ordered keyword rules turn the text into ONE sub-habitat (first matching rule wins;
# host-associated rules come first, because e.g. a gut sample can also carry tags like
# "wastewater"). Marine water is split by depth: > 200 m = deep, otherwise surface;
# coastal water is its own class.
# A sub-habitat is analysed if it has >= 100 samples with >= 50 detected mOTUs.
#
# Outputs (results/tables/):
#   sample_habitats.tsv.gz   one row per sample: study, accession, richness, depth,
#                            label source, sub-habitat, broad environment
#   subhabitats.tsv          one row per sub-habitat: sample counts, studies, kept or not
# Runtime: ~1 minute.
# =============================================================================

# %% Setup
import re

import numpy as np
import pandas as pd

from gsize import config, load, samples

config.TABLES.mkdir(parents=True, exist_ok=True)

# %% 1. Samples, accessions, richness
pa, motu_ids, sample_ids = load.presence_absence()
s = pd.DataFrame({'sample_id': sample_ids, 'richness': samples.richness(pa, motu_ids)})
s['study'] = s['sample_id'].str.split('_').str[0]
s['accession'] = samples.accessions(sample_ids)
s['pass_richness'] = s['richness'] >= config.MIN_RICHNESS

# %% 2. SPIRE term names per sample (e.g. "aquatic:marine | aquatic:pelagic:epipelagic")
terms = samples.microntology_terms()
id2term = dict(zip(terms['id'], terms['term']))
s['spire_text'] = s['accession'].map(samples.spire_tags()).map(
    lambda t: ' | '.join(id2term.get(x, '') for x in t.split(';') if x) if isinstance(t, str) else np.nan)

# %% 3. NCBI text and sampling depth
ncbi = samples.ncbi_attributes().dropna(subset=['value'])
txt = (ncbi[ncbi['attribute'].isin(samples.TEXT_FIELDS)].groupby('accession')['value']
       .agg(lambda v: ' | '.join(map(str, v))).str.lower())
s['ncbi_text'] = s['accession'].map(txt)


def first_number(text):
    m = re.search(r'\d+(?:\.\d+)?', str(text))
    return float(m.group()) if m else np.nan


# depth from a depth field; otherwise from titles like "... (500 m)"
d = ncbi[ncbi['attribute'].isin(samples.DEPTH_FIELDS)].copy()
d['depth_m'] = d['value'].map(first_number)
depth = d.dropna(subset=['depth_m']).groupby('accession')['depth_m'].first()
titles = ncbi[ncbi['attribute'] == 'title'].drop_duplicates('accession').set_index('accession')['value']
depth = depth.combine_first(titles.str.extract(r'\((\d+(?:\.\d+)?) ?m\)')[0].astype(float).dropna())
s['depth_m'] = s['accession'].map(depth)


# %% 4. Rules -> one sub-habitat per sample
def has(text, pattern):
    return re.search(pattern, text) is not None


def marine_layer(text, dep):
    """Surface / deep / coastal / unknown for a marine water sample."""
    if not np.isnan(dep):
        if dep > config.DEEP_M:
            return 'Marine: deep'
    elif has(text, r'mesopelagic|bathypelagic|abyss|hadal|(^|[^a-z])mes([^a-z]|$)'):
        return 'Marine: deep'
    if has(text, r'littoral|coastal|estuar|brackish|lagoon|\bbay\b|harbou?r|fjord'):
        return 'Marine: coastal'
    if not np.isnan(dep) or has(text, r'epipelagic|surface|euphotic|mixed layer|'
                                      r'chlorophyll maximum|(^|[^a-z])(srf|dcm)([^a-z]|$)'):
        return 'Marine: surface'
    return 'Marine: depth unknown'


def classify(text, dep):
    """Ordered keyword rules; work on SPIRE term names and on NCBI free text."""
    if not isinstance(text, str) or not text:
        return 'unlabelled'
    t = text.lower()
    if has(t, r'artificial sample|mock community|negative control|blank'):
        return 'unlabelled'
    # word boundaries matter: "industrialized" contains "dust"
    if has(t, r'built environment|\bindoor|hospital surface|\bair\b|\bdust\b'):
        return 'Built environment'
    if has(t, r'human host|homo sapiens|\bhuman\b'):
        if has(t, r'mouth|oral|saliva|plaque|tongue|gingiv|dental|buccal'): return 'Human: oral'
        if has(t, r'skin|sebaceous|forearm|retroauricular'): return 'Human: skin'
        if has(t, r'intestin|feces|faeces|fecal|faecal|stool|\bgut\b|digestive'): return 'Human: gut'
        return 'Human: other'
    # infant / maternal stool samples without an explicit "human" tag are human gut
    if has(t, r'infant|maternal|\bbaby|newborn|neonat') and has(t, r'faec|fec|stool|gut'):
        return 'Human: gut'
    if has(t, r'porcine|\bpig|swine|sus scrofa'): return 'Animal: pig gut'
    if has(t, r'rumen'): return 'Animal: rumen'
    if has(t, r'ruminant|bovine|cattle|\bcow|ovine|sheep|caprine|goat|cervid|deer|buffalo|yak'):
        return 'Animal: ruminant feces'
    if has(t, r'avian|chicken|gallus|poultry|broiler|duck|turkey'): return 'Animal: bird gut'
    if has(t, r'insect host|insect|termite|honeybee'): return 'Animal: insect'
    if has(t, r'fish host|\bfish\b'): return 'Animal: fish'
    if has(t, r'coral|sponge|mollusc'): return 'Marine: other'
    if has(t, r'mammalian host|animal host|mouse|murine|\brat\b|canine|\bdog\b|feline|\bcat\b|'
              r'primate host|monkey'):
        return 'Animal: other mammal'
    if has(t, r'plant host|rhizosphere|phyllosphere|root'): return 'Plant-associated'
    if has(t, r'wastewater|sewage|sludge|influent|wwtp|treatment plant'): return 'Wastewater/sewage'
    if has(t, r'hot spring|hydrothermal|vent|seep'):
        return 'Marine: other' if has(t, 'marine|sea|ocean') else 'Hot spring'
    if has(t, r'sediment|sea floor|lake bed|stream bed|benthic'):
        return 'Marine: sediment' if has(t, r'marine|\bsea\b|ocean') else 'Freshwater: sediment'
    if has(t, r'groundwater|aquifer|subsurface'): return 'Groundwater'
    if has(t, r'inter-?tidal|seawall'): return 'Marine: coastal'
    if has(t, r'aquatic:marine|marine|seawater|sea water|\bocean|\bsea\b|pelagic'):
        return marine_layer(t, dep)
    if has(t, r'brackish|estuar|inter-?tidal|seawall'): return 'Marine: coastal'
    if has(t, r'fresh water|freshwater|lake|lacustrine|lentic|reservoir|pond'): return 'Freshwater: lake'
    if has(t, r'river|stream|fluvial|lotic|creek'): return 'Freshwater: river'
    if has(t, r'soil|cropland|forest|grassland|permafrost|peatland|terrestrial'): return 'Soil'
    if has(t, r'food|compost|manure|cheese|ferment'): return 'Food / compost'
    return 'other'


# SPIRE first (curated); NCBI for samples without SPIRE tags
use_spire = s['spire_text'].notna()
s['label_source'] = np.where(use_spire, 'SPIRE', np.where(s['ncbi_text'].notna(), 'NCBI', 'none'))
text = s['spire_text'].where(use_spire, s['ncbi_text'])
s['sub_habitat'] = [classify(tx, dp) for tx, dp in zip(text.fillna(''), s['depth_m'])]

# Marine depth always also looks at the NCBI text (e.g. TARA layer codes SRF/DCM/MES live there)
full_text = (text.fillna('') + ' | ' + s['ncbi_text'].fillna('')).str.strip(' |')
is_marine = s['sub_habitat'].isin(['Marine: surface', 'Marine: deep', 'Marine: coastal',
                                   'Marine: depth unknown'])
s.loc[is_marine, 'sub_habitat'] = [marine_layer(tx.lower(), dp) for tx, dp in
                                   zip(full_text[is_marine], s.loc[is_marine, 'depth_m'])]

# broad environment = first part of the sub-habitat name
BROAD = {'Marine': 'Marine', 'Freshwater': 'Freshwater', 'Groundwater': 'Freshwater',
         'Soil': 'Terrestrial', 'Plant-associated': 'Terrestrial', 'Hot spring': 'Freshwater',
         'Wastewater/sewage': 'Anthropogenic', 'Built environment': 'Anthropogenic',
         'Food / compost': 'Anthropogenic', 'Animal': 'Animal', 'Human': 'Human'}
s['broad_env'] = s['sub_habitat'].map(
    lambda h: next((v for k, v in BROAD.items() if h.startswith(k)), 'unlabelled/other'))

# %% 5. Which sub-habitats are big enough?
tab = (s.groupby('sub_habitat')
       .agg(broad_env=('broad_env', 'first'), samples=('sample_id', 'size'),
            pass_richness=('pass_richness', 'sum'), studies=('study', 'nunique'))
       .sort_values('pass_richness', ascending=False))
big_study = (s[s['pass_richness']].groupby('sub_habitat')['study']
             .agg(lambda x: x.value_counts(normalize=True).iloc[0]))
tab['largest_study_share'] = big_study.round(2)
# vague or mixed labels are never analysed, however many samples they have
tab['kept'] = (tab['pass_richness'] >= config.MIN_SAMPLES_HABITAT) & ~tab.index.isin(
    ['unlabelled', 'other', 'Marine: depth unknown', 'Human: other', 'Food / compost'])
print(tab.to_string())
print('label source:', s['label_source'].value_counts().to_dict())

s.drop(columns=['spire_text', 'ncbi_text']).to_csv(config.TABLES / 'sample_habitats.tsv.gz',
                                                   sep='\t', index=False)
tab.to_csv(config.TABLES / 'subhabitats.tsv', sep='\t')
