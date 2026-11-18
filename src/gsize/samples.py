"""Sample information: accessions, richness, SPIRE habitat tags and NCBI BioSample text."""

import numpy as np
import pandas as pd

from gsize import config

# NCBI BioSample attributes that describe where a sample comes from ...
TEXT_FIELDS = ['title', 'organism', 'env_broad_scale', 'env_local_scale', 'env_medium',
               'isolation_source', 'host', 'host_body_site', 'body_site', 'sample_type',
               'metagenome_source', 'biome', 'feature', 'material', 'environment']
# ... and the ones that can hold the sampling depth (surface vs deep ocean)
DEPTH_FIELDS = ['depth', 'geographic location (depth)', 'depth_m', 'Depth_m', 'depth_sample',
                'depth (m)', 'Depth (m)']


def accessions(sample_ids):
    """BioSample accession of each sample: the part after the study name,
    without suffixes like '-S001'  (e.g. 'TARA-1_SAMEA2591084-S001_METAG' -> 'SAMEA2591084')."""
    s = pd.Series(sample_ids)
    return s.str.split('_').str[1].fillna(s).str.replace(r'-S\d+$', '', regex=True)


def richness(pa, motu_ids):
    """Number of detected mOTUs per sample (the 'unassigned' pseudo-row is not counted)."""
    return np.asarray(pa[motu_ids != config.UNASSIGNED].sum(axis=0)).ravel()


def spire_tags():
    """SPIRE microntology tags per accession, as a Series of 'MICRONT:...;MICRONT:...' strings.
    Samples are listed by ENA sample ID or by sample name; both are used to look them up."""
    spire = pd.read_csv(config.RAW / 'spire_microntology_annotations.tsv.gz', sep='\t')
    tags = pd.concat([spire.set_index('ena_ers_sample_id')['microntology'],
                      spire.set_index('sample_name')['microntology']])
    return tags[~tags.index.duplicated()]


def microntology_terms():
    """Table of microntology terms: id (e.g. MICRONT:02020000) -> term (e.g. aquatic:marine)."""
    return pd.read_csv(config.RAW / 'microntology_terms.tsv', sep='\t')


def ncbi_attributes():
    """NCBI BioSample attributes (accession, attribute, value) for the samples that need them.

    Uses a fresh download from scripts/03a_fetch_ncbi.py if it exists, otherwise the copy
    shipped in resources/ (downloaded in November 2026 for this analysis).
    """
    fresh = config.RAW / 'ncbi_biosample_attributes.tsv'
    path = fresh if fresh.exists() else config.RESOURCES / 'ncbi_biosample_attributes.tsv.gz'
    ncbi = pd.read_csv(path, sep='\t')
    return ncbi[ncbi['attribute'].isin(TEXT_FIELDS + DEPTH_FIELDS)]
