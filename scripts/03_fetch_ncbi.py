# =============================================================================
# Step 3 (OPTIONAL) — download NCBI BioSample descriptions
#
# You do NOT need to run this: the descriptions used in the analysis ship with the
# repository (resources/ncbi_biosample_attributes.tsv.gz, downloaded in November 2026).
# Run it only to rebuild that table from NCBI yourself. NCBI records can change over
# time, so a fresh download may give slightly different habitat labels.
#
# Which samples? Only usable ones (>= 50 detected mOTUs) that
#   - have NO SPIRE habitat tag  -> need any habitat information, or
#   - are marine (SPIRE "aquatic:marine") -> need the sampling depth (surface vs deep).
#
# Safe lookup: esearch "<accession>[accn]" -> NCBI's internal ID -> efetch by that ID.
# (efetch with id=SAMEA... directly can silently return the WRONG record.)
# Progress is saved after every batch, so the script can be stopped and restarted.
#
# Output: data/raw/ncbi_biosample_attributes.tsv  (used by step 4 instead of the shipped copy)
# Runtime: ~1-2 hours (NCBI allows ~3 requests per second without an API key).
# =============================================================================

# %% Setup
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

import pandas as pd

from gsize import config, load, samples

OUT_FILE = config.RAW / 'ncbi_biosample_attributes.tsv'
ESEARCH = 'https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi'
EFETCH = 'https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi'

# %% Which accessions do we need?
pa, motu_ids, sample_ids = load.presence_absence()
acc = samples.accessions(sample_ids)
tags = acc.map(samples.spire_tags())                     # NaN = no SPIRE tag
terms = samples.microntology_terms()
marine_ids = set(terms.loc[terms['term'].str.startswith('aquatic:marine'), 'id'])
is_marine = tags.fillna('').map(lambda t: any(i in marine_ids for i in t.split(';')))

need = (samples.richness(pa, motu_ids) >= config.MIN_RICHNESS) & (tags.isna() | is_marine).to_numpy()
todo = set(acc[need][acc[need].str.startswith('SAM')])   # only BioSample accessions
if OUT_FILE.exists():                                     # continue an interrupted run
    todo -= set(pd.read_csv(OUT_FILE, sep='\t', usecols=['accession'])['accession'])
todo = sorted(todo)
print(f'{need.sum():,} samples need NCBI information; {len(todo):,} accessions still to fetch')


# %% NCBI helpers
def post(url, params):
    """Send a request to NCBI; retry on errors; pause a little to stay below the rate limit."""
    data = urllib.parse.urlencode(params).encode()
    for attempt in range(6):
        try:
            xml_text = urllib.request.urlopen(url, data=data, timeout=120).read()
            break
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as err:
            print(f'    NCBI error {err}, retrying in {5 * (attempt + 1)} s', flush=True)
            time.sleep(5 * (attempt + 1))
    else:
        raise RuntimeError('NCBI failed 6 times in a row')
    time.sleep(0.4)
    return ET.fromstring(xml_text)


def parse(root, wanted):
    """Turn the BioSample XML into rows (accession, attribute, value)."""
    rows = []
    for bs in root.findall('BioSample'):
        a = bs.get('accession')
        if a not in wanted:            # safety: keep only the samples we asked for
            continue
        rows.append((a, 'title', bs.findtext('Description/Title', default='')))
        org = bs.find('Description/Organism')
        if org is not None:
            rows.append((a, 'organism', org.get('taxonomy_name', '')))
        for at in bs.findall('Attributes/Attribute'):
            rows.append((a, at.get('harmonized_name') or at.get('attribute_name'),
                         (at.text or '').strip()))
    return rows


# %% Fetch in batches of 100 accessions; append to the file after each batch
for start in range(0, len(todo), 100):
    batch = todo[start:start + 100]
    uids = []
    for s2 in range(0, len(batch), 50):
        res = post(ESEARCH, {'db': 'biosample', 'retmax': 1000,
                             'term': ' OR '.join(f'{a}[accn]' for a in batch[s2:s2 + 50])})
        uids += [x.text for x in res.findall('IdList/Id')]
    rows = parse(post(EFETCH, {'db': 'biosample', 'id': ','.join(uids), 'retmode': 'xml'}),
                 set(batch)) if uids else []
    # accessions NCBI does not know get a placeholder row, so they are not fetched again
    found = {r[0] for r in rows}
    rows += [(a, 'not_found', '') for a in batch if a not in found]
    pd.DataFrame(rows, columns=['accession', 'attribute', 'value']).to_csv(
        OUT_FILE, sep='\t', index=False, mode='a', header=not OUT_FILE.exists())
    print(f'  {min(start + 100, len(todo)):,} / {len(todo):,}', flush=True)
print(f'done -> {OUT_FILE}')
