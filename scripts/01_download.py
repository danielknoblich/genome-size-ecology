# =============================================================================
# Step 1 — download the public input data (~320 MB)
#
# Every file, its source and its expected MD5 checksum are listed in
# resources/downloads.tsv. A file is downloaded only if it is missing, and it is
# accepted only if its checksum matches, so you get exactly the published version.
#
# Output: data/raw/  (7 files)
# Runtime: a few minutes, depending on your connection.
# =============================================================================

# %% Setup
import hashlib
import time
import urllib.request

import pandas as pd

from gsize import config

config.RAW.mkdir(parents=True, exist_ok=True)
files = pd.read_csv(config.RESOURCES / 'downloads.tsv', sep='\t')


def md5_of(path):
    """MD5 checksum of a file, read in 1 MB pieces so big files need little memory."""
    h = hashlib.md5()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def download(url, path, tries=5):
    """Download url to path; servers sometimes time out, so try a few times."""
    for attempt in range(1, tries + 1):
        try:
            tmp = path.with_suffix(path.suffix + '.part')    # only rename when complete
            urllib.request.urlretrieve(url, tmp)
            tmp.rename(path)
            return
        except OSError as err:
            print(f'    attempt {attempt} failed ({err}); retrying in {10 * attempt} s')
            time.sleep(10 * attempt)
    raise RuntimeError(f'could not download {url}')


# %% Download and check every file
for row in files.itertuples():
    path = config.RAW / row.file
    if path.exists() and md5_of(path) == row.md5:
        print(f'ok (already here)  {row.file}')
        continue
    print(f'downloading        {row.file}')
    download(row.url, path)
    if md5_of(path) != row.md5:
        # the file at the source has changed or the download is broken
        path.unlink()
        raise RuntimeError(f'{row.file}: checksum does not match the expected version. '
                           'The source may have been updated; see resources/downloads.tsv.')
    print(f'ok                 {row.file}')

print(f'\nAll {len(files)} files are in {config.RAW}')
