"""Download the public, checksum-pinned dataset-3 snapshot without Google login."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]
def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path,default=ROOT/'data/downloads/sidewalk-data-3.tar')
    p.add_argument('--destination',type=Path,default=ROOT/'data')
    p.add_argument('--archive-only',action='store_true',help='Download and check the tar, without extracting it.')
    a=p.parse_args();spec=json.loads((ROOT/'docs/public_assets.json').read_text())['dataset3']
    a.archive.parent.mkdir(parents=True,exist_ok=True)
    if not a.archive.exists():
        import gdown
        result=gdown.download(id=spec['google_drive_id'],output=str(a.archive),use_cookies=False,resume=True)
        if result is None:raise RuntimeError('Download failed; retry or open the public link in docs/DATA_AND_MODELS.md.')
    if digest(a.archive)!=spec['sha256']:
        raise ValueError('Archive checksum mismatch. Preserve/remove the incorrect file and retry; do not extract it.')
    print('Verified SHA-256:',spec['sha256'])
    if not a.archive_only:
        target=a.destination/'sidewalk-data-3'
        if target.exists():raise FileExistsError(f'{target} already exists; verify it with scripts/sidewalk_data_3/verify_dataset.py or choose another destination.')
        subprocess.run([sys.executable,str(ROOT/'scripts/install_data.py'),str(a.archive),'--destination',str(a.destination)],check=True)
if __name__=='__main__':main()
