"""Fetch the pinned public CLIP weights without authentication."""
import argparse,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--destination',type=Path,default=ROOT/'models/clip');a=p.parse_args()
    spec=json.loads((ROOT/'docs/public_assets.json').read_text())['clip']
    from huggingface_hub import snapshot_download
    snapshot_download(spec['repo_id'],revision=spec['revision'],local_dir=a.destination,token=False)
    print('CLIP ready:',a.destination)
if __name__=='__main__':main()
