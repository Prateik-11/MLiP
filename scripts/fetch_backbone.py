"""Fetch the pinned DINOv3 backbone after accepting its Hugging Face terms."""
import argparse,json,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--destination',type=Path,default=ROOT/'models/dino/backbone')
    a=p.parse_args();spec=json.loads((ROOT/'docs/public_assets.json').read_text())['dino']
    from huggingface_hub import snapshot_download
    snapshot_download(spec['repo_id'],revision=spec['revision'],token=os.environ.get('HF_TOKEN') or None,local_dir=a.destination)
    print('Backbone ready:',a.destination)
if __name__=='__main__':main()
