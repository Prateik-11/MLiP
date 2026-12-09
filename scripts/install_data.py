"""Safely unpack a trusted, hash-checked project image release into data/."""
import argparse, tarfile
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__);p.add_argument('archive',type=Path);p.add_argument('--destination',type=Path,default=Path('data'));a=p.parse_args()
a.destination.mkdir(parents=True,exist_ok=True);root=a.destination.resolve()
with tarfile.open(a.archive) as t:
 for m in t.getmembers():
  if m.issym() or m.islnk() or not (m.isfile() or m.isdir()) or not (root/m.name).resolve().is_relative_to(root):raise ValueError('Unsafe archive entry: '+m.name)
 t.extractall(root,filter='data')
print('Extracted',a.archive,'into',root)
