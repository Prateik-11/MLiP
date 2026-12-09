"""Verify bundled file hashes and reject repository symlinks and oversized Git files."""
import hashlib,json,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
manifest=json.loads((root/'docs/package_manifest.json').read_text())
for row in manifest:
 p=root/row['path']
 assert p.is_file() and not p.is_symlink(),row['path']
 assert p.stat().st_size==row['bytes'],row['path']
 assert hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256'],row['path']
 assert p.stat().st_size<100*1024*1024,row['path']
print('Verified',len(manifest),'bundled files')
