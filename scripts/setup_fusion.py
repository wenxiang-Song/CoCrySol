"""Fetch only the pinned single-solvent Fusion Cycle files from its author repository."""
import argparse
import hashlib
import json
import shutil
import sys
import urllib.request
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]

def setup(destination, source=None):
    manifest = json.loads((ROOT/'configs/fusion_assets.json').read_text())
    destination.mkdir(parents=True, exist_ok=True)
    for i, entry in enumerate(manifest['files'], start=1):
        path = destination/entry['path']
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == entry['sha256']:
            print(f'[{i}/{len(manifest["files"])}] verified {entry["path"]}', flush=True)
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(path.suffix+'.part')
        if source:
            shutil.copyfile(source/entry['path'], temp)
        else:
            base = f'https://raw.githubusercontent.com/{manifest["repository"]}/{manifest["commit"]}/'
            print(f'[{i}/{len(manifest["files"])}] downloading {entry["path"]}', flush=True)
            request = urllib.request.Request(base+entry['path'], headers={'User-Agent':'CoCrySol/1.0'})
            with urllib.request.urlopen(request, timeout=180) as response, temp.open('wb') as handle:
                shutil.copyfileobj(response, handle)
            if temp.read_bytes()[:80].startswith(b'version https://git-lfs.github.com/'):
                media = f'https://media.githubusercontent.com/media/{manifest["repository"]}/{manifest["commit"]}/{entry["path"]}'
                with urllib.request.urlopen(media, timeout=180) as response, temp.open('wb') as handle:
                    shutil.copyfileobj(response, handle)
        if hashlib.sha256(temp.read_bytes()).hexdigest() != entry['sha256']:
            temp.unlink(missing_ok=True)
            raise RuntimeError('Downloaded asset checksum differs: '+entry['path'])
        temp.replace(path)
    (destination/'verified_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return destination

if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--destination',type=Path,default=ROOT/'.cache/fusioncycle')
    p.add_argument('--source-directory',type=Path,help='Optional existing author checkout; verify and copy the same assets')
    a=p.parse_args();setup(a.destination.resolve(),a.source_directory.resolve() if a.source_directory else None)
