"""Optional download of the exact BigSolDB v2.2 source used for pretraining."""
import argparse
import hashlib
import json
import shutil
import urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT/'data/pretraining/BigSolDBv2.2.csv')
    a=p.parse_args();meta=json.loads((ROOT/'configs/pretraining_data.json').read_text())
    if a.output.exists():
        if hashlib.sha256(a.output.read_bytes()).hexdigest()!=meta['raw_sha256']:raise RuntimeError('Existing source checksum differs')
    else:
        a.output.parent.mkdir(parents=True,exist_ok=True);temp=a.output.with_suffix('.part')
        with urllib.request.urlopen(meta['source_url'],timeout=180) as src,temp.open('wb') as dst:shutil.copyfileobj(src,dst)
        if hashlib.sha256(temp.read_bytes()).hexdigest()!=meta['raw_sha256']:
            temp.unlink();raise RuntimeError('Downloaded BigSolDB file differs from the source snapshot')
        temp.replace(a.output)
    print('Verified:',a.output)
