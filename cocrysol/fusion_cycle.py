"""Automatically calculate and cache the two monomer logS inputs."""
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from .paths import ROOT, CACHE

def python_command(explicit=None):
    path=explicit or os.environ.get('COCRYSOL_FUSION_PYTHON')
    if path:return [str(Path(path).expanduser().resolve())]
    local=ROOT/'.envs/fusioncycle/bin/python'
    if local.exists():return [str(local)]
    conda=shutil.which('conda')
    if conda:return [conda,'run','--no-capture-output','-n','cocrysol-fusion','python']
    raise RuntimeError('Set --fusion-python or COCRYSOL_FUSION_PYTHON to the Fusion environment Python. See README installation.')

def monomer_predictions(data, python=None, source=None, cache_dir=None, device='cpu'):
    cache_dir=Path(cache_dir or CACHE/'monomers').resolve();cache_dir.mkdir(parents=True,exist_ok=True)
    source=Path(source or CACHE/'fusioncycle').resolve()
    manifest_path=ROOT/'configs/fusion_assets.json'
    manifest=json.loads(manifest_path.read_text())
    signature=hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    if not (source/'verified_manifest.json').exists():
        raise RuntimeError('Fusion Cycle assets are not prepared. Run: python scripts/setup_fusion.py')
    if json.loads((source/'verified_manifest.json').read_text()) != manifest:
        raise RuntimeError('Fusion asset manifest differs from the pinned release')
    cache=cache_dir/(signature[:16]+'.csv')
    existing=pd.read_csv(cache) if cache.exists() else pd.DataFrame(columns=['solute_smiles','solvent_smiles','temperature','predicted_logS'])
    lookup={(str(r.solute_smiles),str(r.solvent_smiles),round(float(r.temperature),8)):float(r.predicted_logS) for r in existing.itertuples()}
    keys=[]
    for r in data.itertuples():
        keys.append([(r.A_SMILES,r.Solvent_SMILES,round(float(r.Temp_C)+273.15,8)),
                     (r.B_SMILES,r.Solvent_SMILES,round(float(r.Temp_C)+273.15,8))])
    missing=sorted({k for pair in keys for k in pair if k not in lookup})
    if missing:
        print(f'Fusion Cycle: {len(missing)} new queries; cached queries={len(lookup)}',flush=True)
        with tempfile.TemporaryDirectory(prefix='cocrysol-fusion-') as tmp:
            tmp=Path(tmp);inp,out=tmp/'queries.csv',tmp/'predictions.csv'
            pd.DataFrame(missing,columns=['solute_smiles','solvent_smiles','temperature']).to_csv(inp,index=False)
            command=python_command(python)+[str(ROOT/'cocrysol/fusion_worker.py'),'--input',str(inp),'--output',str(out),'--source',str(source),'--device',device]
            subprocess.run(command,check=True)
            result=pd.read_csv(out)
            if len(result)!=len(missing) or not np.isfinite(result.predicted_logS).all():raise RuntimeError('Incomplete Fusion prediction output')
            for r in result.itertuples():lookup[(str(r.solute_smiles),str(r.solvent_smiles),round(float(r.temperature),8))]=float(r.predicted_logS)
        table=pd.DataFrame([(*k,v) for k,v in sorted(lookup.items())],columns=['solute_smiles','solvent_smiles','temperature','predicted_logS'])
        temp=cache.with_suffix('.tmp.csv');table.to_csv(temp,index=False);os.replace(temp,cache)
    values=np.asarray([[lookup[k] for k in pair] for pair in keys],dtype=float)
    if values.shape!=(len(data),2) or not np.isfinite(values).all():raise RuntimeError('Missing monomer inputs')
    return values
