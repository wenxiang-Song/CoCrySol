"""Solute-group 80/10/10 split and fixed-schema feature preparation for BigSolDB."""
import csv
import hashlib
import importlib.metadata
import json
import random
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from . import features
from .paths import ROOT,CACHE
PRETRAIN_INPUTS=CACHE/'pretraining/inputs'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,v):Path(p).write_text(json.dumps(v,indent=2)+'\n')
def read_csv(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:r=csv.DictReader(f);return r.fieldnames,list(r)
def verify_input_manifest(path):
    m=json.loads((Path(path)/'manifest.json').read_text())
    for relative,value in m['protected_file_sha256'].items():
        if sha(ROOT/relative)!=value:raise RuntimeError('Pretraining input changed: '+relative)
    for name,value in m['input_file_sha256'].items():
        if sha(Path(path)/name)!=value:raise RuntimeError('Prepared pretraining array changed: '+name)
    return m
def prepare(source):
    source=Path(source).resolve();source_hash=sha(source)
    base=PRETRAIN_INPUTS.parent;folder=base/'features';folder.mkdir(parents=True,exist_ok=True)
    if (PRETRAIN_INPUTS/'manifest.json').exists():
        m=verify_input_manifest(PRETRAIN_INPUTS)
        if m['source_sha256']!=source_hash:raise RuntimeError('Clear .cache/pretraining before changing source data')
        return m
    stored=base/'source.csv';shutil.copyfile(source,stored)
    d=pd.read_csv(stored)
    if not {'Temperature_K','LogS(mol/L)'}<=set(d):raise ValueError('Expected cleaned BigSolDB columns Temperature_K and LogS(mol/L)')
    a='SMILES_Solute_canonical' if 'SMILES_Solute_canonical' in d else 'SMILES_Solute'
    b='SMILES_Solvent_canonical' if 'SMILES_Solvent_canonical' in d else 'SMILES_Solvent'
    unique=set(d[a])|set(d[b]);canonical_map={s:features.canonical(s) for s in unique}
    solutes=d[a].map(canonical_map);solvents=d[b].map(canonical_map)
    us,uv=sorted(set(solutes)),sorted(set(solvents))
    entries=[features.graph(s,f'graph_{i:04d}') for i,s in enumerate(us)]
    dump(folder/'feature_schema.json',features.schema())
    torch.save({'graphs':entries,'node_dim':177,'edge_dim':30,'feature_schema_sha256':sha(folder/'feature_schema.json')},folder/'solute_graphs.pt')
    pd.DataFrame([{'graph_id':g['graph_id'],'SMILES':g['SMILES']} for g in entries]).to_csv(folder/'solute_smiles.csv',index=False)
    pd.DataFrame({'SMILES':uv}).to_csv(folder/'solvent_smiles.csv',index=False)
    si={s:i for i,s in enumerate(us)};vi={s:i for i,s in enumerate(uv)}
    shuffled=list(us);random.Random(42).shuffle(shuffled)
    lo,hi=round(.8*len(us)),round(.9*len(us))
    splits={s:name for name,values in [('train',shuffled[:lo]),('val',shuffled[lo:hi]),('test',shuffled[hi:])] for s in values}
    labels=solutes.map(splits).to_numpy();indices={name:np.flatnonzero(labels==name).astype(np.int64) for name in ['train','val','test']}
    if any(not len(v) for v in indices.values()):raise ValueError('Need enough distinct solutes for three nonempty subsets')
    temperature=d.Temperature_K.to_numpy(dtype=float);y=d['LogS(mol/L)'].to_numpy(dtype=float)
    assert np.isfinite(temperature).all() and (temperature>0).all() and np.isfinite(y).all()
    mean,scale=float(temperature[indices['train']].mean()),float(temperature[indices['train']].std(ddof=0))
    if scale<=0:raise ValueError('Training temperatures have zero variance')
    PRETRAIN_INPUTS.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(PRETRAIN_INPUTS/'arrays.npz',solute_index=np.array([si[s] for s in solutes],dtype=np.int64),
        solvent_index=np.array([vi[s] for s in solvents],dtype=np.int64),temperature_K=temperature,y=y,
        solvent_fp=features.fingerprints(uv,features.FP_PARAMS),**{name+'_idx':idx for name,idx in indices.items()})
    dump(PRETRAIN_INPUTS/'scalers.json',{'Temperature_K':{'mean':mean,'scale':scale}})
    paths=[stored,folder/'solute_graphs.pt',folder/'feature_schema.json']
    m={'source_rows':len(d),'unique_solutes':len(us),'unique_solvents':len(uv),'source_sha256':source_hash,
       'solute_inventory':str((folder/'solute_smiles.csv').relative_to(ROOT)),
       'solvent_inventory':str((folder/'solvent_smiles.csv').relative_to(ROOT)),
       'graph_cache':str((folder/'solute_graphs.pt').relative_to(ROOT)),
       'feature_schema_sha256':sha(folder/'feature_schema.json'),
       'protected_file_sha256':{str(p.relative_to(ROOT)):sha(p) for p in paths},
       'input_file_sha256':{n:sha(PRETRAIN_INPUTS/n) for n in ['arrays.npz','scalers.json']},
       'versions':{k:importlib.metadata.version(k) for k in ['torch','torch-geometric','rdkit','numpy','pandas']}}
    dump(PRETRAIN_INPUTS/'manifest.json',m)
    return m
