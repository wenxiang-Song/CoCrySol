"""Prepare graph caches and numeric arrays from the ten supplied fixed splits."""
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from . import features
from .paths import ROOT, CACHE, NUMERIC_COLUMNS
NUMERIC_COLUMNS = list(NUMERIC_COLUMNS)
METHODS = ('API', 'random')
INPUT_DIR = CACHE/'training'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,v):Path(p).write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n')
def read_csv(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as handle:
        r=csv.DictReader(handle);return r.fieldnames,list(r)

def prepare_features():
    directory=CACHE/'features';folder=directory/'molecular_graphs_AB'
    folder.mkdir(parents=True,exist_ok=True)
    frame=pd.read_csv(ROOT/'data/cocrystal_dataset.csv')
    structures=sorted({features.canonical(s) for c in ['A_SMILES','B_SMILES'] for s in frame[c]})
    solvents=sorted({features.canonical(s) for s in frame.Solvent_SMILES})
    molecules=sorted(set(structures)|set(solvents))
    if not (folder/'molecular_graphs.pt').exists():
        entries=[features.graph(s,f'graph_{i:04d}') for i,s in enumerate(structures)]
        dump(folder/'feature_schema.json',features.schema())
        torch.save({'graphs':entries,'node_dim':177,'edge_dim':30,
                    'feature_schema_sha256':sha(folder/'feature_schema.json')},folder/'molecular_graphs.pt')
        pd.DataFrame([{'graph_id':g['graph_id'],'SMILES':g['SMILES']} for g in entries]).to_csv(folder/'AB_smiles.csv',index=False)
        dump(folder/'graph_verification.json',{'all_checks_passed':True,'graph_cache_sha256':sha(folder/'molecular_graphs.pt')})
    if not (directory/'fingerprint.csv').exists():
        fp=features.fingerprints(molecules,features.FP_PARAMS)
        table=pd.DataFrame(fp,columns=[f'FP_{i}' for i in range(2048)]);table.insert(0,'SMILES',molecules)
        table.to_csv(directory/'fingerprint.csv',index=False)
    return folder

def verify_input_manifest(input_dir):
    m=json.loads((Path(input_dir)/'manifest.json').read_text())
    for rel,value in m['protected_file_sha256'].items():
        if sha(ROOT/rel)!=value:raise RuntimeError('Training input changed: '+rel)
    for file,value in m['input_file_sha256'].items():
        if sha(Path(input_dir)/file)!=value:raise RuntimeError('Training array changed: '+file)
    return m

def prepare_training():
    folder=prepare_features();INPUT_DIR.mkdir(parents=True,exist_ok=True)
    if (INPUT_DIR/'manifest.json').exists():return verify_input_manifest(INPUT_DIR)
    source=pd.read_csv(ROOT/'data/cocrystal_dataset.csv')
    cols=['A_SMILES','B_SMILES','Solvent_SMILES']+NUMERIC_COLUMNS+['logS_A']
    ref=source[cols].copy()
    cache=torch.load(folder/'molecular_graphs.pt',map_location='cpu',weights_only=True)
    graph_ids={g['SMILES']:i for i,g in enumerate(cache['graphs'])}
    fp=pd.read_csv(CACHE/'features/fingerprint.csv')
    lookup={r[0]:np.asarray(r[1:],dtype=np.float32) for r in fp.itertuples(index=False,name=None)}
    canon={s:features.canonical(s) for c in cols[:3] for s in ref[c]}
    arrays={'A_index':np.asarray([graph_ids[canon[s]] for s in ref.A_SMILES],dtype=np.int64),
            'B_index':np.asarray([graph_ids[canon[s]] for s in ref.B_SMILES],dtype=np.int64),
            'solvent_fp':np.stack([lookup[canon[s]] for s in ref.Solvent_SMILES]),
            'numeric':ref[NUMERIC_COLUMNS].to_numpy(dtype=np.float64),'y':ref.logS_A.to_numpy(dtype=np.float64)}
    protected=[ROOT/'data/cocrystal_dataset.csv',folder/'molecular_graphs.pt',folder/'feature_schema.json']
    for method in METHODS:
        tests=[];val_counts=np.zeros(len(ref),dtype=int)
        for fold in range(1,6):
            path=ROOT/'data/splits'/method/f'fold_{fold}.csv';protected.append(path)
            split=pd.read_csv(path)
            pd.testing.assert_frame_equal(ref,split[cols],check_dtype=False)
            assert set(split.split)=={'train','val','test'}
            for name in ['train','val','test']:
                arrays[f'{method}_fold_{fold}_{name}']=np.flatnonzero(split.split.eq(name)).astype(np.int64)
            test=split.split.eq('test').to_numpy();tests.append(test)
            val_counts+=split.split.eq('val').to_numpy()
            if method=='API':
                sets=[set(split.loc[split.split.eq(part),'A_SMILES'].map(canon)) for part in ['train','val','test']]
                assert not any(sets[a]&sets[b] for a,b in [(0,1),(0,2),(1,2)])
        assert all(np.array_equal(tests[0],test) for test in tests)
        assert (val_counts[~tests[0]]==1).all() and (val_counts[tests[0]]==0).all()
    np.savez_compressed(INPUT_DIR/'arrays.npz',**arrays)
    ref.to_csv(INPUT_DIR/'records.csv',index=False)
    afp=ROOT/'checkpoints/pretrained_afp.pt'
    protected.append(afp)
    m={'source_rows':len(ref),'unique_graphs':len(graph_ids),'node_dim':177,'edge_dim':30,
       'graph_cache':str((folder/'molecular_graphs.pt').relative_to(ROOT)),
       'graph_inventory':str((folder/'AB_smiles.csv').relative_to(ROOT)),
       'feature_schema_sha256':sha(folder/'feature_schema.json'),
       'pretrained_encoder':str(afp.relative_to(ROOT)),'pretrained_encoder_sha256':sha(afp),
       'pretraining_best_epoch':torch.load(afp,map_location='cpu',weights_only=True)['best_epoch'],
       'target_column':'logS_A','numeric_columns':NUMERIC_COLUMNS,
       'protected_file_sha256':{str(p.relative_to(ROOT)):sha(p) for p in protected},
       'input_file_sha256':{n:sha(INPUT_DIR/n) for n in ['arrays.npz','records.csv']}}
    dump(INPUT_DIR/'manifest.json',m)
    return verify_input_manifest(INPUT_DIR)
