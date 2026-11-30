"""Frozen graph/solvent/scalar material preparation; no learned features or labels in graphs."""
from collections import Counter
import hashlib
import importlib.metadata
import json
import logging
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np
import pandas as pd
from rdkit import Chem
import torch
from torch_geometric.data import Data, Batch
from torch_geometric.utils.smiles import from_rdmol, x_map, e_map
from torch.nn.functional import one_hot

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
INPUTS=ROOT/'.cache/baselines/gnn'
GRAPH_FOLDER=ROOT/'.cache/features/molecular_graphs_AB'
SCALARS=['A_B_Ratio','Temp_C']
COLUMNS=['split','A_SMILES','B_SMILES','Solvent_SMILES']+SCALARS+['logS_A']
LOG=logging.getLogger('gnn_data')


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def normalized(value):
    if isinstance(value,dict):return {str(k):normalized(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [normalized(v) for v in value]
    if isinstance(value,np.generic):return normalized(value.item())
    if isinstance(value,float) and not np.isfinite(value):return None
    return value
def dump(path,value):atomic_write(path,(json.dumps(normalized(value),ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode())
def atomic_write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        temp=Path(f.name);f.write(data)
    try:os.replace(temp,path)
    finally:temp.unlink(missing_ok=True)
def atomic_torch_save(path,value):
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:temp=Path(f.name)
    try:torch.save(value,temp);os.replace(temp,path)
    finally:temp.unlink(missing_ok=True)
def versions():
    return {name:importlib.metadata.version(name) for name in ('torch','torch-geometric','rdkit','numpy','pandas','scipy','scikit-learn')}
def canonical(smiles):
    mol=Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms()==0:raise ValueError('Invalid SMILES: '+repr(smiles))
    return Chem.MolToSmiles(mol,isomericSmiles=True)
def as_graph(entry):
    return Data(x=entry['x'],edge_index=entry['edge_index'],edge_attr=entry['edge_attr'],num_nodes=entry['num_nodes'])


def validate_cache(cache,reconstruct=False):
    assert cache['node_dim']==177 and cache['edge_dim']==30 and len(cache['graphs'])==342
    identities=set();ids=set()
    for g in cache['graphs']:
        assert g['SMILES']==canonical(g['SMILES'])
        assert g['SMILES'] not in identities and g['graph_id'] not in ids
        identities.add(g['SMILES']);ids.add(g['graph_id'])
        assert g['x'].dtype==g['edge_attr'].dtype==torch.float32
        assert g['edge_index'].dtype==torch.long and g['x'].shape==(g['num_nodes'],177)
        assert g['edge_attr'].shape==(g['edge_index'].shape[1],30)
        assert as_graph(g).validate(raise_on_error=True)
        assert torch.isfinite(g['x']).all() and torch.isfinite(g['edge_attr']).all()
        if reconstruct:
            raw=from_rdmol(Chem.MolFromSmiles(g['SMILES']))
            assert torch.equal(raw.x,g['atom_categories']) and torch.equal(raw.edge_attr,g['bond_categories'])
            assert torch.equal(raw.edge_index,g['edge_index'])
            for field,cat,mapping in [('x',raw.x,x_map),('edge_attr',raw.edge_attr,e_map)]:
                expected=torch.cat([one_hot(cat[:,i],len(values)).float() for i,values in enumerate(mapping.values())],dim=1)
                assert torch.equal(expected,g[field])
    return {g['SMILES']:i for i,g in enumerate(cache['graphs'])}


def prepare():
    torch.set_num_threads(2)
    if (INPUTS/'manifest.json').exists():
        verify_inputs();LOG.info('Existing prepared inputs verified; no cache overwritten');return
    if INPUTS.exists() and any(INPUTS.iterdir()):raise FileExistsError('Incomplete inputs directory; archive before preparing again')
    validation=json.loads((GRAPH_FOLDER/'graph_verification.json').read_text())
    graph_path=GRAPH_FOLDER/'molecular_graphs.pt'
    assert validation['all_checks_passed'] and sha(graph_path)==validation['graph_cache_sha256']
    cache=torch.load(graph_path,map_location='cpu',weights_only=True)
    assert cache['feature_schema_sha256']==sha(GRAPH_FOLDER/'feature_schema.json')
    graph_index=validate_cache(cache,reconstruct=True)
    fp_path=ROOT/'.cache/features/fingerprint.csv';fp=pd.read_csv(fp_path)
    assert fp.columns.tolist()==['SMILES']+['FP_'+str(i) for i in range(2048)]
    assert not fp.isna().any().any() and not fp.SMILES.duplicated().any()
    bits=fp.iloc[:,1:].to_numpy();assert np.isin(bits,[0,1]).all() and (bits.sum(axis=1)>0).all()
    lookup={canonical(smiles):bits[i].astype(np.float32) for i,smiles in enumerate(fp.SMILES)}
    assert len(lookup)==len(fp)
    source_paths=[graph_path,fp_path,GRAPH_FOLDER/'feature_schema.json',
                  GRAPH_FOLDER/'graph_verification.json']
    reference=None;membership=[];counts=[];canonical_cache={}
    def canon(s):
        if s not in canonical_cache:canonical_cache[s]=canonical(s)
        return canonical_cache[s]
    for method in ('random','API'):
        fixed_test=None;val_count=None
        for fold in range(1,6):
            path=ROOT/'data/splits'/method/f'fold_{fold}.csv';source_paths.append(path)
            frame=pd.read_csv(path,usecols=COLUMNS).loc[:,COLUMNS]
            assert frame.columns.tolist()==COLUMNS and len(frame)==1284 and not frame.isna().any().any()
            assert set(frame.split)=={'train','val','test'}
            assert np.isfinite(frame[SCALARS+['logS_A']].to_numpy(dtype=float)).all()
            if reference is None:reference=frame.drop(columns='split')
            else:pd.testing.assert_frame_equal(reference,frame.drop(columns='split'))
            for role in ('A','B'):assert all(canon(s) in graph_index for s in frame[role+'_SMILES'])
            assert all(canon(s) in lookup for s in frame.Solvent_SMILES)
            test=frame.split.eq('test').to_numpy()
            if fixed_test is None:fixed_test=test;val_count=np.zeros(len(frame),dtype=int)
            assert np.array_equal(fixed_test,test) and test.sum()==193
            val_count+=frame.split.eq('val').to_numpy()
            if method=='API':
                groups={part:{canon(s) for s in frame.loc[frame.split.eq(part),'A_SMILES']} for part in ('train','val','test')}
                assert not groups['train']&groups['val'] and not groups['train']&groups['test'] and not groups['val']&groups['test']
                top3={key for key,_ in Counter(canon(s) for s in frame.A_SMILES).most_common(3)}
                assert not top3&groups['test']
            membership.extend({'method':method,'fold':fold,'row_index':i,'split':part} for i,part in enumerate(frame.split))
            counts.append({'method':method,'fold':fold,**{part:int(frame.split.eq(part).sum()) for part in ('train','val','test')}})
        assert (val_count[~fixed_test]==1).all() and (val_count[fixed_test]==0).all()
    source_hashes={str(p.relative_to(ROOT)):sha(p) for p in source_paths}
    INPUTS.mkdir(parents=True, exist_ok=True)
    shutil.copy2(graph_path,INPUTS/'molecular_graphs.pt')
    shutil.copy2(GRAPH_FOLDER/'feature_schema.json',INPUTS/'feature_schema.json')
    np.savez_compressed(INPUTS/'sample_arrays.npz',
        A_graph_index=np.array([graph_index[canon(s)] for s in reference.A_SMILES],dtype=np.int64),
        B_graph_index=np.array([graph_index[canon(s)] for s in reference.B_SMILES],dtype=np.int64),
        solvent_fp=np.stack([lookup[canon(s)] for s in reference.Solvent_SMILES]),
        numeric=reference[SCALARS].to_numpy(dtype=np.float32),y=reference.logS_A.to_numpy(dtype=np.float64))
    reference.to_csv(INPUTS/'row_metadata.csv',index=False)
    pd.DataFrame(membership).to_csv(INPUTS/'split_membership.csv',index=False)
    pd.DataFrame(counts).to_csv(INPUTS/'split_counts.csv',index=False)
    pd.DataFrame({'graph_index':range(len(cache['graphs'])),'graph_id':[g['graph_id'] for g in cache['graphs']],
                  'SMILES':[g['SMILES'] for g in cache['graphs']]}).to_csv(INPUTS/'graph_index.csv',index=False)
    cache_hashes={p.name:sha(p) for p in INPUTS.iterdir() if p.is_file()}
    dump(INPUTS/'manifest.json',{'all_checks_passed':True,'source_rows':1284,'graphs':342,'node_dim':177,'edge_dim':30,
       'solvent_fp_dim':2048,'numeric_features':SCALARS,'custom_features_used':False,
       'source_sha256':source_hashes,'cache_sha256':cache_hashes,'versions':versions()})
    verify_inputs();LOG.info('INPUTS READY: 342 verified graphs, 1284 rows, ten fixed splits; no actual training performed')


def verify_inputs():
    manifest=json.loads((INPUTS/'manifest.json').read_text())
    assert manifest['all_checks_passed'] and not manifest['custom_features_used']
    for relative,digest in manifest['source_sha256'].items():
        if sha(ROOT/relative)!=digest:raise RuntimeError('Source changed: '+relative)
    for name,digest in manifest['cache_sha256'].items():
        if sha(INPUTS/name)!=digest:raise RuntimeError('Prepared input changed: '+name)
    if versions()!=manifest['versions']:raise RuntimeError('Use the prepared cocrystal_gnn environment')
    return manifest


def load_material():
    data=np.load(INPUTS/'sample_arrays.npz')
    cache=torch.load(INPUTS/'molecular_graphs.pt',map_location='cpu',weights_only=True)
    return {'graphs':[as_graph(g) for g in cache['graphs']],**{key:data[key] for key in data.files},
            'membership':pd.read_csv(INPUTS/'split_membership.csv'),'rows':pd.read_csv(INPUTS/'row_metadata.csv')}


def make_batch(material,numeric,indices,device):
    indices=np.asarray(indices,dtype=np.int64)
    a=Batch.from_data_list([material['graphs'][int(material['A_graph_index'][i])] for i in indices]).to(device)
    b=Batch.from_data_list([material['graphs'][int(material['B_graph_index'][i])] for i in indices]).to(device)
    fp=torch.as_tensor(material['solvent_fp'][indices],dtype=torch.float32,device=device)
    values=torch.as_tensor(numeric[indices],dtype=torch.float32,device=device)
    return a,b,fp,values
