"""Five independent fixed-configuration graph baselines; ten sequential folds per worker."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse
import fcntl
import hashlib
import json
import logging
from pathlib import Path
import random
import tempfile
import time
import warnings

import numpy as np
import pandas as pd
from scipy.stats import pearsonr,spearmanr
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch_geometric.data import Batch

import data_utils as data
from models import KINDS,CONFIG,SolubilityRegressor

HERE=Path(__file__).resolve().parent
LOG=logging.getLogger('gnn')
TRAINING={'loss':'MSE','optimizer':'AdamW','learning_rate':.001,'weight_decay':.0001,
          'batch_size':128,'max_epochs':500,'patience':50,'min_delta':0.,'target_standardized':False,
          'selection':'lowest validation RMSE','deterministic_algorithms':'enabled, warn_only=True',
          'seeds':{str(fold):42+fold for fold in range(1,6)}}


def seed_everything(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.use_deterministic_algorithms(True,warn_only=True)
    warnings.filterwarnings('once',message='.*does not have a deterministic implementation.*')


def metrics(y,pred):
    diff=pred-y;variable=np.ptp(y)>0 and np.ptp(pred)>0
    denominator=np.sum((y-y.mean())**2)
    return {'RMSE':float(np.sqrt(np.mean(diff**2))),'MAE':float(np.mean(abs(diff))),
            'R2':float(1-np.sum(diff**2)/denominator) if denominator>0 else np.nan,
            'Pearson':float(pearsonr(y,pred).statistic) if variable else np.nan,
            'Spearman':float(spearmanr(y,pred).statistic) if variable else np.nan}


def signature(kind,device,threads,manifest):
    config={'model':kind,'architecture':CONFIG,'training':TRAINING,'device_type':device,'CPU_threads':threads,
            'bond_features_used':kind in ('GT','GAT','AFP'),'versions':data.versions(),
            'source_sha256':manifest['source_sha256'],'cache_sha256':manifest['cache_sha256'],
            'code_sha256':{name:data.sha(HERE/name) for name in ('run_gnn.py','models.py','data_utils.py')},
            'test_used_for_early_stopping':False}
    digest=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    return config,digest


@torch.no_grad()
def predict(model,material,numeric,indices,device):
    model.eval();output=[]
    for start in range(0,len(indices),TRAINING['batch_size']):
        selected=indices[start:start+TRAINING['batch_size']]
        output.append(model(*data.make_batch(material,numeric,selected,device)).cpu().numpy().astype(np.float64))
    prediction=np.concatenate(output)
    if not np.isfinite(prediction).all():raise RuntimeError('Nonfinite prediction')
    return prediction


def load_done(folder,tag,run_signature):
    path=folder/'tasks'/f'{tag}.json'
    if not path.exists():return None
    task=json.loads(path.read_text())
    if task['run_signature']!=run_signature:raise RuntimeError('Task signature differs: '+tag)
    for name,digest in task['file_sha256'].items():
        if not (folder/name).exists() or data.sha(folder/name)!=digest:
            raise RuntimeError('Completed task artifact changed/missing: '+name)
    return task


def train_fold(kind,method,fold,material,device,folder,run_signature,number):
    tag=f'{method}_fold_{fold}';seed=42+fold;seed_everything(seed)
    membership=material['membership']
    selected=membership[(membership.method==method)&(membership.fold==fold)].sort_values('row_index')
    assert np.array_equal(selected.row_index,np.arange(len(material['y'])))
    labels=selected.split.to_numpy()
    train_idx=np.flatnonzero(labels=='train');val_idx=np.flatnonzero(labels=='val')
    scaler=StandardScaler().fit(material['numeric'][train_idx])
    numeric=scaler.transform(material['numeric']).astype(np.float32)
    assert np.isfinite(numeric).all()
    model=SolubilityRegressor(kind).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=TRAINING['learning_rate'],weight_decay=TRAINING['weight_decay'])
    generator=torch.Generator(device='cpu').manual_seed(seed)
    best=float('inf');best_epoch=0;stale=0;best_state=None;history=[];began=time.monotonic()
    if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
    history_path=folder/'history'/f'{tag}.csv'
    for epoch in range(1,TRAINING['max_epochs']+1):
        model.train();order=train_idx[torch.randperm(len(train_idx),generator=generator).numpy()]
        total=0.
        for start in range(0,len(order),TRAINING['batch_size']):
            indices=order[start:start+TRAINING['batch_size']]
            batch=data.make_batch(material,numeric,indices,device)
            target=torch.as_tensor(material['y'][indices],dtype=torch.float32,device=device)
            optimizer.zero_grad(set_to_none=True)
            loss=nn.functional.mse_loss(model(*batch),target)
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss: '+tag)
            loss.backward();optimizer.step();total+=float(loss.item())*len(indices)
        # Only validation samples are evaluated while choosing the checkpoint.
        val_pred=predict(model,material,numeric,val_idx,device)
        val_rmse=metrics(material['y'][val_idx],val_pred)['RMSE']
        if not np.isfinite(val_rmse):raise RuntimeError('Nonfinite validation RMSE: '+tag)
        improved=val_rmse<best
        if improved:
            best=val_rmse;best_epoch=epoch;stale=0
            best_state={key:value.detach().cpu().clone() for key,value in model.state_dict().items()}
        else:stale+=1
        history.append({'epoch':epoch,'train_MSE_with_dropout':total/len(train_idx),
                        'val_RMSE':val_rmse,'best_val_RMSE':best,'is_best':improved})
        if epoch==1 or epoch%10==0 or stale>=TRAINING['patience']:
            pd.DataFrame(history).to_csv(history_path,index=False)
            LOG.info('[%02d/10] %s %s epoch=%d train_MSE=%.5f val_RMSE=%.5f best=%.5f@%d stale=%d',
                     number,kind,tag,epoch,total/len(train_idx),val_rmse,best,best_epoch,stale)
        if stale>=TRAINING['patience']:break
    assert best_state is not None
    pd.DataFrame(history).to_csv(history_path,index=False)
    parameter_count=sum(p.numel() for p in model.parameters())
    checkpoint={'state_dict':best_state,'kind':kind,'architecture':CONFIG,'training_config':TRAINING,
       'method':method,'fold':fold,'seed':seed,'best_epoch':best_epoch,'epochs_run':epoch,
       'best_val_RMSE':best,'scaler_mean':scaler.mean_.tolist(),'scaler_scale':scaler.scale_.tolist(),
       'numeric_features':data.SCALARS,'run_signature':run_signature,'parameter_count':parameter_count,
       'graph_schema_sha256':data.sha(data.INPUTS/'feature_schema.json')}
    model_path=folder/'models'/f'{tag}.pt';data.atomic_torch_save(model_path,checkpoint)
    # Reload into a fresh model to test the saved checkpoint, then evaluate all sets.
    del optimizer
    loaded=torch.load(model_path,map_location='cpu',weights_only=True)
    restored=SolubilityRegressor(loaded['kind']).to(device);restored.load_state_dict(loaded['state_dict'])
    pred=predict(restored,material,numeric,np.arange(len(labels)),device)
    if not np.isclose(metrics(material['y'][val_idx],pred[val_idx])['RMSE'],best,rtol=1e-5,atol=1e-6):
        raise RuntimeError('Reloaded checkpoint validation score differs beyond tolerance')
    saved_numeric=((material['numeric'].astype(np.float64)-np.array(loaded['scaler_mean']))/
                    np.array(loaded['scaler_scale'])).astype(np.float32)
    assert np.allclose(saved_numeric,numeric,rtol=1e-5,atol=1e-6)
    output=material['rows'].copy();output.insert(0,'split',labels);output.insert(0,'row_index',np.arange(len(labels)))
    output['y_true'],output['y_pred']=material['y'],pred
    output['residual_pred_minus_true']=pred-material['y']
    pred_path=folder/'predictions'/f'{tag}.csv';output.to_csv(pred_path,index=False)
    records=[]
    for part in ('train','val','test'):
        mask=labels==part
        row={'model':kind,'method':method,'fold':fold,'split':part,'n':int(mask.sum()),'seed':seed,
             'best_epoch':best_epoch,'epochs_run':epoch,'parameter_count':parameter_count,
             **metrics(material['y'][mask],pred[mask])}
        records.append(row)
        LOG.info('[%02d/10] %s RMSE=%.5f MAE=%.5f R2=%.5f Pearson=%.5f Spearman=%.5f',
            number,part,*[row[key] for key in ('RMSE','MAE','R2','Pearson','Spearman')])
    task={'status':'complete','model':kind,'method':method,'fold':fold,'run_signature':run_signature,
          'metrics':records,'elapsed_seconds':time.monotonic()-began,
          'GPU_peak_allocated_MiB':torch.cuda.max_memory_allocated(device)/2**20 if device.type=='cuda' else None,
          'file_sha256':{str(path.relative_to(folder)):data.sha(path) for path in (model_path,pred_path,history_path)}}
    data.dump(folder/'tasks'/f'{tag}.json',task)
    LOG.info('[%02d/10] DONE %s %s epochs=%d best_epoch=%d elapsed=%.1fs',
             number,kind,tag,epoch,best_epoch,time.monotonic()-began)
    del model,restored,best_state,loaded,checkpoint
    if device.type=='cuda':torch.cuda.empty_cache()
    return records


def train(kind,device_type,threads,resume):
    torch.set_num_threads(threads)
    manifest=data.verify_inputs()
    if device_type=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; explicitly use --device cpu if intended')
    device=torch.device('cuda:0' if device_type=='cuda' else 'cpu')
    locks=HERE/'locks';locks.mkdir(exist_ok=True)
    with (locks/f'{kind}.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError(kind+' is already running')
        config,run_signature=signature(kind,device_type,threads,manifest)
        folder=ROOT/'runs/baselines'/kind
        if folder.exists():
            if not resume:raise FileExistsError('Results exist; use --resume explicitly or archive')
            if json.loads((folder/'run_config.json').read_text())['run_signature']!=run_signature:
                raise RuntimeError('Code/inputs/configuration changed; cannot resume')
        else:
            folder.mkdir(parents=True)
            for sub in ('models','history','predictions','tasks'):(folder/sub).mkdir()
            runtime={**config,'run_signature':run_signature,'CUDA_VISIBLE_DEVICES':os.environ.get('CUDA_VISIBLE_DEVICES'),
                     'GPU':torch.cuda.get_device_name(0) if device_type=='cuda' else None}
            data.dump(folder/'run_config.json',runtime)
        LOG.info('MODEL=%s device=%s GPU=%s; shared A/B encoder; fusion=194',kind,device,
                 torch.cuda.get_device_name(0) if device_type=='cuda' else None)
        material=data.load_material();records=[];number=0;began=time.monotonic()
        for method in ('random','API'):
            for fold in range(1,6):
                number+=1;tag=f'{method}_fold_{fold}'
                done=load_done(folder,tag,run_signature)
                if done:
                    records.extend(done['metrics']);LOG.info('[%02d/10] VERIFIED AND SKIPPED %s',number,tag)
                else:
                    LOG.info('[%02d/10] START %s %s',number,kind,tag)
                    records.extend(train_fold(kind,method,fold,material,device,folder,run_signature,number))
                data.atomic_write(folder/'metrics_per_fold.csv',pd.DataFrame(records).to_csv(index=False).encode())
        assert len(records)==30
        data.verify_inputs()
        from reporting import write_model_summary
        write_model_summary(folder)
        data.dump(folder/'completion.json',{'status':'complete','model':kind,'training_tasks':10,'metric_rows':30,
            'run_signature':run_signature,'elapsed_this_invocation_seconds':time.monotonic()-began,
            'inputs_unchanged':True,'hyperparameter_search_performed':False,'test_used_for_early_stopping':False})
        LOG.info('ALL 10 TASKS COMPLETE: %s. Per-fold results saved; no cross-model ranking generated.',kind)


def smoke(device_type):
    torch.set_num_threads(2);seed_everything(42)
    if device_type=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    device=torch.device('cuda:0' if device_type=='cuda' else 'cpu')
    cache=torch.load(data.INPUTS/'molecular_graphs.pt',map_location='cpu',weights_only=True)
    # Toy cases include isolated and disconnected graphs and use the exact 177/30 schema.
    from torch_geometric.utils.smiles import from_rdmol
    from torch.nn.functional import one_hot
    from rdkit import Chem
    def toy(smiles):
        g=from_rdmol(Chem.MolFromSmiles(smiles))
        g.x=torch.cat([one_hot(g.x[:,i],len(values)).float() for i,values in enumerate(data.x_map.values())],dim=1)
        g.edge_attr=torch.cat([one_hot(g.edge_attr[:,i],len(values)).float() for i,values in enumerate(data.e_map.values())],dim=1)
        return g
    examples=[toy('CCO'),toy('O'),toy('[Na+].[Cl-]'),toy('N[C@@H](C)C(=O)O')]
    a=Batch.from_data_list(examples).to(device);b=Batch.from_data_list(examples[::-1]).to(device)
    fp=torch.randint(0,2,(4,2048),dtype=torch.float32,device=device)
    numeric=torch.randn(4,2,device=device);target=torch.randn(4,device=device)
    checks=[]
    with tempfile.TemporaryDirectory() as temp:
        for kind in KINDS:
            seed_everything(42);model=SolubilityRegressor(kind).to(device)
            optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
            model.train();loss=nn.functional.mse_loss(model(a,b,fp,numeric),target)
            loss.backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
            optimizer.step();model.eval()
            with torch.no_grad():expected=model(a,b,fp,numeric)
            assert expected.shape==(4,) and torch.isfinite(expected).all()
            path=Path(temp)/f'{kind}.pt';torch.save(model.state_dict(),path)
            other=SolubilityRegressor(kind).to(device)
            other.load_state_dict(torch.load(path,map_location='cpu',weights_only=True));other.eval()
            with torch.no_grad():torch.testing.assert_close(other(a,b,fp,numeric),expected,rtol=1e-5,atol=1e-6)
            # Actual cached input compatibility, without fitting any dataset labels.
            actual=Batch.from_data_list([data.as_graph(g) for g in cache['graphs'][:4]]).to(device)
            with torch.no_grad():assert model(actual,actual,fp,numeric).shape==(4,)
            checks.append({'model':kind,'passed':True,'parameter_count':sum(p.numel() for p in model.parameters())})
            LOG.info('Synthetic forward/backward/save/load check passed: %s (%s)',kind,device)
            del model,other,optimizer
            if device.type=='cuda':torch.cuda.empty_cache()
    data.dump(HERE/'checks'/f'smoke_check_gnn_{device_type}.json',{'all_checks_passed':True,'device':str(device),
         'GPU':torch.cuda.get_device_name(0) if device_type=='cuda' else None,'models':checks,
         'actual_dataset_training_performed':False,'versions':data.versions()})


def preflight(device_type,threads,resume):
    manifest=data.verify_inputs()
    if device_type=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    locks=HERE/'locks';locks.mkdir(exist_ok=True)
    for kind in KINDS:
        with (locks/f'{kind}.lock').open('a') as lock:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:raise RuntimeError(kind+' is already running')
        folder=ROOT/'runs/baselines'/kind
        if folder.exists():
            if not resume:raise FileExistsError('Results exist for '+kind+'; use --resume explicitly')
            _,expected=signature(kind,device_type,threads,manifest)
            if json.loads((folder/'run_config.json').read_text())['run_signature']!=expected:
                raise RuntimeError('Resume signature mismatch: '+kind)
    LOG.info('All five graph workers passed launch checks')


if __name__=='__main__':
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['prepare','preflight','smoke','train'])
    parser.add_argument('--model',choices=KINDS)
    parser.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    parser.add_argument('--threads',type=int,default=2)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    if args.threads<1:parser.error('--threads must be positive')
    if args.command=='prepare':data.prepare()
    elif args.command=='smoke':smoke(args.device)
    elif args.command=='preflight':preflight(args.device,args.threads,args.resume)
    elif args.command=='train':
        if not args.model:parser.error('train requires --model')
        train(args.model,args.device,args.threads,args.resume)
