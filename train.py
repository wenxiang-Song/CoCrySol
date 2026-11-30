"""Train complete CoCrySol with the published fixed configuration and supplied splits."""
import argparse
import json
import logging
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--method',choices=['API','random','both'],default='API')
    p.add_argument('--fold',default='all',choices=['all','1','2','3','4','5'])
    p.add_argument('--config',type=Path,default=ROOT/'configs/cocrysol.json')
    p.add_argument('--output',type=Path,default=ROOT/'runs/cocrysol')
    p.add_argument('--device',default='cpu');p.add_argument('--resume',action='store_true')
    p.add_argument('--max-epochs',type=int,help='Optional reduced budget for workflow checks, not paper reproduction')
    p.add_argument('--variant',choices=['P0','no_pretrain','no_interaction','no_logS','pretrained_full'],default='P0')
    a=p.parse_args()
    import numpy as np
    import pandas as pd
    import torch
    from cocrysol import training as fit
    from cocrysol.dataset import load_data,make_loader,split_indices
    from cocrysol.model import AblationAFP
    from cocrysol.preparation import prepare_training,INPUT_DIR,NUMERIC_COLUMNS
    from cocrysol.runtime import METRICS,save_checkpoint
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    prepare_training();material=load_data(INPUT_DIR)
    cfg=json.loads(a.config.read_text());cfg['variant']=a.variant
    cfg['numeric_columns']=NUMERIC_COLUMNS[:2] if a.variant=='no_logS' else NUMERIC_COLUMNS
    cfg['final_input_dim']=386 if a.variant=='no_logS' else 388
    if a.variant in ['no_pretrain','pretrained_full']:cfg['finetune_mode']='full'
    if a.max_epochs is not None:
        if a.max_epochs<1:p.error('--max-epochs must be positive')
        cfg['max_epochs']=a.max_epochs
    methods=['API','random'] if a.method=='both' else [a.method]
    folds=list(range(1,6)) if a.fold=='all' else [int(a.fold)]
    output=a.output.resolve();output.mkdir(parents=True,exist_ok=True)
    common=fit.common_signature(cfg);requests=[]
    device=torch.device(a.device)
    for method in methods:
        for fold in folds:
            folder=output/method/a.variant/f'fold_{fold}'
            fit.train_fold(material,cfg,method,fold,folder,device,a.resume,common)
            requests.append((method,fold,folder))
    # Test inference starts only after every requested training fit is complete.
    records=[]
    for method,fold,folder in requests:
        ck=torch.load(folder/'best_model.pt',map_location='cpu',weights_only=True)
        model=AblationAFP(ck['architecture']).to(device).eval();model.load_state_dict(ck['model_state_dict'],strict=True)
        for split,idx in split_indices(material,method,fold).items():
            loader=make_loader(material,idx,ck['feature_scalers'],cfg['batch_size'],False,cfg['num_workers'],device=device)
            metrics,ids,pred=fit.evaluate(model,loader,device,material['arrays']['y'])
            records.append(dict(method=method,fold=fold,variant=a.variant,split=split,n=len(ids),**metrics))
            pd.DataFrame({'row_index':ids,'y_true':material['arrays']['y'][ids],'y_pred':pred}).to_csv(folder/f'prediction_{split}.csv',index=False)
        export={k:ck[k] for k in ['architecture','model_state_dict','epoch','validation_metrics','feature_scalers','target_column','target_standardized']}
        export.update(format_version=1,model='CoCrySol',training_split=method,fold=fold)
        destination=output/method/a.variant/'checkpoints';destination.mkdir(exist_ok=True)
        save_checkpoint(destination/f'fold_{fold}.pt',export)
    table=pd.DataFrame(records);table.to_csv(output/'metrics_per_fold.csv',index=False)
    grouped=table.groupby(['method','variant','split'])[METRICS].agg(['mean','std'])
    grouped.columns=['_'.join(c) for c in grouped.columns];grouped.reset_index().to_csv(output/'metrics_summary.csv',index=False)
    print('Training and final evaluation complete:',output)

if __name__=='__main__':main()
