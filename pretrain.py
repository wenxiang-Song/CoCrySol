"""Optional single-solute AFP pretraining; not required for released-model inference."""
import argparse
import json
import logging
from pathlib import Path
ROOT=Path(__file__).resolve().parent
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True,help='Cleaned BigSolDB v2.2 CSV')
    p.add_argument('--config',type=Path,default=ROOT/'configs/pretraining.json')
    p.add_argument('--output',type=Path,default=ROOT/'runs/pretraining')
    p.add_argument('--device',default='cpu');p.add_argument('--resume',action='store_true')
    p.add_argument('--max-epochs',type=int)
    a=p.parse_args()
    from cocrysol.pretraining_inputs import prepare
    from cocrysol.pretraining import run
    prepare(a.data)
    config=json.loads(a.config.read_text())
    if a.max_epochs is not None:config['max_epochs']=a.max_epochs
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    run(config,a.output.resolve(),a.device,a.resume)
