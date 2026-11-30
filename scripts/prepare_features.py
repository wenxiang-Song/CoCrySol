"""Build reusable molecular graphs, solvent fingerprints and fixed-split arrays."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
if __name__=='__main__':
    from cocrysol.preparation import prepare_training
    m=prepare_training()
    print(f'Prepared {m["source_rows"]} records and {m["unique_graphs"]} molecular graphs; supplied splits unchanged.')
