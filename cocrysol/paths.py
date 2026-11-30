"""Repository-relative defaults; no installation-specific paths."""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / '.cache'
INPUT_COLUMNS = ['A_SMILES', 'B_SMILES', 'Solvent_SMILES', 'A_B_Ratio', 'Temp_C']
NUMERIC_COLUMNS = ['A_B_Ratio', 'Temp_C', 'FusionCycle_logS_A_single', 'FusionCycle_logS_B_single']
PREDICTION_COLUMNS = [f'model_{i}_logS' for i in range(1, 6)] + ['CoCrySol_logS']
