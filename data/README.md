# Datasets

The CSV files are copies of the fixed modeling data and split memberships used in this work. `manifest.json` records their SHA256 checksums. CSV encoding is UTF-8; a UTF-8 byte-order mark may be present.

## Main cocrystal dataset

`cocrystal_dataset.csv` contains 1,284 rows and the following 14 columns:

| Column | Definition |
|---|---|
| `A_Name`, `A_SMILES` | Target component / API name and structure |
| `B_Name`, `B_SMILES` | Coformer name and structure |
| `Solid_Type` | Recorded cocrystal category |
| `A_B_Ratio` | A:B stoichiometric molar ratio as a numerical quotient |
| `Solvent`, `Solvent_SMILES` | Solvent name and structure |
| `Temp_C` | Experimental temperature in degrees Celsius |
| `S_A_mol_L` | API-basis cocrystal solubility in mol/L |
| `logS_A` | Experimental / converted target: log10(S_A_mol_L) |
| `FusionCycle_logS_A_single` | Predicted single-component A logS in the same solvent and temperature |
| `FusionCycle_logS_B_single` | Corresponding single-component B prediction |
| `DOI` | Literature source identifier(s) |

The API label also denotes the target component in non-pharmaceutical systems, including energetic cocrystals. It does not imply that every A molecule is a pharmaceutical ingredient.

## Fixed split files

`splits/API/` and `splits/random/` each contain five CSV files. Every file has the same 1,284 records, with an additional `split` membership column (`train`, `val`, `test`) and the modeling fields. Each scheme has a fixed 193-record test set. Validation memberships rotate once across the other 1,091 records. The API scheme groups records by canonical API structure and excludes the three most frequent APIs from the fixed test set. The public code reads these memberships rather than generating new splits.

Both auxiliary Fusion columns are retained for CoCrySol. Baseline readers select their feature columns explicitly and exclude them.

## External validation dataset

`external_validation.csv` has 56 records and the same first 14 columns as the main table, followed by `API_fold_1_predicted_logS` through `API_fold_5_predicted_logS` and `API_ensemble_predicted_logS`. The last value is the arithmetic mean of the five predicted logS values. None of the six cocrystal prediction columns is an input feature or a target label.

The external set contains 6 target components and 12 combinations in 8 solvents, including 44 pharmaceutical and 12 non-pharmaceutical model-cocrystal records. The 12 p-toluenesulfonamide–4,4′-bipyridine records and 6 carbamazepine–saccharin records use density approximations when converting source mass-based values to mol/L. The other 38 labels are obtained directly from reported molar values or API mass-to-molar conversion. Carbamazepine contributes 31 of the 56 records. Individual source DOIs are retained in the CSV.

The eight external sources are:

- Crutzen et al. (2023), carbamazepine–saccharin: https://doi.org/10.1039/D3CE00324H
- Manin et al. (2022), carbamazepine cocrystals: https://doi.org/10.3390/pharmaceutics14091881
- Surov et al. (2023), carbamazepine–acetamidobenzoic acid: https://doi.org/10.3390/pharmaceutics15030836
- Surov et al. (2016), bicalutamide cocrystals: https://doi.org/10.1039/C6CE00931J
- Pardo et al. (2025), indomethacin–benzoic acid: https://doi.org/10.3390/ph18111610
- Rathi et al. (2025), fluconazole–benzoic acid: https://doi.org/10.3390/pharmaceutics17030371
- Kulkarni et al. (2026), rivaroxaban–citric acid: https://doi.org/10.22159/ijap.2026v18i2.57537
- Chiang and Su (2026), p-toluenesulfonamide–4,4′-bipyridine: https://doi.org/10.3390/chemengineering10110140

## Optional pretraining data

BigSolDB v2.2 is obtained separately using `scripts/download_pretraining_data.py`. The raw and cleaned source files are generated under the ignored `data/pretraining/` directory and are not required for released-model prediction. Version identifiers and checksums are in `configs/pretraining_data.json`.
