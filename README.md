# CoCrySol

CoCrySol predicts the solubility of the target component (API) in an already formed cocrystal from the API and coformer structures, solvent, molar ratio and temperature. It combines single-molecule solubility pretraining, a frozen Attentive FP (AFP) encoder, solvent-conditioned bidirectional cross-attention and two Fusion Cycle single-component solubility features.

![CoCrySol workflow and architecture](assets/figure1.png)

The released predictor uses **five fixed models trained with the API-grouped split**. Each model uses its own saved training-set scaler. The final output is the **arithmetic mean of their five predicted logS values**, in log10(mol/L) on an API basis. It is not the arithmetic mean of the original molar solubilities. The model estimates solubility; it does not determine whether a proposed pair forms a cocrystal.

## 1. Installation and deployment

Run the commands below from the repository root. Python 3.11 and Linux are the reference platform. Prediction supports CPU and NVIDIA GPU execution. Training scripts use Linux file locks.

### Conda environments

Create the CoCrySol environment and the separate Fusion Cycle environment:

```bash
conda env create -f environments/cocrysol.yml
conda env create -f environments/fusioncycle.yml
conda activate cocrysol
python -m pip install -e . --no-deps
```

The two environments preserve the versions used in this work: CoCrySol uses RDKit 2024.09.6, NumPy 1.26.4 and PyG 2.7.0; Fusion Cycle uses RDKit 2025.03.3, NumPy 2.3.1, Chemprop 2.2.0 and Lightning 2.5.2. Both use PyTorch 2.7.1. Full pins are in `environments/`.

For an explicitly CPU-only PyTorch installation, create the environments manually instead of using the two YAML files:

```bash
conda create -n cocrysol python=3.11 pip -y
conda run -n cocrysol python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
conda run -n cocrysol python -m pip install -r environments/requirements-cocrysol.txt
conda create -n cocrysol-fusion python=3.11 pip -y
conda run -n cocrysol-fusion python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
conda run -n cocrysol-fusion python -m pip install -r environments/requirements-fusioncycle.txt
conda activate cocrysol
python -m pip install -e . --no-deps
```

For a CUDA 12.6 wheel, replace the CPU index URL with `https://download.pytorch.org/whl/cu126`; the NVIDIA driver must support that runtime.

### Prepare the single-component prediction dependency

```bash
python scripts/setup_fusion.py
```

This downloads the required single-solvent Fusion Cycle source and weights from the [author repository](https://github.com/emadalibrahim/Fusion-Cycle), at the commit and SHA256 checksums recorded in `configs/fusion_assets.json`. Approximately 303 MiB of assets are stored under `.cache/fusioncycle/`. Mixture models are not downloaded. Verified files are reused if the command is repeated.

An existing author checkout can also supply those exact files:

```bash
python scripts/setup_fusion.py --source-directory /path/to/Fusion-Cycle
```

The predictor automatically calls `conda run -n cocrysol-fusion python` for monomer predictions. If Conda is not available on the process PATH, set the interpreter explicitly:

```bash
export COCRYSOL_FUSION_PYTHON=/path/to/envs/cocrysol-fusion/bin/python
```

Alternatively, pass `--fusion-python /path/to/envs/cocrysol-fusion/bin/python` to `predict.py`. After setup, inference can run offline using the downloaded assets. The pretraining dataset is not needed for prediction.

## 2. Batch prediction

Prepare a CSV with **one API–CCF–solvent–ratio–temperature condition per row**. Any number of rows may be supplied; duplicate conditions are retained in the output. The six-row file `examples/input.csv` is ready to use.

Required columns:

| Column | Meaning |
|---|---|
| `A_SMILES` | API / target-component SMILES |
| `B_SMILES` | CCF SMILES |
| `Solvent_SMILES` | A single solvent SMILES; water is `O` |
| `A_B_Ratio` | API:CCF molar ratio as a number: `1` = 1:1, `2` = 2:1, `0.5` = 1:2 |
| `Temp_C` | Temperature in degrees Celsius |

Example batch:

```csv
A_SMILES,B_SMILES,Solvent_SMILES,A_B_Ratio,Temp_C
NC(=O)N1c2ccccc2C=Cc2ccccc21,O=C(O)C=CC(=O)O,CCO,1,25
NC(=O)N1c2ccccc2C=Cc2ccccc21,NC(=O)c1cccnc1,CCO,1,25
NC(=O)N1c2ccccc2C=Cc2ccccc21,NC(=O)c1cccnc1,CCO,1,35
NC(=O)N1c2ccccc2C=Cc2ccccc21,NC(=O)c1cccnc1,CO,1,25
NC(=O)N1c2ccccc2C=Cc2ccccc21,NC(=O)c1ccncc1,CC#N,1,25
NC(=O)N1c2ccccc2C=Cc2ccccc21,NC(=O)c1ccncc1,O,1,25
```

CPU prediction:

```bash
python predict.py --input examples/input.csv --output predictions.csv --device cpu
```

GPU prediction:

```bash
CUDA_VISIBLE_DEVICES=0 python predict.py \
  --input examples/input.csv \
  --output predictions.csv \
  --device cuda:0
```

For a larger batch:

```bash
CUDA_VISIBLE_DEVICES=0 python predict.py \
  --input my_batch.csv --output my_batch_predictions.csv \
  --device cuda:0 --batch-size 128 --threads 4
```

The program validates every row, generates API/CCF graphs and solvent ECFP4 fingerprints, calculates the two single-component logS values at the requested solvent and temperature, and predicts with all five CoCrySol models. Temperatures are converted to Kelvin only for Fusion Cycle. Repeated monomer–solvent–temperature queries are cached; users do not supply the two monomer predictions.

The output contains the five original input columns followed by:

```text
model_1_logS, model_2_logS, model_3_logS, model_4_logS, model_5_logS, CoCrySol_logS
```

`CoCrySol_logS` is the mean of the preceding five logS predictions. All values are log10(mol/L) on an API basis. Input order is preserved. Invalid structures, missing fields or invalid numeric conditions produce a row-specific validation error before prediction; missing conditions are not silently replaced. Additional columns, if present, are not used as model features. Use a separate output filename so the input CSV is preserved.

Optional arguments include `--checkpoints`, `--fusion-source`, `--fusion-python` and `--cache-dir`; see `python predict.py --help`. A physical GPU is selected with `CUDA_VISIBLE_DEVICES`; `cuda:0` denotes the first visible GPU.

## 3. Data

| Location | Contents |
|---|---|
| `data/cocrystal_dataset.csv` | Original 1,284-record cocrystal modeling table, including the two Fusion Cycle features and literature DOIs |
| `data/splits/API/fold_1.csv` … `fold_5.csv` | Original API-grouped five-fold memberships |
| `data/splits/random/fold_1.csv` … `fold_5.csv` | Original random five-fold memberships |
| `data/external_validation.csv` | The 56 external records, with the five API-model predictions and their mean appended |

The supplied splits are used as-is. For each split scheme the same 193 test records are held fixed, while the remaining records rotate through training and validation. API identities are disjoint across train/validation/test in the API-grouped scheme; the three most frequent APIs were excluded from its fixed test set. The label is `logS_A`, the API-basis cocrystal solubility in log10(mol/L). `FusionCycle_logS_A_single` and `FusionCycle_logS_B_single` are auxiliary features, not target labels.

The external dataset comprises 6 target components, 12 cocrystal combinations and 8 solvents. It includes 44 pharmaceutical and 12 non-pharmaceutical model-cocrystal records; 18 labels use a density approximation during molar-concentration conversion. It is a separately collected literature dataset, not a prospective experimental validation. Source DOIs are retained. Original data and split files are copied without editing; checksums are listed in `data/manifest.json`.

## 4. Model architecture and fixed configuration

API and CCF graphs use the same frozen, pretrained AFP encoder. Atom and bond features have 177 and 30 dimensions. Solvent representation is obtained from a 2,048-bit ECFP4 fingerprint. A solvent-conditioned bidirectional cross-attention module updates the two sets of atom representations; the native AFP readout produces the molecular representations. The final head combines those representations, the solvent representation and four standardized numerical inputs: molar ratio, temperature and the two monomer logS predictions.

The released checkpoint architecture and training configuration are recorded in `configs/cocrysol.json`. The selected settings are shared between the API and random training schemes. The AFP encoder, including its readout, stays frozen in the complete model. Exact selected learning-rate and weight-decay values are retained. The deployment ensemble uses only the five API-trained complete models in `checkpoints/fold_1.pt` through `fold_5.pt`.

## 5. Reproduce CoCrySol training

Training uses the two monomer predictions already supplied in the modeling table. It does not recalculate them or require the Fusion Cycle environment.

```bash
conda activate cocrysol
python scripts/prepare_features.py
CUDA_VISIBLE_DEVICES=0 python train.py \
  --method API --device cuda:0 --output runs/cocrysol_api
```

To reproduce both original split schemes with the same configuration:

```bash
CUDA_VISIBLE_DEVICES=0 python train.py \
  --method both --device cuda:0 --output runs/cocrysol_both
```

The default maximum is 300 epochs with validation-RMSE early stopping; supplied test labels are not used for checkpoint selection. Every requested fit finishes before final test evaluation. The trainer writes checkpoints, learning histories, per-fold metrics and summaries under the selected `runs/` directory. Add `--resume` to resume an unfinished run. Use `--fold 1` to select one fold. `--max-epochs 1` is available only as a reduced workflow check.

The newly trained complete API ensemble is exported under, for example, `runs/cocrysol_api/API/P0/checkpoints/`. It can be passed to prediction with `--checkpoints` after all five folds finish.

Optional ablation training uses `--variant no_pretrain`, `no_interaction`, `no_logS` or `pretrained_full`. Only `P0` is the default complete model. The released prediction entry expects a complete, frozen-AFP API ensemble.

### Optional single-solute pretraining

The released `checkpoints/pretrained_afp.pt` is sufficient for cocrystal training. To reproduce the source-task training, obtain the exact BigSolDB v2.2 source and apply the same filters:

```bash
python scripts/download_pretraining_data.py
python scripts/clean_pretraining_data.py \
  --input data/pretraining/BigSolDBv2.2.csv \
  --output data/pretraining/BigSolDBv2.2_clean.csv
CUDA_VISIBLE_DEVICES=0 python pretrain.py \
  --data data/pretraining/BigSolDBv2.2_clean.csv \
  --device cuda:0 --output runs/pretraining
```

The cleaning removes invalid labels/temperatures, invalid or wildcard structures, metal-containing structures, multiple fragments and exact duplicates of the original fields. It retains 111,905 records, 1,424 solutes and 72 solvents for the locked source version. The source target is `LogS(mol/L)`. Sorted canonical solutes are shuffled with seed 42 and split approximately 80:10:10; a solute cannot occur in multiple subsets. The configuration is in `configs/pretraining.json`, with batch size 512. Exported AFP weights include the atom encoder and native molecular readout.

To use a newly pretrained encoder for a new cocrystal training run, replace `checkpoints/pretrained_afp.pt` with the exported `afp_encoder_full.pt`, clear `.cache/training/`, and train into a new output directory. This does not replace the five released CoCrySol checkpoints automatically.

## 6. Reproduce the ten baselines

The five ML baselines are RF, SVR, GBRT, XGB and LGBM. The five graph baselines are GCN, GIN, GAT, GT and AFP. Their exact implementations and parameter descriptions are in `baselines/` and `configs/baselines.json`. All baselines use the supplied splits and **exclude the two monomer logS features**, pretrained AFP weights, cross-attention and the 30 handcrafted descriptors.

First prepare the common structural features in the CoCrySol environment:

```bash
conda activate cocrysol
python scripts/prepare_features.py
```

For ML models:

```bash
conda env create -f environments/baselines-ml.yml
conda activate cocrysol-ml
python baselines/run_ml.py prepare
for model in RF SVR GBRT XGB LGBM; do
  python baselines/run_ml.py train --model "$model" --threads 4
done
```

For graph models:

```bash
conda activate cocrysol
python baselines/run_gnn.py prepare
for model in GCN GIN GAT GT AFP; do
  CUDA_VISIBLE_DEVICES=0 python baselines/run_gnn.py train \
    --model "$model" --device cuda --threads 2
done
```

Each model runs the five random folds and five API folds sequentially. Add `--resume` for an interrupted model. Outputs are created only when training is executed, under `runs/baselines/`; no precomputed results directory is included in the repository. ML features are three 2,048-bit fingerprints plus ratio and temperature (6,146 values). Graph baselines use API/CCF graphs, a solvent fingerprint, ratio and temperature. Graph batch size is 128; graph training uses up to 500 epochs with validation early stopping.

After all ten models finish, collect their metrics into combined tables:

```bash
python baselines/reporting.py
```

The generated tables contain each fold's metrics and the five-fold mean and sample standard deviation for training, validation and test sets.

## 7. Optional atom-attention maps

```bash
CUDA_VISIBLE_DEVICES=0 python explain.py \
  --input examples/input.csv --rows 0,1 \
  --output-dir outputs/attention --device cuda:0
```

Rows are zero-based. The command saves separate A/B molecular SVGs and `atom_attention.csv`, using five-model mean native AFP readout attention after the A/B interaction. Higher within-molecule weights are red and lower weights blue; each molecule has its own color scaling. These are attention allocations, not signed causal effects or experimentally determined hydrogen bonds.

## 8. Validate the release

Without recalculating monomer values:

```bash
python tests/check_release.py --device cpu
```

To also run the complete five-column prediction pipeline:

```bash
CUDA_VISIBLE_DEVICES=0 python tests/check_release.py --e2e --device cuda:0
```

The check compares all five model outputs and their mean against the locked 56-record reference, with a numerical tolerance of 1e-4 logS. Minor CPU/GPU numerical differences are expected. It does not select models or tune using the external labels. File checksums are listed in `MANIFEST.json`; dataset checksums and checkpoint provenance are supplied under `data/` and `checkpoints/`.

## References and third-party components

- AFP: Xiong et al., *Journal of Medicinal Chemistry* (2020). https://doi.org/10.1021/acs.jmedchem.9b00959
- Fusion Cycle: Al Ibrahim et al., *Journal of the American Chemical Society* (2025). https://doi.org/10.1021/jacs.5c13746
- BigSolDB: Krasnov et al., *Scientific Data* (2025). https://doi.org/10.1038/s41597-025-05559-8
- BigSolDB v2.2 source: https://zenodo.org/records/22648301
- Fusion Cycle source and weights: https://github.com/emadalibrahim/Fusion-Cycle

The CoCrySol manuscript citation will be added when available. Literature-derived measurements retain their source references. Third-party software and downloaded weights retain their upstream terms; see `THIRD_PARTY_NOTICES.md`.
