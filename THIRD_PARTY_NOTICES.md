# Third-party components

CoCrySol uses RDKit, PyTorch, PyTorch Geometric, NumPy, pandas, SciPy, scikit-learn and the baseline learners listed in the environment files. Refer to their upstream distributions for license notices.

Fusion Cycle is obtained from https://github.com/emadalibrahim/Fusion-Cycle at the commit in `configs/fusion_assets.json`. Its source and trained weights are downloaded on demand rather than redistributed in this repository. The downloader verifies each file against the checksum of the implementation used in this work. Refer to the author repository for its usage terms and attribution.

BigSolDB v2.2 is an optional source-task dataset obtained from https://zenodo.org/records/22648301. The raw dataset is not included. Source references and version checksums are recorded in `configs/pretraining_data.json`.

The cocrystal datasets are literature-derived measurements. Their DOI columns identify the source publications. This repository does not assign a new license to third-party publications, dependencies or downloaded artifacts.
