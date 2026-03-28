# SMGD: Structured Multi-modal Graph Disentanglement for Psychiatric Diagnosis

Official implementation of SMGD for multi-modal neuroimaging diagnosis.

## Data Preparation

The `data/` directory contains the processed neuroimaging datasets used in this study:

* **ABIDE (Autism Brain Imaging Data Exchange)**: Includes `ABIDE_I_FC_GM_246.pth` and `ABIDE_I.xlsx`.
* **SRPBS (Strategic Research Program for Brain Sciences)**: Includes `SRPBS_SC.pth` and `SRPBS.xlsx`.

## Usage

```bash
python main.py --data_path ./data/ABIDE_I_FC_GM_246.pth --result_dir ./results
```

## Project Structure

```

smgd/

├── main.py          # Training script

├── config.py        # Configuration

├── dataset.py       # Dataset classes

├── trainer.py       # Training logic

├── preprocess.py    # Data preprocessing

├── utils.py         # Utilities

├── models/

│   └── model.py     # SMGD architecture

└── losses/

    └── loss.py      # Loss functions

```

## Dataset Availability

We have uploaded the complete SRPBS dataset (comprising both structural and functional data) to a new, unpublished Zenodo repository. This repository does not have a DOI and excludes all author and institutional information to ensure compliance with anonymity rules. The link is as follows:[zenodo](https://zenodo.org/records/19283220?preview=1&token=eyJhbGciOiJIUzUxMiJ9.eyJpZCI6Ijc1OTY5MmNmLWE3ZmYtNDE1YS1hMWIyLTBjNjMyZWIzZjI2MiIsImRhdGEiOnt9LCJyYW5kb20iOiI5YTQ2ZmQ3MjNhYjU2ZGJlYmVhMjFmMTFmZGY4OWJmZiJ9.uAV2qd6pFGB-4zslnFWBQRWp5bCjsUYQy9WrkuK0tmmyFjpvzdtoNlx5AI63QlCTSo_buhcK2i-DlMG4W-CmdA)

