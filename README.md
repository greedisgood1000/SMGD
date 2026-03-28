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
